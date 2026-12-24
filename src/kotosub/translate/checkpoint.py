"""Per-batch translation checkpoint persistence for deterministic mid-run resume."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError, field_validator

from kotosub.languages import TargetLang, resolve_language
from kotosub.models import Cue, FrozenModel, VocalizationPolicy


class BatchCheckpoint(FrozenModel):
    """Persisted checkpoint for a single completed translation batch."""

    schema_version: int = Field(default=1, ge=1)
    checkpoint_key: str = Field(min_length=1)
    cue_ids_hash: str = Field(min_length=1)
    target_lang: TargetLang
    binding_hash: str = ""
    model: str = Field(min_length=1)
    batch_index: int = Field(ge=0)
    translations: dict[int, str] = Field(default_factory=dict)
    escalated: bool = False
    pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("target_lang", mode="before")
    @classmethod
    def _resolve_target_lang(cls, value: Any) -> TargetLang:
        if isinstance(value, (str, TargetLang)):
            return resolve_language(value)
        raise ValueError(f"Expected language string, got {type(value).__name__}.")


def compute_cue_ids_hash(cues_or_ids: Sequence[Cue | int]) -> str:
    """Compute a deterministic SHA-256 hex digest for an ordered batch of cues or IDs.

    When `Cue` objects are supplied, hashes ordered `[cue_id, source_text]` pairs so
    changes to resegmentation or alias normalization invalidate stale checkpoints.
    When plain integers are supplied, hashes the ordered `cue_id` sequence.
    """
    normalized_items: list[int | list[int | str]] = []
    for item in cues_or_ids:
        if isinstance(item, Cue):
            normalized_items.append([item.cue_id, item.source_text])
        elif isinstance(item, int) and not isinstance(item, bool):
            normalized_items.append(item)
        else:
            raise TypeError(
                f"Expected Cue or int in cues_or_ids, got {type(item).__name__}."
            )
    payload = json.dumps(
        normalized_items,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_checkpoint_key(
    cue_ids_hash: str,
    target_lang: TargetLang | str,
    binding_hash: str,
    model: str,
    frontier_model: str | None = None,
    *,
    nsfw: bool = False,
    vocalization_policy: VocalizationPolicy | str | None = None,
) -> str:
    """Compute a deterministic SHA-256 checkpoint key.

    Keyed by `(cue_ids_hash, target_lang, binding_hash, model)`, optional
    `frontier_model`, and active NSFW / `vocalization_policy` settings so changing
    `--vocalization-policy` or `--nsfw` cleanly re-runs Stage 2.5+ without re-running ASR.
    """
    resolved = resolve_language(target_lang)
    key_data: dict[str, Any] = {
        "schema_version": 1,
        "cue_ids_hash": cue_ids_hash,
        "target_lang": resolved.value,
        "binding_hash": binding_hash,
        "model": model,
    }
    if frontier_model:
        key_data["frontier_model"] = frontier_model
    if nsfw:
        key_data["nsfw"] = True
    if vocalization_policy is not None:
        resolved_policy = (
            vocalization_policy.value
            if isinstance(vocalization_policy, VocalizationPolicy)
            else VocalizationPolicy(vocalization_policy.strip().lower()).value
        )
        key_data["vocalization_policy"] = resolved_policy
    payload = json.dumps(
        key_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class CheckpointStore:
    """Atomic file-backed store for per-batch checkpoints under `<cache_dir>/checkpoints`."""

    def __init__(self, cache_dir: Path | str) -> None:
        self._cache_dir = Path(cache_dir)
        self._checkpoints_dir = self._cache_dir / "checkpoints"

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def checkpoints_dir(self) -> Path:
        return self._checkpoints_dir

    def path_for_key(self, checkpoint_key: str) -> Path:
        """Return the checkpoint file path for `checkpoint_key`."""
        if (
            not checkpoint_key
            or "/" in checkpoint_key
            or "\\" in checkpoint_key
            or ".." in checkpoint_key
        ):
            raise ValueError(f"Invalid checkpoint key: {checkpoint_key!r}.")
        return self._checkpoints_dir / f"{checkpoint_key}.checkpoint.json"

    def load(self, checkpoint_key: str, *, enabled: bool = True) -> BatchCheckpoint | None:
        """Load a validated `BatchCheckpoint` by key, or return `None` on miss/disabled/corrupt."""
        if not enabled:
            return None
        path = self.path_for_key(checkpoint_key)
        if not path.is_file():
            return None
        try:
            raw_text = path.read_text(encoding="utf-8")
            checkpoint = BatchCheckpoint.model_validate_json(raw_text)
        except (OSError, ValidationError, ValueError):
            return None
        if checkpoint.checkpoint_key != checkpoint_key:
            return None
        return checkpoint

    def save(self, checkpoint: BatchCheckpoint) -> Path:
        """Atomically persist `checkpoint` via temp file + `os.replace`."""
        self._checkpoints_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.path_for_key(checkpoint.checkpoint_key)
        tmp_path = (
            self._checkpoints_dir
            / f".{checkpoint.checkpoint_key}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        serialized = checkpoint.model_dump_json(indent=2) + "\n"
        try:
            tmp_path.write_text(serialized, encoding="utf-8")
            os.replace(tmp_path, target_path)
        except OSError:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
        return target_path
