"""Protocol contracts for pluggable audio separator, ASR, and LLM adapters.

FROZEN CONTRACT (Milestone 1). Do not modify without lead approval.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from kotosub.models import Cue, FrozenModel, StemKind


class HealthCheckResult(FrozenModel):
    """Result returned by an adapter's lightweight health/connectivity probe."""

    ok: bool
    latency_ms: int = Field(default=0, ge=0)
    message: str = ""
    error_code: str | None = None
    details: dict[str, str | int | float | bool] = Field(default_factory=dict)


class LlmMessage(FrozenModel):
    """Single chat message sent to an OpenAI-compatible `LlmClient`."""

    role: Literal["system", "user", "assistant"]
    content: str


class LlmResponse(FrozenModel):
    """Response payload returned by `LlmClient.complete`."""

    content: str
    model: str
    latency_ms: int = Field(default=0, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    raw_finish_reason: str | None = None


@runtime_checkable
class Separator(Protocol):
    """Audio isolation adapter returning stem paths keyed by `StemKind`.

    Supports `none` (`{StemKind.MIX: path}`), `2pass` (`VOCALS` + `MUSIC`),
    and future 3-stem separators (`DIALOGUE` + `MUSIC` + `SFX`).
    """

    @property
    def name(self) -> str: ...

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]: ...

    def health_check(self) -> HealthCheckResult: ...


@runtime_checkable
class AsrEngine(Protocol):
    """Japanese speech recognition adapter producing timestamped `Cue` sequences."""

    @property
    def name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "ja",
        word_timestamps: bool = True,
        vad_threshold: float | None = None,
    ) -> tuple[Cue, ...]: ...

    def health_check(self) -> HealthCheckResult: ...


@runtime_checkable
class LlmClient(Protocol):
    """Chat-completion translation adapter (local OpenAI-compatible or frontier)."""

    @property
    def name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def complete(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float | None = None,
        json_mode: bool = True,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LlmResponse: ...

    def health_check(self) -> HealthCheckResult: ...
