"""Multi-file stackable YAML/TOML terminology bindings loader and deterministic merger."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from kotosub.models import (
    BindingEntry,
    BindingError,
    BindingOverrideRecord,
    FrozenModel,
    MatchMode,
    MergedBindings,
)

_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


class _BindingFileMeta(FrozenModel):
    name: str | None = None
    description: str | None = None


class _BindingFileDefaults(FrozenModel):
    strict: bool = True
    match_mode: MatchMode = MatchMode.EXACT


class _SimpleTargetMap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    zh: str | None = None
    zh_hans: str | None = Field(default=None, alias="zh-Hans")
    zh_hant: str | None = Field(default=None, alias="zh-Hant")
    zh_hk: str | None = Field(default=None, alias="zh-HK")
    en: str | None = None
    note: str | None = None


class _RawBindingEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    canonical: str = Field(min_length=1)
    asr_aliases: tuple[str, ...] | None = None
    zh: str | None = None
    zh_hans: str | None = Field(default=None, alias="zh-Hans")
    zh_hant: str | None = Field(default=None, alias="zh-Hant")
    zh_hk: str | None = Field(default=None, alias="zh-HK")
    en: str | None = None
    note: str | None = None
    strict: bool | None = None
    match_mode: MatchMode | None = None
    disabled: bool | None = None


class _BindingFileSchema(FrozenModel):
    version: int = 1
    meta: _BindingFileMeta | None = None
    defaults: _BindingFileDefaults = Field(default_factory=_BindingFileDefaults)
    context_notes: tuple[str, ...] = ()
    simple: dict[str, str | _SimpleTargetMap] = Field(default_factory=dict)
    entries: tuple[_RawBindingEntry, ...] = ()

    @field_validator("version")
    @classmethod
    def _validate_version(cls, value: int) -> int:
        if value != 1:
            raise ValueError(f"Unsupported binding schema version {value}; expected 1.")
        return value


_FIELD_ALIAS_LABELS: dict[str, str] = {
    "asr_aliases": "asr_aliases",
    "zh": "zh",
    "zh_hans": "zh-Hans",
    "zh_hant": "zh-Hant",
    "zh_hk": "zh-HK",
    "en": "en",
    "note": "note",
    "strict": "strict",
    "match_mode": "match_mode",
    "disabled": "disabled",
}


def _parse_binding_file(path: Path) -> tuple[_BindingFileSchema, str]:
    if not path.is_file():
        raise BindingError(f"Binding file not found: {path}")

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise BindingError(f"Failed to read binding file {path}: {exc}") from exc

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    suffix = path.suffix.lower()

    parsed: Any
    if suffix in (".yaml", ".yml"):
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise BindingError(f"Invalid YAML syntax in binding file {path}: {exc}") from exc
    elif suffix == ".toml":
        try:
            parsed = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise BindingError(f"Invalid TOML syntax in binding file {path}: {exc}") from exc
    else:
        raise BindingError(
            f"Unsupported binding file extension {suffix!r} for {path}. "
            "Expected .yaml, .yml, or .toml."
        )

    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise BindingError(
            f"Binding file {path} must have a mapping/table at the root, "
            f"got {type(parsed).__name__}."
        )

    try:
        schema = _BindingFileSchema.model_validate(parsed)
    except ValidationError as exc:
        raise BindingError(f"Schema validation error in binding file {path}:\n{exc}") from exc

    return schema, file_hash


def _simple_item_to_raw(canonical: str, value: str | _SimpleTargetMap) -> _RawBindingEntry:
    if not canonical:
        raise BindingError("Empty canonical key is not allowed in `simple` bindings.")
    if isinstance(value, str):
        if _CJK_CHAR_RE.search(value):
            return _RawBindingEntry(canonical=canonical, zh=value)
        return _RawBindingEntry(canonical=canonical, en=value)

    payload: dict[str, Any] = {"canonical": canonical}
    for field_name in value.model_fields_set:
        payload[field_name] = getattr(value, field_name)
    return _RawBindingEntry.model_validate(payload)


def _compute_combined_hash(
    entries: Sequence[BindingEntry],
    context_notes: Sequence[str],
) -> str:
    canonical_payload = {
        "entries": [entry.model_dump(mode="json", by_alias=True) for entry in entries],
        "context_notes": list(context_notes),
    }
    encoded = json.dumps(
        canonical_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_bindings(paths: Sequence[Path | str]) -> MergedBindings:
    """Load and deterministically merge YAML/TOML binding files left-to-right."""
    if not paths:
        return MergedBindings(combined_hash=_compute_combined_hash((), ()))

    active: dict[str, BindingEntry] = {}
    disabled: dict[str, str] = {}
    last_source: dict[str, str] = {}
    override_trace: list[BindingOverrideRecord] = []
    context_notes: list[str] = []
    seen_notes: set[str] = set()
    source_files: list[str] = []
    source_hashes: dict[str, str] = {}

    for raw_path in paths:
        path = Path(raw_path)
        source_label = str(path)
        schema, file_hash = _parse_binding_file(path)

        source_files.append(source_label)
        source_hashes[source_label] = file_hash

        for note in schema.context_notes:
            cleaned = note.strip()
            if cleaned and cleaned not in seen_notes:
                seen_notes.add(cleaned)
                context_notes.append(cleaned)

        combined_raw: list[_RawBindingEntry] = [
            _simple_item_to_raw(key, val) for key, val in schema.simple.items()
        ]
        combined_raw.extend(schema.entries)

        for raw_entry in combined_raw:
            canonical = raw_entry.canonical
            prev_source = last_source.get(canonical)

            if raw_entry.disabled is True:
                active.pop(canonical, None)
                disabled[canonical] = source_label
                last_source[canonical] = source_label
                override_trace.append(
                    BindingOverrideRecord(
                        canonical=canonical,
                        source_file=source_label,
                        previous_source=prev_source,
                        action="disabled",
                        changed_fields=("disabled",),
                    )
                )
                continue

            if canonical in active:
                base = active[canonical]
                updates: dict[str, Any] = {"disabled": False}
                changed: list[str] = []
                for field_name in raw_entry.model_fields_set:
                    if field_name in ("canonical", "disabled"):
                        continue
                    new_val = getattr(raw_entry, field_name)
                    if new_val is None:
                        continue
                    updates[field_name] = new_val
                    changed.append(_FIELD_ALIAS_LABELS.get(field_name, field_name))

                merged_payload = base.model_dump(by_alias=False)
                merged_payload.update(updates)
                try:
                    updated_entry = BindingEntry.model_validate(merged_payload)
                except ValidationError as exc:
                    raise BindingError(
                        f"Invalid overridden binding {canonical!r} in {path}:\n{exc}"
                    ) from exc

                active[canonical] = updated_entry
                last_source[canonical] = source_label
                override_trace.append(
                    BindingOverrideRecord(
                        canonical=canonical,
                        source_file=source_label,
                        previous_source=prev_source,
                        action="overridden",
                        changed_fields=tuple(changed),
                    )
                )
                continue

            was_disabled = canonical in disabled
            if was_disabled:
                disabled.pop(canonical, None)

            new_payload: dict[str, Any] = {
                "canonical": canonical,
                "strict": (
                    raw_entry.strict
                    if raw_entry.strict is not None
                    else schema.defaults.strict
                ),
                "match_mode": (
                    raw_entry.match_mode
                    if raw_entry.match_mode is not None
                    else schema.defaults.match_mode
                ),
                "disabled": False,
            }
            if raw_entry.asr_aliases is not None:
                new_payload["asr_aliases"] = raw_entry.asr_aliases
            for field_name in ("zh", "zh_hans", "zh_hant", "zh_hk", "en", "note"):
                val = getattr(raw_entry, field_name)
                if val is not None:
                    new_payload[field_name] = val

            try:
                created_entry = BindingEntry.model_validate(new_payload)
            except ValidationError as exc:
                raise BindingError(
                    f"Invalid binding entry {canonical!r} in {path}:\n{exc}"
                ) from exc

            active[canonical] = created_entry
            last_source[canonical] = source_label
            override_trace.append(
                BindingOverrideRecord(
                    canonical=canonical,
                    source_file=source_label,
                    previous_source=prev_source,
                    action="reenabled" if was_disabled else "added",
                    changed_fields=tuple(
                        _FIELD_ALIAS_LABELS.get(f, f)
                        for f in raw_entry.model_fields_set
                        if f != "canonical"
                    ),
                )
            )

    active_entries = tuple(active.values())
    notes_tuple = tuple(context_notes)
    return MergedBindings(
        source_files=tuple(source_files),
        source_hashes=source_hashes,
        combined_hash=_compute_combined_hash(active_entries, notes_tuple),
        entries=active_entries,
        disabled_canonicals=tuple(disabled.keys()),
        context_notes=notes_tuple,
        override_trace=tuple(override_trace),
    )
