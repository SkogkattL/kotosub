"""Frozen Pydantic data contracts, enums, and deterministic exit codes.

FROZEN CONTRACT (Milestone 1). Do not modify without lead approval.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kotosub.languages import TargetLang, binding_fallback_chain, resolve_language


class StrictModel(BaseModel):
    """Base Pydantic model forbidding unknown fields."""

    model_config = ConfigDict(extra="forbid")


class FrozenModel(BaseModel):
    """Immutable base Pydantic model forbidding unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ExitCode(IntEnum):
    """Deterministic CLI exit codes per the kotosub subprocess contract."""

    OK = 0
    INTERNAL_ERROR = 1
    FLAGGED = 2
    CONFIG_ERROR = 10
    PREFLIGHT_FAILED = 15
    INGEST_ERROR = 20
    ASR_ERROR = 30
    LLM_ERROR = 40


class KotosubError(Exception):
    """Base domain exception carrying a deterministic `ExitCode`."""

    exit_code: ExitCode = ExitCode.INTERNAL_ERROR

    def __init__(self, message: str, *, exit_code: ExitCode | None = None) -> None:
        super().__init__(message)
        self.message = message
        if exit_code is not None:
            self.exit_code = exit_code


class ConfigError(KotosubError):
    """Invalid CLI arguments or `config.toml` validation error."""

    exit_code: ExitCode = ExitCode.CONFIG_ERROR


class BindingError(KotosubError):
    """Binding file load, merge, or schema validation error."""

    exit_code: ExitCode = ExitCode.CONFIG_ERROR


class PreflightError(KotosubError):
    """Pre-flight smoke test aborted execution."""

    exit_code: ExitCode = ExitCode.PREFLIGHT_FAILED


class IngestError(KotosubError):
    """Media ingest (`ffmpeg`), subtitle parsing, or audio separation error."""

    exit_code: ExitCode = ExitCode.INGEST_ERROR


class AsrError(KotosubError):
    """ASR transcription failure or missing cache on `retranslate`."""

    exit_code: ExitCode = ExitCode.ASR_ERROR


class LlmError(KotosubError):
    """Translation backend unreachable, auth error, or unrecoverable API failure."""

    exit_code: ExitCode = ExitCode.LLM_ERROR


class OperatingMode(StrEnum):
    """First-class operating modes."""

    VIDEO = "video"
    ASMR = "asmr"


class VocalizationPolicy(StrEnum):
    """Handling policy for repetitive non-speech vocalization/breathing loops."""

    DROP = "drop"
    COMPACT = "compact"
    KEEP = "keep"


class BinauralMode(StrEnum):
    """Channel handling options for stereo/binaural ASMR audio."""

    MONO_MIX = "mono_mix"
    LEFT = "left"
    RIGHT = "right"
    DUAL_MERGE = "dual_merge"


class StemKind(StrEnum):
    """Audio stem or cue track classification."""

    DIALOGUE = "dialogue"
    VOCALS = "vocals"
    LYRICS = "lyrics"
    MUSIC = "music"
    SFX = "sfx"
    MIX = "mix"


class SeparatorMode(StrEnum):
    """Audio separation backend modes."""

    NONE = "none"
    TWO_PASS = "2pass"
    CUSTOM = "custom"
    THREE_STEM = "3stem"


class SourceTrackMode(StrEnum):
    """Japanese source track output modes."""

    OFF = "off"
    BILINGUAL = "bilingual"
    SEPARATE = "separate"


class BilingualOrder(StrEnum):
    """Vertical line stacking order for bilingual subtitles."""

    TARGET_TOP = "target_top"
    SOURCE_TOP = "source_top"


class SubtitleFormat(StrEnum):
    """Supported subtitle output formats."""

    SRT = "srt"
    ASS = "ass"
    LRC = "lrc"
    VTT = "vtt"


class LyricsMode(StrEnum):
    """How lyrics cues are emitted relative to dialogue cues."""

    COMBINED = "combined"
    SEPARATE = "separate"
    OFF = "off"


class LrcBilingualStyle(StrEnum):
    """Formatting style for bilingual `.lrc` lines."""

    SAME_TIMESTAMP = "same_timestamp"
    INLINE = "inline"


class PreflightMode(StrEnum):
    """Pre-flight smoke test depth."""

    FAST = "fast"
    FULL = "full"
    OFF = "off"


class MatchMode(StrEnum):
    """Matching semantics for terminology bindings."""

    EXACT = "exact"
    BOUNDARY = "boundary"
    REGEX = "regex"


class CheckStatus(StrEnum):
    """Outcome of a single smoke test or diagnostic check."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


class RunStatus(StrEnum):
    """Overall run completion status written to `*.report.json`."""

    SUCCESS = "success"
    FLAGGED = "flagged"
    ABORTED_PREFLIGHT = "aborted_preflight"
    FAILED = "failed"


class FlagSeverity(StrEnum):
    """Severity level for verification flags and binding diagnostics."""

    WARNING = "warning"
    ERROR = "error"


class FlagCode(StrEnum):
    """Standard deterministic verification and diagnostic flag codes."""

    ERR_ID_MISMATCH = "ERR_ID_MISMATCH"
    ERR_BINDING_MISSING = "ERR_BINDING_MISSING"
    ERR_CPS_EXCEEDED = "ERR_CPS_EXCEEDED"
    ERR_JP_LEAK = "ERR_JP_LEAK"
    ERR_ZH_SCRIPT_PURITY = "ERR_ZH_SCRIPT_PURITY"
    ERR_LLM_REFUSAL = "ERR_LLM_REFUSAL"
    ERR_EMPTY_TRANSLATION = "ERR_EMPTY_TRANSLATION"
    ERR_PARSE_JSON = "ERR_PARSE_JSON"
    WARN_LOW_ASR_CONFIDENCE = "WARN_LOW_ASR_CONFIDENCE"
    WARN_SINGLE_KANJI_STRICT = "WARN_SINGLE_KANJI_STRICT"
    WARN_ZH_SCRIPT_MISMATCH = "WARN_ZH_SCRIPT_MISMATCH"
    WARN_MISSING_TARGET_VARIANT = "WARN_MISSING_TARGET_VARIANT"


class WordTimestamp(FrozenModel):
    """Immutable word-level timestamp emitted by ASR."""

    word: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_time_order(self) -> Self:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"WordTimestamp end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms})."
            )
        return self


class Cue(FrozenModel):
    """Immutable subtitle cue with locked timing and stage-populated text fields."""

    cue_id: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    raw_text: str
    normalized_text: str | None = None
    translated_text: str | None = None
    words: tuple[WordTimestamp, ...] = ()
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    speaker_id: str | None = None
    stem_kind: StemKind = StemKind.DIALOGUE

    @model_validator(mode="after")
    def _validate_time_order(self) -> Self:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"Cue {self.cue_id}: end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms})."
            )
        return self

    @property
    def duration_ms(self) -> int:
        """Locked duration in milliseconds."""
        return self.end_ms - self.start_ms

    @property
    def source_text(self) -> str:
        """Normalized Japanese source if available, otherwise raw ASR text."""
        return self.normalized_text if self.normalized_text is not None else self.raw_text


class MediaInfo(FrozenModel):
    """Probed media stream geometry and audio characteristics."""

    path: str
    duration_ms: int | None = Field(default=None, ge=0)
    has_audio: bool = True
    has_video: bool = False
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    audio_channels: int | None = Field(default=None, gt=0)
    audio_sample_rate: int | None = Field(default=None, gt=0)
    audio_codec: str | None = None
    video_codec: str | None = None
    subtitle_streams: tuple[str, ...] = ()


class TranscriptCache(FrozenModel):
    """Immutable cached ASR transcription payload persisted under `.kotosub_cache`."""

    schema_version: int = Field(default=1, ge=1)
    cache_key: str = Field(min_length=1)
    media_hash: str = Field(min_length=1)
    source_path: str
    separator_mode: str
    asr_backend: str
    asr_model: str
    language: str = "ja"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    media_info: MediaInfo | None = None
    cues: tuple[Cue, ...] = ()


class BindingEntry(BaseModel):
    """Immutable variant-aware terminology binding entry."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    canonical: str = Field(min_length=1)
    asr_aliases: tuple[str, ...] = ()
    zh: str | None = None
    zh_hans: str | None = Field(default=None, alias="zh-Hans")
    zh_hant: str | None = Field(default=None, alias="zh-Hant")
    zh_hk: str | None = Field(default=None, alias="zh-HK")
    en: str | None = None
    note: str | None = None
    strict: bool = True
    match_mode: MatchMode = MatchMode.EXACT
    disabled: bool = False

    @model_validator(mode="after")
    def _validate_regex(self) -> Self:
        if self.match_mode == MatchMode.REGEX and not self.disabled:
            try:
                re.compile(self.canonical)
            except re.error as exc:
                raise ValueError(
                    f"Invalid regex in binding canonical {self.canonical!r}: {exc}"
                ) from exc
        return self

    def resolve_target(self, target: TargetLang | str) -> str | None:
        """Resolve the target translation string using the deterministic fallback chain."""
        resolved_lang = resolve_language(target)
        field_values: dict[str, str | None] = {
            "zh-Hans": self.zh_hans,
            "zh-Hant": self.zh_hant,
            "zh-HK": self.zh_hk,
            "zh": self.zh,
            "en": self.en,
            "canonical": self.canonical,
        }
        for key in binding_fallback_chain(resolved_lang):
            value = field_values.get(key)
            if value is not None:
                return value
        return None


class BindingOverrideRecord(FrozenModel):
    """Audit trace record for left-to-right stacked binding resolution."""

    canonical: str
    source_file: str
    previous_source: str | None = None
    action: Literal["added", "overridden", "disabled", "reenabled"]
    changed_fields: tuple[str, ...] = ()


class BindingDiagnostic(FrozenModel):
    """Diagnostic warning or error emitted by `check-bindings` or smoketest Step 2."""

    code: str
    severity: FlagSeverity = FlagSeverity.WARNING
    canonical: str | None = None
    source_file: str | None = None
    message: str
    suggestion: str | None = None


class MergedBindings(FrozenModel):
    """Deterministically merged bindings from one or more YAML/TOML files."""

    source_files: tuple[str, ...] = ()
    source_hashes: dict[str, str] = Field(default_factory=dict)
    combined_hash: str = ""
    entries: tuple[BindingEntry, ...] = ()
    disabled_canonicals: tuple[str, ...] = ()
    context_notes: tuple[str, ...] = ()
    override_trace: tuple[BindingOverrideRecord, ...] = ()

    def by_canonical(self) -> dict[str, BindingEntry]:
        """Return a mapping from canonical Japanese term to active `BindingEntry`."""
        return {entry.canonical: entry for entry in self.entries}

    def active_for_target(self, target: TargetLang | str) -> tuple[BindingEntry, ...]:
        """Return active entries that resolve to a non-null value for `target`."""
        resolved = resolve_language(target)
        return tuple(entry for entry in self.entries if entry.resolve_target(resolved) is not None)


class VerificationFlag(FrozenModel):
    """Single deterministic QA flag attached to a cue."""

    cue_id: int = Field(ge=0)
    code: str
    severity: FlagSeverity = FlagSeverity.ERROR
    message: str
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    source_text: str | None = None
    translated_text: str | None = None
    details: dict[str, str | int | float | bool] = Field(default_factory=dict)


class SmokeTestCheck(FrozenModel):
    """Result of one step/check in the pre-flight or standalone smoke test."""

    id: str = Field(min_length=1)
    step: int = Field(ge=1, le=6)
    name: str
    status: CheckStatus
    latency_ms: int = Field(default=0, ge=0)
    message: str = ""
    error_code: str | None = None
    raw_snippet: str | None = None
    suggested_fix: str | None = None
    details: dict[str, str | int | float | bool] = Field(default_factory=dict)


class SmokeTestReport(FrozenModel):
    """Full structured report written to `*.smoketest.report.json` and `.md`."""

    schema_version: int = Field(default=1, ge=1)
    mode: PreflightMode
    passed: bool
    status: CheckStatus
    fail_on_warn: bool = False
    target_lang: TargetLang
    operating_mode: OperatingMode = OperatingMode.VIDEO
    nsfw: bool = False
    media_path: str | None = None
    config_digest: str = ""
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_latency_ms: int = Field(default=0, ge=0)
    checks: tuple[SmokeTestCheck, ...] = ()


class ModelMetadata(FrozenModel):
    """Model and adapter metadata captured in `RunReport` for auditability."""

    asr_backend: str | None = None
    asr_model: str | None = None
    separator: str = SeparatorMode.NONE.value
    local_llm_model: str | None = None
    local_llm_base_url: str | None = None
    frontier_llm_enabled: bool = False
    frontier_llm_model: str | None = None


class RunReport(FrozenModel):
    """Always-on per-track audit report written to `*.report.json`."""

    schema_version: int = Field(default=1, ge=1)
    status: RunStatus
    exit_code: ExitCode
    operating_mode: OperatingMode = OperatingMode.VIDEO
    nsfw: bool = False
    vocalization_policy: VocalizationPolicy = VocalizationPolicy.COMPACT
    target_lang: TargetLang
    input_path: str
    outputs: tuple[str, ...] = ()
    config_digest: str = ""
    binding_files: tuple[str, ...] = ()
    binding_hashes: dict[str, str] = Field(default_factory=dict)
    models: ModelMetadata = Field(default_factory=ModelMetadata)
    media_info: MediaInfo | None = None
    preflight: SmokeTestReport | None = None
    total_cues: int = Field(default=0, ge=0)
    passed_cues: int = Field(default=0, ge=0)
    flagged_cues_count: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    escalated_cues: int = Field(default=0, ge=0)
    escalated_batches: int = Field(default=0, ge=0)
    asr_cached: bool = False
    resumed_batches: int = Field(default=0, ge=0)
    flagged_cues: tuple[VerificationFlag, ...] = ()
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_ms: int = Field(default=0, ge=0)
    error_message: str | None = None


class BatchRunReport(FrozenModel):
    """Folder-level batch summary written to `kotosub.batch.report.json`."""

    schema_version: int = Field(default=1, ge=1)
    status: RunStatus
    exit_code: ExitCode
    operating_mode: OperatingMode
    nsfw: bool = False
    target_lang: TargetLang
    input_dir: str
    output_dir: str
    config_digest: str = ""
    binding_files: tuple[str, ...] = ()
    binding_hashes: dict[str, str] = Field(default_factory=dict)
    preflight: SmokeTestReport | None = None
    total_tracks: int = Field(default=0, ge=0)
    succeeded_tracks: int = Field(default=0, ge=0)
    flagged_tracks: int = Field(default=0, ge=0)
    failed_tracks: int = Field(default=0, ge=0)
    total_cues: int = Field(default=0, ge=0)
    total_flagged_cues: int = Field(default=0, ge=0)
    overall_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    track_reports: tuple[str, ...] = ()
    tracks: tuple[RunReport, ...] = ()
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_ms: int = Field(default=0, ge=0)
