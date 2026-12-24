"""Configuration schema, TOML/env/CLI precedence loader, and video/ASMR mode resolution.

FROZEN CONTRACT (Milestone 1). Do not modify without lead approval.
"""

from __future__ import annotations

import copy
import hashlib
import os
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal

import platformdirs
from pydantic import Field, ValidationError, field_validator

from kotosub.languages import TargetLang, resolve_language
from kotosub.models import (
    BilingualOrder,
    BinauralMode,
    ConfigError,
    FrozenModel,
    LrcBilingualStyle,
    LyricsMode,
    OperatingMode,
    PreflightMode,
    SeparatorMode,
    SourceTrackMode,
    SubtitleFormat,
    VocalizationPolicy,
)


def parse_formats_spec(
    spec: str | Sequence[str | SubtitleFormat],
) -> tuple[SubtitleFormat, ...]:
    """Parse format specifiers (`srt`, `ass`, `lrc`, `vtt`, `both`, `all`, or lists)."""
    raw_tokens: list[str]
    if isinstance(spec, str):
        raw_tokens = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    else:
        raw_tokens = [
            tok.value if isinstance(tok, SubtitleFormat) else tok.strip().lower()
            for tok in spec
            if str(tok).strip()
        ]

    if not raw_tokens:
        raise ConfigError("At least one subtitle format must be specified.")

    expanded: list[SubtitleFormat] = []
    for token in raw_tokens:
        candidates: tuple[SubtitleFormat, ...]
        if token == "both":
            candidates = (SubtitleFormat.ASS, SubtitleFormat.SRT)
        elif token == "all":
            candidates = (
                SubtitleFormat.SRT,
                SubtitleFormat.ASS,
                SubtitleFormat.LRC,
                SubtitleFormat.VTT,
            )
        else:
            try:
                candidates = (SubtitleFormat(token),)
            except ValueError as exc:
                valid = ", ".join(f.value for f in SubtitleFormat)
                raise ConfigError(
                    f"Unsupported subtitle format {token!r}. Valid values: {valid}, both, all."
                ) from exc
        for item in candidates:
            if item not in expanded:
                expanded.append(item)

    return tuple(expanded)


class DefaultsConfig(FrozenModel):
    """`[defaults]` section of `config.toml`."""

    mode: OperatingMode = OperatingMode.VIDEO
    nsfw: bool = False
    target_lang: TargetLang = TargetLang.ZH_HANS
    source_track: SourceTrackMode = SourceTrackMode.OFF
    bilingual_order: BilingualOrder = BilingualOrder.TARGET_TOP
    formats: tuple[SubtitleFormat, ...] = (SubtitleFormat.ASS, SubtitleFormat.SRT)
    lyrics_mode: LyricsMode = LyricsMode.COMBINED
    cache_dir: str = ".kotosub_cache"

    @field_validator("target_lang", mode="before")
    @classmethod
    def _resolve_target_lang(cls, value: Any) -> TargetLang:
        if isinstance(value, (str, TargetLang)):
            return resolve_language(value)
        raise ValueError(f"Expected language string, got {type(value).__name__}.")

    @field_validator("formats", mode="before")
    @classmethod
    def _validate_formats(cls, value: Any) -> tuple[SubtitleFormat, ...]:
        if isinstance(value, str):
            return parse_formats_spec(value)
        if isinstance(value, (list, tuple)):
            return parse_formats_spec(value)
        raise ValueError(f"Expected format list or string, got {type(value).__name__}.")


class PreflightConfig(FrozenModel):
    """`[preflight]` section of `config.toml`."""

    enabled: bool = True
    mode: PreflightMode = PreflightMode.FAST
    fail_on_warn: bool = False
    write_markdown_report: bool = True
    probe_clip_seconds: float = Field(default=3.0, gt=0.0, le=30.0)


class IngestConfig(FrozenModel):
    """`[ingest]` section of `config.toml`."""

    ffmpeg_bin: str = "ffmpeg"
    sample_rate: int = Field(default=16000, gt=0)
    separator: SeparatorMode = SeparatorMode.TWO_PASS
    separator_cmd: str = ""


class AsmrConfig(FrozenModel):
    """`[asmr]` profile defaults applied when `mode == "asmr"`."""

    separator: SeparatorMode = SeparatorMode.NONE
    binaural_mode: BinauralMode = BinauralMode.MONO_MIX
    whisper_audio_filter: str = "highpass=f=80,dynaudnorm=f=150:g=15"
    vad_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    escalate_low_asr_confidence: bool = False
    default_formats: tuple[SubtitleFormat, ...] = (SubtitleFormat.LRC, SubtitleFormat.VTT)
    lrc_bilingual_style: LrcBilingualStyle = LrcBilingualStyle.SAME_TIMESTAMP

    @field_validator("default_formats", mode="before")
    @classmethod
    def _validate_default_formats(cls, value: Any) -> tuple[SubtitleFormat, ...]:
        if isinstance(value, str):
            return parse_formats_spec(value)
        if isinstance(value, (list, tuple)):
            return parse_formats_spec(value)
        raise ValueError(f"Expected format list or string, got {type(value).__name__}.")


class NsfwConfig(FrozenModel):
    """`[nsfw]` orthogonal content-policy settings applied when `defaults.nsfw == True`."""

    force_local_only: bool = True
    vocalization_policy: VocalizationPolicy = VocalizationPolicy.COMPACT
    video_separator: SeparatorMode = SeparatorMode.NONE
    preflight_refusal_probe: bool = True
    clean_temp_wavs: bool = True


class AsrConfig(FrozenModel):
    """`[asr]` section of `config.toml`."""

    backend: Literal["faster-whisper", "openai-http", "qwen3-asr-http"] = "qwen3-asr-http"
    model: str = "Qwen3-ASR-1.7B"
    endpoint: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = ""
    language: str = "ja"
    word_timestamps: bool = True
    low_confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class SegmentConfig(FrozenModel):
    """`[segment]` Stage 2.5 resegmentation & hallucination filter config."""

    filter_hallucinations: bool = True
    resegment_clauses: bool = True
    min_pause_ms: int = Field(default=250, ge=0)
    max_cue_duration_ms: int = Field(default=6000, gt=0)
    max_cue_chars_ja: int = Field(default=28, gt=0)
    vocalization_policy: VocalizationPolicy | None = None


class LocalLlmConfig(FrozenModel):
    """`[llm.local]` section of `config.toml`."""

    base_url: str = "http://127.0.0.1:8080/v1"
    api_key_env: str = ""
    model: str = "qwen3-14b-instruct"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_s: float = Field(default=120.0, gt=0.0)
    batch_size: int = Field(default=25, gt=0)
    context_window: int = Field(default=3, ge=0)
    resume_checkpoints: bool = True
    extra_body: dict[str, Any] = Field(default_factory=dict)


class FrontierLlmConfig(FrozenModel):
    """`[llm.frontier]` section of `config.toml`.

    Note: The batch pass-rate escalation threshold is normalized everywhere as
    `batch_escalate_threshold`.
    """

    enabled: bool = False
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "KOTOSUB_FRONTIER_API_KEY"
    model: str = "gpt-5-mini"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_s: float = Field(default=120.0, gt=0.0)
    batch_escalate_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    escalate_low_asr_confidence: bool = True
    max_retries: int = Field(default=1, ge=0)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class LlmConfig(FrozenModel):
    """`[llm]` section combining local and optional frontier backends."""

    local: LocalLlmConfig = Field(default_factory=LocalLlmConfig)
    frontier: FrontierLlmConfig = Field(default_factory=FrontierLlmConfig)


class VerifyConfig(FrozenModel):
    """`[verify]` deterministic verifier thresholds."""

    max_cps_zh: float = Field(default=12.0, gt=0.0)
    max_cps_en: float = Field(default=20.0, gt=0.0)
    max_cps_ja: float = Field(default=10.0, gt=0.0)
    budget_headroom: float = Field(default=1.15, ge=1.0)
    max_jp_leak_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    check_zh_script_purity: bool = True
    enforce_strict_bindings: bool = True
    detect_llm_refusal: bool = True


class AssSubtitleConfig(FrozenModel):
    """`[subtitles.ass]` visual styling & geometry defaults."""

    auto_video_resolution: bool = True
    fallback_res_x: int = Field(default=1920, gt=0)
    fallback_res_y: int = Field(default=1080, gt=0)
    max_line_visual_width: int = Field(default=42, gt=0)
    font_zh_hans: str = "Noto Sans CJK SC"
    font_zh_hant: str = "Noto Sans CJK TC"
    font_zh_hk: str = "Noto Sans CJK HK"
    font_ja: str = "Noto Sans CJK JP"
    font_en: str = "Noto Sans"
    dialogue_size: int = Field(default=54, gt=0)
    dialogue_alignment: int = Field(default=2, ge=1, le=9)
    lyrics_size: int = Field(default=44, gt=0)
    lyrics_alignment: int = Field(default=8, ge=1, le=9)
    source_scale: float = Field(default=0.78, gt=0.0, le=2.0)


class SubtitlesConfig(FrozenModel):
    """`[subtitles]` container section."""

    ass: AssSubtitleConfig = Field(default_factory=AssSubtitleConfig)


class KotosubConfig(FrozenModel):
    """Root validated configuration model for `kotosub`."""

    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    preflight: PreflightConfig = Field(default_factory=PreflightConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    asmr: AsmrConfig = Field(default_factory=AsmrConfig)
    nsfw: NsfwConfig = Field(default_factory=NsfwConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    segment: SegmentConfig = Field(default_factory=SegmentConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    subtitles: SubtitlesConfig = Field(default_factory=SubtitlesConfig)

    def config_digest(self) -> str:
        """Return a deterministic SHA-256 hex digest of this resolved configuration."""
        payload = self.model_dump_json().encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def effective_frontier_enabled(self) -> bool:
        """Return True iff frontier escalation is permitted under active NSFW policy."""
        if self.defaults.nsfw and self.nsfw.force_local_only:
            return False
        return self.llm.frontier.enabled

    def effective_vocalization_policy(self) -> VocalizationPolicy | None:
        """Return the active Stage 2.5 vocalization policy, or None when inactive."""
        if self.segment.vocalization_policy is not None:
            return self.segment.vocalization_policy
        if self.defaults.nsfw:
            return self.nsfw.vocalization_policy
        return None


class CliOverrides(FrozenModel):
    """Explicit CLI flag overrides applied with highest precedence."""

    mode: OperatingMode | None = None
    nsfw: bool | None = None
    vocalization_policy: VocalizationPolicy | None = None
    target_lang: str | TargetLang | None = None
    source_track: SourceTrackMode | None = None
    bilingual_order: BilingualOrder | None = None
    formats: tuple[SubtitleFormat, ...] | str | None = None
    lyrics_mode: LyricsMode | None = None
    cache_dir: str | None = None
    separator: SeparatorMode | None = None
    binaural_mode: BinauralMode | None = None
    preflight_mode: PreflightMode | None = None
    skip_preflight: bool | None = None
    fail_on_warn: bool | None = None
    no_escalate: bool | None = None
    no_resume: bool | None = None
    vad_threshold: float | None = None
    escalate_low_asr_confidence: bool | None = None


_ENV_VAR_PATHS: Final[dict[str, tuple[tuple[str, ...], str]]] = {
    "KOTOSUB_MODE": (("defaults", "mode"), "str"),
    "KOTOSUB_NSFW": (("defaults", "nsfw"), "bool"),
    "KOTOSUB_VOCALIZATION_POLICY": (("nsfw", "vocalization_policy"), "str"),
    "KOTOSUB_NSFW_FORCE_LOCAL_ONLY": (("nsfw", "force_local_only"), "bool"),
    "KOTOSUB_NSFW_VIDEO_SEPARATOR": (("nsfw", "video_separator"), "str"),
    "KOTOSUB_NSFW_PREFLIGHT_REFUSAL_PROBE": (("nsfw", "preflight_refusal_probe"), "bool"),
    "KOTOSUB_NSFW_CLEAN_TEMP_WAVS": (("nsfw", "clean_temp_wavs"), "bool"),
    "KOTOSUB_TARGET_LANG": (("defaults", "target_lang"), "str"),
    "KOTOSUB_SOURCE_TRACK": (("defaults", "source_track"), "str"),
    "KOTOSUB_BILINGUAL_ORDER": (("defaults", "bilingual_order"), "str"),
    "KOTOSUB_FORMATS": (("defaults", "formats"), "formats"),
    "KOTOSUB_LYRICS_MODE": (("defaults", "lyrics_mode"), "str"),
    "KOTOSUB_CACHE_DIR": (("defaults", "cache_dir"), "str"),
    "KOTOSUB_PREFLIGHT_ENABLED": (("preflight", "enabled"), "bool"),
    "KOTOSUB_PREFLIGHT_MODE": (("preflight", "mode"), "str"),
    "KOTOSUB_PREFLIGHT_FAIL_ON_WARN": (("preflight", "fail_on_warn"), "bool"),
    "KOTOSUB_FFMPEG_BIN": (("ingest", "ffmpeg_bin"), "str"),
    "KOTOSUB_SEPARATOR": (("ingest", "separator"), "str"),
    "KOTOSUB_SEPARATOR_CMD": (("ingest", "separator_cmd"), "str"),
    "KOTOSUB_BINAURAL_MODE": (("asmr", "binaural_mode"), "str"),
    "KOTOSUB_ASR_BACKEND": (("asr", "backend"), "str"),
    "KOTOSUB_ASR_MODEL": (("asr", "model"), "str"),
    "KOTOSUB_ASR_ENDPOINT": (("asr", "endpoint"), "str"),
    "KOTOSUB_ASR_API_KEY_ENV": (("asr", "api_key_env"), "str"),
    "KOTOSUB_ASR_VAD_THRESHOLD": (("asr", "vad_threshold"), "float"),
    "KOTOSUB_LLM_LOCAL_BASE_URL": (("llm", "local", "base_url"), "str"),
    "KOTOSUB_LLM_LOCAL_MODEL": (("llm", "local", "model"), "str"),
    "KOTOSUB_LLM_LOCAL_BATCH_SIZE": (("llm", "local", "batch_size"), "int"),
    "KOTOSUB_LLM_LOCAL_TEMPERATURE": (("llm", "local", "temperature"), "float"),
    "KOTOSUB_LLM_LOCAL_TIMEOUT_S": (("llm", "local", "timeout_s"), "float"),
    "KOTOSUB_LLM_FRONTIER_ENABLED": (("llm", "frontier", "enabled"), "bool"),
    "KOTOSUB_LLM_FRONTIER_BASE_URL": (("llm", "frontier", "base_url"), "str"),
    "KOTOSUB_LLM_FRONTIER_MODEL": (("llm", "frontier", "model"), "str"),
    "KOTOSUB_LLM_FRONTIER_BATCH_ESCALATE_THRESHOLD": (
        ("llm", "frontier", "batch_escalate_threshold"),
        "float",
    ),
    "KOTOSUB_LLM_FRONTIER_ESCALATE_LOW_ASR_CONFIDENCE": (
        ("llm", "frontier", "escalate_low_asr_confidence"),
        "bool",
    ),
}


def _parse_bool(raw: str, var_name: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"Invalid boolean value {raw!r} for environment variable {var_name}.")


def _coerce_env_value(raw: str, kind: str, var_name: str) -> Any:
    if kind == "str":
        return raw
    if kind == "bool":
        return _parse_bool(raw, var_name)
    if kind == "int":
        try:
            return int(raw.strip())
        except ValueError as exc:
            raise ConfigError(
                f"Invalid integer value {raw!r} for environment variable {var_name}."
            ) from exc
    if kind == "float":
        try:
            return float(raw.strip())
        except ValueError as exc:
            raise ConfigError(
                f"Invalid float value {raw!r} for environment variable {var_name}."
            ) from exc
    if kind == "formats":
        return parse_formats_spec(raw)
    return raw


def _parse_generic_env_value(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(raw.strip())
    except ValueError:
        pass
    try:
        return float(raw.strip())
    except ValueError:
        pass
    return raw


def _set_nested(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cursor = target
    for key in path[:-1]:
        existing = cursor.get(key)
        if not isinstance(existing, dict):
            existing = {}
            cursor[key] = existing
        cursor = existing
    cursor[path[-1]] = value


def discover_config_path(
    explicit: Path | None = None,
    *,
    cwd: Path | None = None,
) -> Path | None:
    """Locate `kotosub.toml` / `config.toml` via explicit path, CWD, or platform config dir."""
    if explicit is not None:
        if not explicit.is_file():
            raise ConfigError(f"Configuration file not found: {explicit}")
        return explicit

    search_cwd = cwd if cwd is not None else Path.cwd()
    candidates = (
        search_cwd / "kotosub.toml",
        search_cwd / "config.toml",
        Path(platformdirs.user_config_dir("kotosub")) / "config.toml",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _apply_env_overrides(
    raw_data: dict[str, Any],
    env: Mapping[str, str],
) -> set[str]:
    explicit_paths: set[str] = set()

    for var_name, (path, kind) in _ENV_VAR_PATHS.items():
        if var_name in env and env[var_name] != "":
            coerced = _coerce_env_value(env[var_name], kind, var_name)
            _set_nested(raw_data, path, coerced)
            explicit_paths.add(".".join(path))

    # Support structured KOTOSUB__SECTION__KEY overrides (e.g., KOTOSUB__LLM__LOCAL__BATCH_SIZE)
    for var_name, raw_val in sorted(env.items()):
        if not var_name.startswith("KOTOSUB__") or raw_val == "":
            continue
        parts = tuple(segment.lower() for segment in var_name.split("__")[1:] if segment)
        if len(parts) < 2:
            raise ConfigError(
                f"Malformed structured env var {var_name!r}; expected KOTOSUB__<SECTION>__<KEY>."
            )
        _set_nested(raw_data, parts, _parse_generic_env_value(raw_val))
        explicit_paths.add(".".join(parts))

    if (
        "nsfw.vocalization_policy" in explicit_paths
        and "segment.vocalization_policy" not in explicit_paths
    ):
        nsfw_section = raw_data.get("nsfw")
        if isinstance(nsfw_section, dict) and "vocalization_policy" in nsfw_section:
            _set_nested(
                raw_data,
                ("segment", "vocalization_policy"),
                nsfw_section["vocalization_policy"],
            )
            explicit_paths.add("segment.vocalization_policy")

    return explicit_paths


def _apply_cli_overrides(
    raw_data: dict[str, Any],
    overrides: CliOverrides,
) -> set[str]:
    explicit_paths: set[str] = set()

    def _set(path: tuple[str, ...], value: Any) -> None:
        _set_nested(raw_data, path, value)
        explicit_paths.add(".".join(path))

    if overrides.mode is not None:
        _set(("defaults", "mode"), overrides.mode)
    if overrides.nsfw is not None:
        _set(("defaults", "nsfw"), overrides.nsfw)
    if overrides.vocalization_policy is not None:
        _set(("nsfw", "vocalization_policy"), overrides.vocalization_policy)
        _set(("segment", "vocalization_policy"), overrides.vocalization_policy)
    if overrides.target_lang is not None:
        _set(("defaults", "target_lang"), overrides.target_lang)
    if overrides.source_track is not None:
        _set(("defaults", "source_track"), overrides.source_track)
    if overrides.bilingual_order is not None:
        _set(("defaults", "bilingual_order"), overrides.bilingual_order)
    if overrides.formats is not None:
        _set(("defaults", "formats"), parse_formats_spec(overrides.formats))
    if overrides.lyrics_mode is not None:
        _set(("defaults", "lyrics_mode"), overrides.lyrics_mode)
    if overrides.cache_dir is not None:
        _set(("defaults", "cache_dir"), overrides.cache_dir)
    if overrides.separator is not None:
        _set(("ingest", "separator"), overrides.separator)
    if overrides.binaural_mode is not None:
        _set(("asmr", "binaural_mode"), overrides.binaural_mode)
    if overrides.preflight_mode is not None:
        _set(("preflight", "mode"), overrides.preflight_mode)
        if overrides.preflight_mode == PreflightMode.OFF:
            _set(("preflight", "enabled"), False)
    if overrides.skip_preflight is True:
        _set(("preflight", "enabled"), False)
        _set(("preflight", "mode"), PreflightMode.OFF)
    if overrides.fail_on_warn is not None:
        _set(("preflight", "fail_on_warn"), overrides.fail_on_warn)
    if overrides.no_escalate is True:
        _set(("llm", "frontier", "enabled"), False)
    if overrides.no_resume is True:
        _set(("llm", "local", "resume_checkpoints"), False)
    if overrides.vad_threshold is not None:
        _set(("asr", "vad_threshold"), overrides.vad_threshold)
    if overrides.escalate_low_asr_confidence is not None:
        _set(
            ("llm", "frontier", "escalate_low_asr_confidence"),
            overrides.escalate_low_asr_confidence,
        )

    return explicit_paths


def resolve_mode_profile(
    config: KotosubConfig,
    *,
    explicit_override_paths: set[str] | frozenset[str] = frozenset(),
) -> KotosubConfig:
    """Apply `[asmr]` media profile defaults and orthogonal `[nsfw]` policy cleanly.

    Any field explicitly set via environment variables or CLI flags takes precedence
    over mode defaults, except `[nsfw].force_local_only = true` which hard-disables
    frontier escalation whenever `defaults.nsfw` is active.
    """
    defaults = config.defaults
    ingest = config.ingest
    asr = config.asr
    frontier = config.llm.frontier
    changed = False

    if config.defaults.mode == OperatingMode.ASMR:
        if "defaults.formats" not in explicit_override_paths:
            defaults = defaults.model_copy(update={"formats": config.asmr.default_formats})
            changed = True
        if "ingest.separator" not in explicit_override_paths:
            ingest = ingest.model_copy(update={"separator": config.asmr.separator})
            changed = True
        if "asr.vad_threshold" not in explicit_override_paths:
            asr = asr.model_copy(update={"vad_threshold": config.asmr.vad_threshold})
            changed = True
        if "llm.frontier.escalate_low_asr_confidence" not in explicit_override_paths:
            frontier = frontier.model_copy(
                update={"escalate_low_asr_confidence": config.asmr.escalate_low_asr_confidence}
            )
            changed = True

    if config.defaults.nsfw:
        if (
            config.defaults.mode == OperatingMode.VIDEO
            and "ingest.separator" not in explicit_override_paths
        ):
            ingest = ingest.model_copy(update={"separator": config.nsfw.video_separator})
            changed = True
        if config.nsfw.force_local_only and frontier.enabled:
            frontier = frontier.model_copy(update={"enabled": False})
            changed = True

    if not changed:
        return config

    return config.model_copy(
        update={
            "defaults": defaults,
            "ingest": ingest,
            "asr": asr,
            "llm": config.llm.model_copy(update={"frontier": frontier}),
        }
    )


def load_config(
    config_path: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cli_overrides: CliOverrides | None = None,
    discover: bool = True,
    cwd: Path | None = None,
) -> KotosubConfig:
    """Load and resolve configuration with precedence: defaults < TOML < env < CLI.

    After validating strict schemas, applies `[asmr]` profile defaults when
    the effective `defaults.mode` is `asmr` (respecting explicit env/CLI overrides).
    """
    resolved_path: Path | None
    if config_path is not None:
        resolved_path = discover_config_path(config_path)
    elif discover:
        resolved_path = discover_config_path(None, cwd=cwd)
    else:
        resolved_path = None

    raw_data: dict[str, Any] = {}
    if resolved_path is not None:
        try:
            toml_text = resolved_path.read_text(encoding="utf-8")
            parsed = tomllib.loads(toml_text)
        except OSError as exc:
            raise ConfigError(f"Failed to read config file {resolved_path}: {exc}") from exc
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Invalid TOML syntax in {resolved_path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ConfigError(f"Config root in {resolved_path} must be a TOML table.")
        raw_data = copy.deepcopy(parsed)

    effective_env: Mapping[str, str] = os.environ if env is None else env
    explicit_paths = _apply_env_overrides(raw_data, effective_env)
    if cli_overrides is not None:
        explicit_paths |= _apply_cli_overrides(raw_data, cli_overrides)

    try:
        validated = KotosubConfig.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation error:\n{exc}") from exc

    return resolve_mode_profile(validated, explicit_override_paths=explicit_paths)
