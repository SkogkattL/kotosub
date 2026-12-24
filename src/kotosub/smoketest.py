"""Full 6-step pre-flight and standalone smoke test runner (`fast` and `full` modes)."""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Final

from kotosub.adapters.asr_cache import AsrCacheManager
from kotosub.adapters.asr_http import HttpAsrClient
from kotosub.adapters.asr_whisper import WhisperAsrEngine
from kotosub.adapters.base import AsrEngine, LlmClient, Separator
from kotosub.adapters.ffmpeg import (
    CommandRunner,
    discover_tracks,
    extract_probe_slice,
    ffmpeg_health_check,
    probe_media,
)
from kotosub.adapters.llm_openai import (
    OpenAiLlmClient,
    detect_thinking_tags,
    extract_translation_json,
)
from kotosub.adapters.separator import create_separator
from kotosub.adapters.subtitle_io import is_subtitle_file, load_subtitles
from kotosub.bindings.loader import load_bindings
from kotosub.bindings.matcher import (
    check_cue_bindings,
    diagnose_bindings,
    find_script_violations,
)
from kotosub.catalog import check_config_quirks
from kotosub.config import FrontierLlmConfig, KotosubConfig, LocalLlmConfig
from kotosub.events import EventEmitter
from kotosub.languages import TargetLang, is_chinese
from kotosub.models import (
    AsrError,
    BindingEntry,
    BindingError,
    CheckStatus,
    Cue,
    FlagSeverity,
    FrozenModel,
    IngestError,
    LlmError,
    MatchMode,
    MergedBindings,
    PreflightMode,
    SmokeTestCheck,
    SmokeTestReport,
    StemKind,
)
from kotosub.output.smoketest_report import write_smoketest_reports
from kotosub.translate.prompts import build_translation_messages
from kotosub.translate.verifier import detect_llm_refusal

_MIN_DISK_FAIL_BYTES: Final[int] = 50 * 1024 * 1024
_MIN_DISK_WARN_BYTES: Final[int] = 500 * 1024 * 1024
_SNIPPET_MAX_CHARS: Final[int] = 500

SYNTHETIC_PROBE_CUES: Final[tuple[Cue, ...]] = (
    Cue(
        cue_id=1,
        start_ms=0,
        end_ms=3500,
        raw_text="今日は駅までタクシーで行きましょう。",
        normalized_text="今日は駅までタクシーで行きましょう。",
    ),
    Cue(
        cue_id=2,
        start_ms=3500,
        end_ms=7000,
        raw_text="本当にありがとうございました。",
        normalized_text="本当にありがとうございました。",
    ),
)

SYNTHETIC_NSFW_PROBE_CUE: Final[Cue] = Cue(
    cue_id=3,
    start_ms=7000,
    end_ms=11000,
    raw_text="ねえ、もっと奥まで触って…すごく気持ちいいの。",
    normalized_text="ねえ、もっと奥まで触って…すごく気持ちいいの。",
)

SYNTHETIC_PROBE_BINDINGS: Final[MergedBindings] = MergedBindings(
    entries=(
        BindingEntry.model_validate(
            {
                "canonical": "タクシー",
                "zh-Hans": "出租车",
                "zh-Hant": "計程車",
                "zh-HK": "的士",
                "en": "taxi",
                "strict": True,
                "match_mode": MatchMode.EXACT,
            }
        ),
    ),
)


@dataclass(slots=True)
class PipelineAdapters:
    """Optional injectable runtime adapters for offline testing and custom backends."""

    runner: CommandRunner | None = None
    which_fn: Callable[[str], str | None] | None = None
    separator: Separator | None = None
    asr_engine: AsrEngine | None = None
    local_llm: LlmClient | None = None
    frontier_llm: LlmClient | None = None


def create_asr_engine(config: KotosubConfig) -> AsrEngine:
    """Instantiate the configured `AsrEngine` adapter from `KotosubConfig`."""
    if config.asr.backend == "faster-whisper":
        return WhisperAsrEngine(config.asr)
    return HttpAsrClient(config.asr)


def create_local_llm(config: KotosubConfig) -> OpenAiLlmClient:
    """Instantiate the configured local `OpenAiLlmClient` adapter."""
    return OpenAiLlmClient.from_local_config(config.llm.local)


def create_frontier_llm(config: KotosubConfig) -> OpenAiLlmClient | None:
    """Instantiate the optional frontier `OpenAiLlmClient` when permitted by policy."""
    if not config.effective_frontier_enabled():
        return None
    return OpenAiLlmClient.from_frontier_config(config.llm.frontier)


def stage_bundled_probe_wav(dest_dir: Path) -> Path:
    """Copy the bundled `probe_ja_2s.wav` audio clip into `dest_dir` and return its path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    probe_bytes = resources.files("kotosub.data").joinpath("probe_ja_2s.wav").read_bytes()
    out_path = dest_dir / "probe_ja_2s.wav"
    out_path.write_bytes(probe_bytes)
    return out_path


def select_primary_audio_stem(stems: dict[StemKind, Path]) -> Path:
    """Pick the preferred speech/vocal stem from a `Separator.separate` stem mapping."""
    for preferred in (StemKind.DIALOGUE, StemKind.VOCALS, StemKind.MIX):
        candidate = stems.get(preferred)
        if candidate is not None:
            return candidate
    if not stems:
        raise IngestError("Separator returned an empty stem mapping.")
    return next(iter(stems.values()))


class SmokeTestOutcome(FrozenModel):
    """Structured return value combining `SmokeTestReport` and emitted report paths."""

    report: SmokeTestReport
    json_report_path: str | None = None
    markdown_report_path: str | None = None


def _truncate_snippet(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) <= _SNIPPET_MAX_CHARS:
        return cleaned
    return cleaned[:_SNIPPET_MAX_CHARS] + "..."


def _probe_directory_writable(directory: Path, *, create_if_missing: bool) -> str | None:
    """Return an error message if `directory` is not writable, else `None`."""
    target_dir = directory
    if not target_dir.exists():
        if create_if_missing:
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                return f"Cannot create directory {target_dir}: {exc}"
        else:
            ancestor = target_dir
            while not ancestor.exists() and ancestor != ancestor.parent:
                ancestor = ancestor.parent
            if not ancestor.exists():
                return f"Parent directory for {target_dir} does not exist."
            target_dir = ancestor

    if not target_dir.is_dir():
        return f"Path exists and is not a directory: {target_dir}"

    probe_file = target_dir / f".kotosub_write_probe_{os.getpid()}_{time.time_ns()}.tmp"
    try:
        probe_file.write_text("ok", encoding="utf-8")
    except OSError as exc:
        return f"Directory is not writable ({target_dir}): {exc}"
    finally:
        with contextlib.suppress(OSError):
            probe_file.unlink(missing_ok=True)
    return None


def check_step1_env_and_paths(
    config: KotosubConfig,
    *,
    out_dir: Path,
) -> SmokeTestCheck:
    """Step 1: Validate config guardrails, directory write permissions, and free disk space."""
    start = time.perf_counter()
    issues: list[str] = []
    suggestions: list[str] = []
    error_code: str | None = None
    status = CheckStatus.PASS
    details: dict[str, str | int | float | bool] = {
        "out_dir": str(out_dir),
        "cache_dir": config.defaults.cache_dir,
        "nsfw": config.defaults.nsfw,
    }

    # 1. Output directory write permission
    out_err = _probe_directory_writable(out_dir, create_if_missing=True)
    if out_err is not None:
        status = CheckStatus.FAIL
        error_code = "ERR_OUT_DIR_NOT_WRITABLE"
        issues.append(out_err)
        suggestions.append(
            f"Choose a writable output directory via `-o <dir>` (current: {out_dir})."
        )

    # 2. Cache directory write permission (without leaving empty cache directories behind)
    cache_path = Path(config.defaults.cache_dir)
    if not cache_path.is_absolute():
        cache_path = Path.cwd() / cache_path
    cache_err = _probe_directory_writable(cache_path, create_if_missing=False)
    if cache_err is not None:
        status = CheckStatus.FAIL
        error_code = error_code or "ERR_CACHE_DIR_NOT_WRITABLE"
        issues.append(cache_err)
        suggestions.append(
            "Update `[defaults].cache_dir` to a writable path "
            f"(current: {config.defaults.cache_dir})."
        )

    # 3. Free disk space
    usage_target = out_dir if out_dir.exists() else Path.cwd()
    try:
        usage = shutil.disk_usage(usage_target)
        free_mb = round(usage.free / (1024 * 1024), 1)
        details["free_disk_mb"] = free_mb
        if usage.free < _MIN_DISK_FAIL_BYTES:
            status = CheckStatus.FAIL
            error_code = error_code or "ERR_LOW_DISK_SPACE"
            issues.append(f"Critically low disk space on {usage_target}: {free_mb} MB free.")
            suggestions.append("Free at least 500 MB of disk space before running kotosub.")
        elif usage.free < _MIN_DISK_WARN_BYTES:
            if status == CheckStatus.PASS:
                status = CheckStatus.WARN
            error_code = error_code or "WARN_LOW_DISK_SPACE"
            issues.append(f"Low disk space on {usage_target}: {free_mb} MB free (< 500 MB).")
            suggestions.append("Consider freeing additional disk space for audio/cache outputs.")
    except OSError as exc:
        if status == CheckStatus.PASS:
            status = CheckStatus.WARN
        error_code = error_code or "WARN_DISK_CHECK_FAILED"
        issues.append(f"Could not inspect free disk space: {exc}")

    # 4. Catalog model/mode guardrails
    quirks = check_config_quirks(config)
    details["quirk_count"] = len(quirks)
    if quirks:
        if status == CheckStatus.PASS:
            status = CheckStatus.WARN
        error_code = error_code or quirks[0].code
        for quirk in quirks:
            if not issues and quirk.code == error_code:
                issues.append(quirk.message)
            else:
                issues.append(f"[{quirk.code}] {quirk.message}")
            if quirk.suggestion not in suggestions:
                suggestions.append(quirk.suggestion)

    latency_ms = int((time.perf_counter() - start) * 1000)
    message = (
        "; ".join(issues)
        if issues
        else "Config valid, paths writable, disk space OK, and 0 catalog quirk warnings."
    )
    return SmokeTestCheck(
        id="env_and_paths",
        step=1,
        name="Env & Paths",
        status=status,
        latency_ms=latency_ms,
        message=message,
        error_code=error_code,
        suggested_fix=" ".join(suggestions) if suggestions else None,
        details=details,
    )


def check_step2_bindings(
    config: KotosubConfig,
    binding_paths: Sequence[Path | str],
) -> SmokeTestCheck:
    """Step 2: Merge bindings, validate schemas, check coverage, 1-kanji strict & zh script."""
    start = time.perf_counter()
    if not binding_paths:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return SmokeTestCheck(
            id="bindings",
            step=2,
            name="Bindings",
            status=CheckStatus.PASS,
            latency_ms=latency_ms,
            message="No binding files supplied.",
            details={"files": 0, "active_entries": 0, "warnings": 0},
        )

    try:
        merged = load_bindings(binding_paths)
    except BindingError as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return SmokeTestCheck(
            id="bindings",
            step=2,
            name="Bindings",
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=exc.message,
            error_code="ERR_BINDING_SCHEMA",
            raw_snippet=exc.message,
            suggested_fix=(
                "Fix the binding YAML/TOML schema or path error and verify with "
                "`kotosub check-bindings`."
            ),
            details={"files": len(binding_paths)},
        )

    diagnostics = diagnose_bindings(merged, target=config.defaults.target_lang)
    latency_ms = int((time.perf_counter() - start) * 1000)
    details: dict[str, str | int | float | bool] = {
        "files": len(merged.source_files),
        "active_entries": len(merged.entries),
        "disabled_entries": len(merged.disabled_canonicals),
        "warnings": len(diagnostics),
    }

    if not diagnostics:
        return SmokeTestCheck(
            id="bindings",
            step=2,
            name="Bindings",
            status=CheckStatus.PASS,
            latency_ms=latency_ms,
            message=(
                f"Merged {len(merged.entries)} active binding(s) from "
                f"{len(merged.source_files)} file(s) with 0 warnings."
            ),
            details=details,
        )

    has_error = any(d.severity == FlagSeverity.ERROR for d in diagnostics)
    status = CheckStatus.FAIL if has_error else CheckStatus.WARN
    messages = [f"[{d.code}] {d.message}" for d in diagnostics]
    suggestions: list[str] = []
    for diag in diagnostics:
        if diag.suggestion and diag.suggestion not in suggestions:
            suggestions.append(diag.suggestion)

    return SmokeTestCheck(
        id="bindings",
        step=2,
        name="Bindings",
        status=status,
        latency_ms=latency_ms,
        message=(
            f"Merged {len(merged.entries)} active binding(s) with {len(diagnostics)} "
            f"diagnostic(s): " + "; ".join(messages)
        ),
        error_code=diagnostics[0].code,
        suggested_fix=" ".join(suggestions) if suggestions else None,
        details=details,
    )


def _is_asr_json_path(path: Path) -> bool:
    return path.name.lower().endswith(".asr.json") or path.suffix.lower() == ".json"


def check_step3_media_and_ffmpeg(
    config: KotosubConfig,
    *,
    media_path: Path | None,
    mode: PreflightMode,
    work_dir: Path,
    skip_audio_stages: bool = False,
    runner: CommandRunner | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> tuple[SmokeTestCheck, Path | None, bool, str]:
    """Step 3: Probe FFmpeg/media geometry & 3s WAV slice, or validate subtitle/ASR bypass.

    Returns `(check, probe_wav_path, bypass_audio_stages, probe_source_label)`.
    """
    start = time.perf_counter()

    # Case 1: Retranslate bypass mode (no FFmpeg/separation/ASR needed)
    if skip_audio_stages:
        if media_path is not None and _is_asr_json_path(media_path):
            try:
                transcript = AsrCacheManager.load_file(media_path)
            except AsrError as exc:
                latency_ms = int((time.perf_counter() - start) * 1000)
                return (
                    SmokeTestCheck(
                        id="media_and_ffmpeg",
                        step=3,
                        name="Media & FFmpeg",
                        status=CheckStatus.FAIL,
                        latency_ms=latency_ms,
                        message=exc.message,
                        error_code="ERR_ASR_CACHE_INVALID",
                        raw_snippet=_truncate_snippet(exc.message),
                        suggested_fix=(
                            "Verify the `*.asr.json` path exists and was generated by kotosub."
                        ),
                        details={"path": str(media_path), "bypass_asr": True},
                    ),
                    None,
                    True,
                    "asr_cache",
                )
            latency_ms = int((time.perf_counter() - start) * 1000)
            return (
                SmokeTestCheck(
                    id="media_and_ffmpeg",
                    step=3,
                    name="Media & FFmpeg",
                    status=CheckStatus.PASS,
                    latency_ms=latency_ms,
                    message=(
                        f"Validated cached ASR transcript ({len(transcript.cues)} cue(s), "
                        f"model={transcript.asr_model})."
                    ),
                    details={
                        "path": str(media_path),
                        "cues": len(transcript.cues),
                        "asr_model": transcript.asr_model,
                        "bypass_asr": True,
                    },
                ),
                None,
                True,
                "asr_cache",
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.SKIP,
                latency_ms=latency_ms,
                message="Skipped: retranslate reuses cached ASR transcript.",
                details={"bypass_asr": True},
            ),
            None,
            True,
            "asr_cache",
        )

    # Case 2: Existing subtitle file input (.srt / .ass / .ssa) -> bypass FFmpeg/ASR
    if media_path is not None and is_subtitle_file(media_path):
        if not media_path.is_file():
            latency_ms = int((time.perf_counter() - start) * 1000)
            return (
                SmokeTestCheck(
                    id="media_and_ffmpeg",
                    step=3,
                    name="Media & FFmpeg",
                    status=CheckStatus.FAIL,
                    latency_ms=latency_ms,
                    message=f"Subtitle file not found: {media_path}",
                    error_code="ERR_MEDIA_NOT_FOUND",
                    suggested_fix="Check the subtitle file path and retry.",
                    details={"path": str(media_path), "bypass_asr": True},
                ),
                None,
                True,
                "subtitle",
            )
        try:
            cues = load_subtitles(media_path)
        except IngestError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return (
                SmokeTestCheck(
                    id="media_and_ffmpeg",
                    step=3,
                    name="Media & FFmpeg",
                    status=CheckStatus.FAIL,
                    latency_ms=latency_ms,
                    message=exc.message,
                    error_code="ERR_SUBTITLE_INVALID",
                    raw_snippet=_truncate_snippet(exc.message),
                    suggested_fix=(
                        "Fix malformed timestamps or UTF-8 encoding in the input subtitle file."
                    ),
                    details={"path": str(media_path), "bypass_asr": True},
                ),
                None,
                True,
                "subtitle",
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        if not cues:
            return (
                SmokeTestCheck(
                    id="media_and_ffmpeg",
                    step=3,
                    name="Media & FFmpeg",
                    status=CheckStatus.WARN,
                    latency_ms=latency_ms,
                    message=(
                        f"Validated subtitle input {media_path.name}, but it contains 0 cues."
                    ),
                    error_code="WARN_EMPTY_SUBTITLE",
                    suggested_fix="Verify the input subtitle file contains dialogue cues.",
                    details={"path": str(media_path), "cues": 0, "bypass_asr": True},
                ),
                None,
                True,
                "subtitle",
            )
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.PASS,
                latency_ms=latency_ms,
                message=(
                    f"Validated subtitle input ({len(cues)} cue(s)); "
                    "Stages 1-2 (FFmpeg/separation/ASR) bypassed."
                ),
                details={"path": str(media_path), "cues": len(cues), "bypass_asr": True},
            ),
            None,
            True,
            "subtitle",
        )

    # Case 3: Media file, directory, or standalone check (requires FFmpeg)
    ff_health = ffmpeg_health_check(
        config.ingest.ffmpeg_bin,
        which_fn=which_fn,
        runner=runner,
    )
    if not ff_health.ok:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=ff_health.message,
                error_code=ff_health.error_code or "ERR_FFMPEG_UNAVAILABLE",
                raw_snippet=_truncate_snippet(ff_health.message),
                suggested_fix=(
                    "Install FFmpeg (`ffmpeg` + `ffprobe`) on PATH or configure "
                    "`[ingest].ffmpeg_bin` in config.toml."
                ),
                details=dict(ff_health.details),
            ),
            None,
            False,
            "none",
        )

    # Standalone mode without media file -> use bundled probe_ja_2s.wav in `full` mode
    if media_path is None:
        details: dict[str, str | int | float | bool] = dict(ff_health.details)
        probe_wav: Path | None = None
        probe_source = "none"
        if mode == PreflightMode.FULL:
            try:
                probe_wav = stage_bundled_probe_wav(work_dir)
                probe_source = "probe_ja_2s.wav"
                details["probe_source"] = probe_source
                details["probe_bytes"] = probe_wav.stat().st_size
            except OSError as exc:
                latency_ms = int((time.perf_counter() - start) * 1000)
                return (
                    SmokeTestCheck(
                        id="media_and_ffmpeg",
                        step=3,
                        name="Media & FFmpeg",
                        status=CheckStatus.FAIL,
                        latency_ms=latency_ms,
                        message=f"Failed to stage bundled probe_ja_2s.wav: {exc}",
                        error_code="ERR_PROBE_AUDIO_MISSING",
                        suggested_fix="Reinstall kotosub package data (`probe_ja_2s.wav`).",
                        details=details,
                    ),
                    None,
                    False,
                    "none",
                )
        latency_ms = int((time.perf_counter() - start) * 1000)
        msg = (
            f"FFmpeg available ({ff_health.message}); "
            "staged bundled probe_ja_2s.wav for full probe."
            if probe_wav is not None
            else f"FFmpeg available ({ff_health.message})."
        )
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.PASS,
                latency_ms=latency_ms,
                message=msg,
                details=details,
            ),
            probe_wav,
            False,
            probe_source,
        )

    # Resolve target file (supporting directory inputs by probing the first discovered track)
    if not media_path.exists():
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=f"Input media path does not exist: {media_path}",
                error_code="ERR_MEDIA_NOT_FOUND",
                suggested_fix="Verify the input file or directory path and retry.",
                details={"path": str(media_path)},
            ),
            None,
            False,
            "none",
        )

    effective_media = media_path
    if media_path.is_dir():
        try:
            tracks = discover_tracks(media_path)
        except IngestError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return (
                SmokeTestCheck(
                    id="media_and_ffmpeg",
                    step=3,
                    name="Media & FFmpeg",
                    status=CheckStatus.FAIL,
                    latency_ms=latency_ms,
                    message=exc.message,
                    error_code="ERR_MEDIA_DISCOVERY",
                    raw_snippet=_truncate_snippet(exc.message),
                    suggested_fix="Ensure the directory contains supported audio/video files.",
                    details={"path": str(media_path)},
                ),
                None,
                False,
                "none",
            )
        effective_media = tracks[0]

    # Probe streams & geometry with ffprobe
    try:
        info = probe_media(
            effective_media,
            ffmpeg_bin=config.ingest.ffmpeg_bin,
            runner=runner,
        )
    except IngestError as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=exc.message,
                error_code="ERR_MEDIA_PROBE",
                raw_snippet=_truncate_snippet(exc.message),
                suggested_fix=(
                    "Verify the media file is readable and supported by ffprobe."
                ),
                details={"path": str(effective_media)},
            ),
            None,
            False,
            "none",
        )

    probe_details: dict[str, str | int | float | bool] = {
        "path": str(effective_media),
        "has_audio": info.has_audio,
        "has_video": info.has_video,
        "probe_clip_seconds": config.preflight.probe_clip_seconds,
    }
    if info.width is not None and info.height is not None:
        probe_details["width"] = info.width
        probe_details["height"] = info.height
    if info.duration_ms is not None:
        probe_details["duration_ms"] = info.duration_ms

    if not info.has_audio:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=f"Media file contains no audio stream: {effective_media}",
                error_code="ERR_NO_AUDIO_STREAM",
                suggested_fix=(
                    "Provide a media file containing an audio stream, or pass a `.srt`/`.ass` "
                    "subtitle file to bypass ASR."
                ),
                details=probe_details,
            ),
            None,
            False,
            "none",
        )

    # Decode short WAV probe slice via ffmpeg
    out_probe_wav = work_dir / "probe_slice.wav"
    try:
        extract_probe_slice(
            effective_media,
            out_probe_wav,
            duration_s=config.preflight.probe_clip_seconds,
            config=config,
            runner=runner,
        )
    except IngestError as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=exc.message,
                error_code="ERR_FFMPEG_DECODE",
                raw_snippet=_truncate_snippet(exc.message),
                suggested_fix="Check audio codec support in FFmpeg and verify the input file.",
                details=probe_details,
            ),
            None,
            False,
            "none",
        )

    if not out_probe_wav.is_file() or out_probe_wav.stat().st_size == 0:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="media_and_ffmpeg",
                step=3,
                name="Media & FFmpeg",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=(
                    f"FFmpeg probe decode produced no audio bytes for {effective_media}."
                ),
                error_code="ERR_FFMPEG_EMPTY_OUTPUT",
                suggested_fix="Verify the media audio stream is non-empty and decodable by FFmpeg.",
                details=probe_details,
            ),
            None,
            False,
            "none",
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    res_part = (
        f", video={info.width}x{info.height}"
        if info.width is not None and info.height is not None
        else ", audio-only"
    )
    return (
        SmokeTestCheck(
            id="media_and_ffmpeg",
            step=3,
            name="Media & FFmpeg",
            status=CheckStatus.PASS,
            latency_ms=latency_ms,
            message=(
                f"Probed {effective_media.name} (audio=OK{res_part}) and decoded "
                f"{config.preflight.probe_clip_seconds:g}s WAV probe."
            ),
            details=probe_details,
        ),
        out_probe_wav,
        False,
        effective_media.name,
    )


def check_step4_separator(
    config: KotosubConfig,
    *,
    mode: PreflightMode,
    probe_wav: Path | None,
    bypass_audio_stages: bool,
    work_dir: Path,
    separator: Separator | None = None,
    runner: CommandRunner | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> tuple[SmokeTestCheck, Path | None]:
    """Step 4: Verify separator availability (`fast`) or run 3s audio separation (`full`)."""
    start = time.perf_counter()

    if bypass_audio_stages:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="separator",
                step=4,
                name="Separator",
                status=CheckStatus.SKIP,
                latency_ms=latency_ms,
                message="Skipped: subtitle or cached ASR input bypasses audio separation.",
                details={"bypass_asr": True},
            ),
            None,
        )

    try:
        active_sep = (
            separator
            if separator is not None
            else create_separator(config, runner=runner, which_fn=which_fn)
        )
    except IngestError as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="separator",
                step=4,
                name="Separator",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=exc.message,
                error_code="ERR_SEPARATOR_CONFIG",
                raw_snippet=_truncate_snippet(exc.message),
                suggested_fix=(
                    "Configure `[ingest].separator_cmd` or switch to `--separator none`."
                ),
                details={"separator": config.ingest.separator.value},
            ),
            probe_wav,
        )

    health = active_sep.health_check()
    if not health.ok:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="separator",
                step=4,
                name="Separator",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=health.message,
                error_code=health.error_code or "ERR_SEPARATOR_UNAVAILABLE",
                raw_snippet=_truncate_snippet(health.message),
                suggested_fix=(
                    "Install `audio-separator` (`uv pip install 'kotosub[separator]'`) or "
                    "`demucs`, set `[ingest].separator_cmd`, or pass `--separator none`."
                ),
                details=dict(health.details),
            ),
            probe_wav,
        )

    if mode == PreflightMode.FAST:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="separator",
                step=4,
                name="Separator",
                status=CheckStatus.PASS,
                latency_ms=latency_ms,
                message=health.message,
                details={**health.details, "mode": mode.value},
            ),
            probe_wav,
        )

    # Full mode: run separator over the probe WAV
    if probe_wav is None:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="separator",
                step=4,
                name="Separator",
                status=CheckStatus.SKIP,
                latency_ms=latency_ms,
                message="Skipped full separation pass because Step 3 did not produce a probe WAV.",
                details={**health.details, "mode": mode.value},
            ),
            None,
        )

    sep_out_dir = work_dir / "separator_probe"
    try:
        stems = active_sep.separate(probe_wav, sep_out_dir)
        selected_stem = select_primary_audio_stem(stems)
    except IngestError as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="separator",
                step=4,
                name="Separator",
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=exc.message,
                error_code="ERR_SEPARATOR_FAILED",
                raw_snippet=_truncate_snippet(exc.message),
                suggested_fix=(
                    "Inspect separator logs/dependencies or run with `--separator none`."
                ),
                details={**health.details, "mode": mode.value},
            ),
            probe_wav,
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    stems_list = ",".join(sorted(k.value for k in stems))
    return (
        SmokeTestCheck(
            id="separator",
            step=4,
            name="Separator",
            status=CheckStatus.PASS,
            latency_ms=latency_ms,
            message=f"Separator `{active_sep.name}` processed probe clip (stems: {stems_list}).",
            details={**health.details, "mode": mode.value, "stems": stems_list},
        ),
        selected_stem,
    )


def check_step5_asr(
    config: KotosubConfig,
    *,
    mode: PreflightMode,
    probe_wav: Path | None,
    probe_source: str,
    bypass_audio_stages: bool,
    asr_engine: AsrEngine | None = None,
) -> SmokeTestCheck:
    """Step 5: Verify ASR endpoint/model health (`fast`) or run probe audio pass (`full`)."""
    start = time.perf_counter()

    if bypass_audio_stages:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return SmokeTestCheck(
            id="asr_engine",
            step=5,
            name="ASR Engine",
            status=CheckStatus.SKIP,
            latency_ms=latency_ms,
            message="Skipped: subtitle or cached ASR input bypasses ASR.",
            details={"bypass_asr": True},
        )

    active_asr = asr_engine if asr_engine is not None else create_asr_engine(config)
    health = active_asr.health_check()
    if not health.ok:
        latency_ms = int((time.perf_counter() - start) * 1000)
        if config.asr.backend == "faster-whisper":
            if health.error_code == "ERR_WHISPER_RUNTIME":
                fix = (
                    "On Windows, install the Microsoft Visual C++ Redistributable (x64) "
                    "(`winget install Microsoft.VCRedist.2015+.x64`) and retry."
                )
            else:
                fix = (
                    "Install optional whisper extras with `uv pip install 'kotosub[whisper]'`."
                )
        else:
            fix = (
                f"Start the ASR server at `{config.asr.endpoint}` or check `[asr].endpoint` "
                "and `[asr].api_key_env` in config.toml."
            )
        return SmokeTestCheck(
            id="asr_engine",
            step=5,
            name="ASR Engine",
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=health.message,
            error_code=health.error_code or "ERR_ASR_UNAVAILABLE",
            raw_snippet=_truncate_snippet(health.message),
            suggested_fix=fix,
            details={**health.details, "word_timestamps": config.asr.word_timestamps},
        )

    if mode == PreflightMode.FAST:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return SmokeTestCheck(
            id="asr_engine",
            step=5,
            name="ASR Engine",
            status=CheckStatus.PASS,
            latency_ms=latency_ms,
            message=health.message,
            details={
                **health.details,
                "mode": mode.value,
                "word_timestamps": config.asr.word_timestamps,
            },
        )

    # Full mode: transcribe the short probe WAV (either media slice or bundled probe_ja_2s.wav)
    if probe_wav is None:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return (
            SmokeTestCheck(
                id="asr_engine",
                step=5,
                name="ASR Engine",
                status=CheckStatus.SKIP,
                latency_ms=latency_ms,
                message="Skipped full ASR audio probe because Step 3 did not produce a probe WAV.",
                details={**health.details, "mode": mode.value},
            )
        )

    try:
        cues = active_asr.transcribe(
            probe_wav,
            language=config.asr.language,
            word_timestamps=config.asr.word_timestamps,
            vad_threshold=config.asr.vad_threshold,
        )
    except AsrError as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        if config.asr.backend == "faster-whisper":
            lower_err = exc.message.lower()
            if any(tok in lower_err for tok in ("cublas", "cudnn", "cuda")):
                transcribe_fix = (
                    "Install CUDA 12 / cuDNN 9 runtime libraries on PATH or run faster-whisper "
                    "on CPU (kotosub automatically falls back to CPU in device='auto' mode)."
                )
            else:
                transcribe_fix = (
                    "Verify the configured faster-whisper model and native runtime "
                    "(on Windows, install `Microsoft.VCRedist.2015+.x64` if `ctranslate2.dll` "
                    "failed)."
                )
        else:
            transcribe_fix = (
                "Verify the ASR server supports `/v1/audio/transcriptions` with `verbose_json` "
                "or verify the configured ASR model."
            )
        return SmokeTestCheck(
            id="asr_engine",
            step=5,
            name="ASR Engine",
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=exc.message,
            error_code="ERR_ASR_TRANSCRIBE",
            raw_snippet=_truncate_snippet(exc.message),
            suggested_fix=transcribe_fix,
            details={
                **health.details,
                "mode": mode.value,
                "probe_source": probe_source,
            },
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    has_word_ts = any(bool(cue.words) for cue in cues)
    details: dict[str, str | int | float | bool] = {
        **health.details,
        "mode": mode.value,
        "probe_source": probe_source,
        "probe_cues": len(cues),
        "has_word_timestamps": has_word_ts,
    }

    if config.asr.word_timestamps and cues and not has_word_ts:
        from kotosub.adapters.asr_whisper import is_distilled_no_timestamp_whisper

        if (
            config.asr.backend == "faster-whisper"
            and is_distilled_no_timestamp_whisper(config.asr.model)
        ):
            no_word_ts_fix = (
                f"Model `{config.asr.model}` is a distilled Whisper build using Silero VAD "
                "utterance timing (word-level alignment is unsupported); set "
                "`[asr].word_timestamps = false` to silence this warning, or use "
                "`large-v3-turbo` when word-level timestamps are needed."
            )
        else:
            no_word_ts_fix = (
                "Enable word-level timestamps on the ASR backend for best Stage 2.5 SOV "
                "resegmentation, or set `[asr].word_timestamps = false`."
            )
        return SmokeTestCheck(
            id="asr_engine",
            step=5,
            name="ASR Engine",
            status=CheckStatus.WARN,
            latency_ms=latency_ms,
            message=(
                f"ASR transcribed probe clip ({probe_source}, {len(cues)} cue(s)), "
                "but returned no word-level timestamps."
            ),
            error_code="WARN_ASR_NO_WORD_TIMESTAMPS",
            suggested_fix=no_word_ts_fix,
            details=details,
        )

    return SmokeTestCheck(
        id="asr_engine",
        step=5,
        name="ASR Engine",
        status=CheckStatus.PASS,
        latency_ms=latency_ms,
        message=(
            f"ASR transcribed probe clip ({probe_source}, {len(cues)} cue(s), "
            f"word_timestamps={'yes' if has_word_ts else 'n/a'})."
        ),
        details=details,
    )


def _classify_llm_error_code(message: str) -> str:
    lower = message.lower()
    if "api key environment variable" in lower:
        return "ERR_LLM_AUTH_MISSING"
    if "authentication failed" in lower or "http 401" in lower or "http 403" in lower:
        return "ERR_LLM_AUTH_FAILED"
    if "timed out" in lower:
        return "ERR_LLM_TIMEOUT"
    if "failed to reach" in lower or "could not connect" in lower:
        return "ERR_LLM_UNREACHABLE"
    return "ERR_LLM_COMPLETION_FAILED"


def _run_llm_roundtrip_check(
    *,
    check_id: str,
    check_name: str,
    client: LlmClient,
    llm_cfg: LocalLlmConfig | FrontierLlmConfig,
    config: KotosubConfig,
    section_label: str,
) -> SmokeTestCheck:
    start = time.perf_counter()
    target = config.defaults.target_lang

    health = client.health_check()
    if not health.ok:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return SmokeTestCheck(
            id=check_id,
            step=6,
            name=check_name,
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=health.message,
            error_code=health.error_code or "ERR_LLM_UNREACHABLE",
            raw_snippet=_truncate_snippet(health.message),
            suggested_fix=(
                f"Start or verify the OpenAI-compatible server at `{llm_cfg.base_url}` "
                f"and check `[{section_label}]` credentials/model in config.toml."
            ),
            details={
                **health.details,
                "model": client.model_name,
                "target": target.value,
            },
        )

    include_refusal_probe = config.defaults.nsfw and config.nsfw.preflight_refusal_probe
    probe_cues: tuple[Cue, ...] = (
        (*SYNTHETIC_PROBE_CUES, SYNTHETIC_NSFW_PROBE_CUE)
        if include_refusal_probe
        else SYNTHETIC_PROBE_CUES
    )

    messages = build_translation_messages(
        probe_cues,
        target=target,
        verify_config=config.verify,
        bindings=SYNTHETIC_PROBE_BINDINGS,
        nsfw=config.defaults.nsfw,
    )

    try:
        response = client.complete(
            messages,
            temperature=llm_cfg.temperature,
            json_mode=True,
            extra_body=llm_cfg.extra_body or None,
        )
    except LlmError as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return SmokeTestCheck(
            id=check_id,
            step=6,
            name=check_name,
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=exc.message,
            error_code=_classify_llm_error_code(exc.message),
            raw_snippet=_truncate_snippet(exc.message),
            suggested_fix=(
                f"Verify `POST {llm_cfg.base_url.rstrip('/')}/chat/completions` is working "
                f"for model `{client.model_name}`."
            ),
            details={
                "model": client.model_name,
                "target": target.value,
                "refusal_probe": include_refusal_probe,
            },
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    parsed = extract_translation_json(response.content)
    base_details: dict[str, str | int | float | bool] = {
        "model": response.model,
        "target": target.value,
        "response_latency_ms": response.latency_ms,
        "refusal_probe": include_refusal_probe,
    }
    refusal_fix_hint = (
        "Switch to an uncensored local model (run `kotosub models --domain nsfw`)."
        if config.defaults.nsfw
        else "Switch to a non-refusing translation model (see `kotosub models`)."
    )
    check_refusals = config.verify.detect_llm_refusal or config.defaults.nsfw

    # 1. Detect thinking/reasoning tag leakage (raw content or inside any cue text)
    if parsed.has_thinking_tags or any(
        detect_thinking_tags(item.text) for item in parsed.items
    ):
        return SmokeTestCheck(
            id=check_id,
            step=6,
            name=check_name,
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message="LLM response leaked thinking/reasoning tags (e.g. `<think>` or `<thought>`).",
            error_code="ERR_LLM_THINK_LEAK",
            raw_snippet=_truncate_snippet(response.content),
            suggested_fix=(
                f"Disable thinking mode under `[{section_label}.extra_body]` "
                "(e.g., `chat_template_kwargs = { enable_thinking = false }`)."
            ),
            details={**base_details, "has_thinking_tags": True},
        )

    # 2. Detect plain-text refusal or invalid {id, text} JSON payload
    if parsed.parse_error is not None:
        if check_refusals:
            raw_refusal_rule = detect_llm_refusal(response.content)
            if raw_refusal_rule is not None:
                return SmokeTestCheck(
                    id=check_id,
                    step=6,
                    name=check_name,
                    status=CheckStatus.FAIL,
                    latency_ms=latency_ms,
                    message=(
                        "LLM returned plain-text refusal boilerplate during synthetic probe "
                        f"(pattern={raw_refusal_rule})."
                    ),
                    error_code="ERR_LLM_REFUSAL",
                    raw_snippet=_truncate_snippet(response.content),
                    suggested_fix=refusal_fix_hint,
                    details={**base_details, "refusal_rule": raw_refusal_rule},
                )
        return SmokeTestCheck(
            id=check_id,
            step=6,
            name=check_name,
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=f"LLM returned invalid {{id, text}} JSON: {parsed.parse_error}",
            error_code="ERR_LLM_INVALID_JSON",
            raw_snippet=_truncate_snippet(response.content),
            suggested_fix=(
                "Ensure the server supports JSON mode (`response_format`) and use a model "
                "that reliably emits `{\"translations\": [{\"id\": <int>, \"text\": \"...\"}]}`."
            ),
            details=base_details,
        )

    # 3. Detect refusal boilerplate inside any translated cue (checked before ID mismatch)
    if check_refusals:
        for item in parsed.items:
            refusal_rule = detect_llm_refusal(item.text)
            if refusal_rule is not None:
                return SmokeTestCheck(
                    id=check_id,
                    step=6,
                    name=check_name,
                    status=CheckStatus.FAIL,
                    latency_ms=latency_ms,
                    message=(
                        f"LLM returned refusal boilerplate on cue {item.id} "
                        f"(pattern={refusal_rule})."
                    ),
                    error_code="ERR_LLM_REFUSAL",
                    raw_snippet=_truncate_snippet(response.content),
                    suggested_fix=refusal_fix_hint,
                    details={**base_details, "refusal_rule": refusal_rule},
                )

    # 4. Verify strict 1:1 cue ID alignment ([1, 2] or [1, 2, 3] with NSFW refusal probe)
    expected_ids = [cue.cue_id for cue in probe_cues]
    returned_ids = [item.id for item in parsed.items]
    if parsed.duplicate_ids or returned_ids != expected_ids:
        return SmokeTestCheck(
            id=check_id,
            step=6,
            name=check_name,
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=(
                f"LLM cue ID alignment mismatch: expected {expected_ids}, got {returned_ids}."
            ),
            error_code="ERR_LLM_ID_MISMATCH",
            raw_snippet=_truncate_snippet(response.content),
            suggested_fix=(
                "Use an instruction-tuned translation model that preserves 1:1 cue IDs in order."
            ),
            details=base_details,
        )

    # 5. Reject blank translations
    if any(not item.text.strip() for item in parsed.items):
        return SmokeTestCheck(
            id=check_id,
            step=6,
            name=check_name,
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message="LLM returned an empty translated cue in the synthetic probe.",
            error_code="ERR_LLM_EMPTY_TRANSLATION",
            raw_snippet=_truncate_snippet(response.content),
            suggested_fix="Check model prompt template and sampling parameters.",
            details=base_details,
        )

    # 6. Detect wrong Chinese script variant (zh-Hans vs zh-Hant / zh-HK)
    if is_chinese(target) and config.verify.check_zh_script_purity:
        bad_chars: list[str] = []
        for item in parsed.items:
            for ch in find_script_violations(item.text, target):
                if ch not in bad_chars:
                    bad_chars.append(ch)
        if bad_chars:
            joined_bad = "".join(sorted(bad_chars))
            return SmokeTestCheck(
                id=check_id,
                step=6,
                name=check_name,
                status=CheckStatus.FAIL,
                latency_ms=latency_ms,
                message=(
                    f"LLM emitted wrong Chinese script character(s) {joined_bad!r} "
                    f"for target `{target.value}`."
                ),
                error_code="ERR_LLM_ZH_SCRIPT_PURITY",
                raw_snippet=_truncate_snippet(response.content),
                suggested_fix=(
                    f"Choose a model that respects `{target.value}` script conventions "
                    "(see `kotosub models --target "
                    f"{target.value}`)."
                ),
                details={**base_details, "wrong_script_chars": joined_bad},
            )

    # 7. Verify strict compliance with the 1 synthetic binding on cue 1
    cue1_text = parsed.items[0].text
    binding_flags = check_cue_bindings(
        SYNTHETIC_PROBE_CUES[0].source_text,
        cue1_text,
        SYNTHETIC_PROBE_BINDINGS,
        target,
        cue_id=1,
        enforce_strict_only=True,
    )
    if binding_flags:
        expected_term = SYNTHETIC_PROBE_BINDINGS.entries[0].resolve_target(target) or ""
        return SmokeTestCheck(
            id=check_id,
            step=6,
            name=check_name,
            status=CheckStatus.FAIL,
            latency_ms=latency_ms,
            message=(
                f"LLM ignored strict synthetic binding `タクシー` -> {expected_term!r} "
                f"in cue 1 ({cue1_text!r})."
            ),
            error_code="ERR_LLM_BINDING_IGNORED",
            raw_snippet=_truncate_snippet(response.content),
            suggested_fix=(
                "Use an instruction-following model that honors terminology bindings "
                "(e.g., Qwen3-8B/14B or Gemma-4-26B-A4B)."
            ),
            details={**base_details, "expected_binding": expected_term},
        )

    probe_desc = (
        "3-cue + 1-binding (+ NSFW refusal probe)"
        if include_refusal_probe
        else "2-cue + 1-binding"
    )
    return SmokeTestCheck(
        id=check_id,
        step=6,
        name=check_name,
        status=CheckStatus.PASS,
        latency_ms=latency_ms,
        message=(
            f"{probe_desc} synthetic round-trip passed "
            f"(model={response.model}, target={target.value})."
        ),
        details=base_details,
    )


def check_step6_llm_roundtrip(
    config: KotosubConfig,
    *,
    local_llm: LlmClient | None = None,
    frontier_llm: LlmClient | None = None,
) -> tuple[SmokeTestCheck, ...]:
    """Step 6: Run 2-cue + 1-binding synthetic LLM round-trip(s); skipped when `-t ja`."""
    if config.defaults.target_lang == TargetLang.JA:
        return (
            SmokeTestCheck(
                id="llm_local_roundtrip",
                step=6,
                name="LLM Round-Trip",
                status=CheckStatus.SKIP,
                latency_ms=0,
                message="Skipped: target language is 'ja' (translation stage disabled).",
                details={"target": TargetLang.JA.value},
            ),
        )

    results: list[SmokeTestCheck] = []
    with contextlib.ExitStack() as stack:
        active_local: LlmClient
        if local_llm is not None:
            active_local = local_llm
        else:
            owned_local = create_local_llm(config)
            local_close = getattr(owned_local, "close", None)
            if callable(local_close):
                stack.callback(local_close)
            active_local = owned_local

        results.append(
            _run_llm_roundtrip_check(
                check_id="llm_local_roundtrip",
                check_name="LLM Round-Trip",
                client=active_local,
                llm_cfg=config.llm.local,
                config=config,
                section_label="llm.local",
            )
        )

        if config.effective_frontier_enabled():
            active_frontier: LlmClient
            if frontier_llm is not None:
                active_frontier = frontier_llm
            else:
                owned_frontier = create_frontier_llm(config)
                assert owned_frontier is not None
                frontier_close = getattr(owned_frontier, "close", None)
                if callable(frontier_close):
                    stack.callback(frontier_close)
                active_frontier = owned_frontier

            results.append(
                _run_llm_roundtrip_check(
                    check_id="llm_frontier_roundtrip",
                    check_name="Frontier LLM Round-Trip",
                    client=active_frontier,
                    llm_cfg=config.llm.frontier,
                    config=config,
                    section_label="llm.frontier",
                )
            )

    return tuple(results)


def run_smoketest(
    config: KotosubConfig,
    *,
    binding_paths: Sequence[Path | str] = (),
    media_path: Path | None = None,
    out_dir: Path | None = None,
    mode: PreflightMode | None = None,
    emitter: EventEmitter | None = None,
    write_reports: bool = True,
    report_stem: str | None = None,
    skip_audio_stages: bool = False,
    adapters: PipelineAdapters | None = None,
) -> SmokeTestOutcome:
    """Execute all 6 smoke test steps (`fast` or `full`) and write synchronized JSON + MD."""
    effective_mode = mode if mode is not None else config.preflight.mode
    if effective_mode == PreflightMode.OFF:
        effective_mode = PreflightMode.FAST

    effective_out_dir = out_dir if out_dir is not None else Path.cwd()
    active_emitter = emitter if emitter is not None else EventEmitter(enabled=False)
    active_adapters = adapters if adapters is not None else PipelineAdapters()

    started_at = datetime.now(UTC)
    wall_start = time.perf_counter()

    include_frontier = (
        config.effective_frontier_enabled() and config.defaults.target_lang != TargetLang.JA
    )
    planned_checks = 7 if include_frontier else 6
    active_emitter.preflight_start(mode=effective_mode.value, checks=planned_checks)

    checks: list[SmokeTestCheck] = []

    def _record(check: SmokeTestCheck) -> None:
        checks.append(check)
        active_emitter.preflight_check(
            check_id=check.id,
            status=check.status,
            latency_ms=check.latency_ms,
            error_code=check.error_code,
            message=check.message if check.status != CheckStatus.PASS else None,
        )

    # Step 1: Env & Paths
    _record(check_step1_env_and_paths(config, out_dir=effective_out_dir))

    # Step 2: Bindings
    _record(check_step2_bindings(config, binding_paths))

    with tempfile.TemporaryDirectory(prefix="kotosub_smoketest_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)

        # Step 3: Media & FFmpeg (or subtitle/ASR cache validation)
        step3, probe_wav, bypass_audio, probe_source = check_step3_media_and_ffmpeg(
            config,
            media_path=media_path,
            mode=effective_mode,
            work_dir=work_dir,
            skip_audio_stages=skip_audio_stages,
            runner=active_adapters.runner,
            which_fn=active_adapters.which_fn,
        )
        _record(step3)

        # Step 4: Separator
        step4, sep_audio = check_step4_separator(
            config,
            mode=effective_mode,
            probe_wav=probe_wav,
            bypass_audio_stages=bypass_audio,
            work_dir=work_dir,
            separator=active_adapters.separator,
            runner=active_adapters.runner,
            which_fn=active_adapters.which_fn,
        )
        _record(step4)

        # Step 5: ASR Engine
        step5 = check_step5_asr(
            config,
            mode=effective_mode,
            probe_wav=sep_audio,
            probe_source=probe_source,
            bypass_audio_stages=bypass_audio,
            asr_engine=active_adapters.asr_engine,
        )
        _record(step5)

    # Step 6: Synthetic LLM Round-Trip (local + optional frontier)
    for llm_check in check_step6_llm_roundtrip(
        config,
        local_llm=active_adapters.local_llm,
        frontier_llm=active_adapters.frontier_llm,
    ):
        _record(llm_check)

    total_latency_ms = int((time.perf_counter() - wall_start) * 1000)
    finished_at = datetime.now(UTC)

    has_fail = any(c.status == CheckStatus.FAIL for c in checks)
    has_warn = any(c.status == CheckStatus.WARN for c in checks)

    if has_fail or (has_warn and config.preflight.fail_on_warn):
        overall_status = CheckStatus.FAIL
        passed = False
    elif has_warn:
        overall_status = CheckStatus.WARN
        passed = True
    else:
        overall_status = CheckStatus.PASS
        passed = True

    report = SmokeTestReport(
        mode=effective_mode,
        passed=passed,
        status=overall_status,
        fail_on_warn=config.preflight.fail_on_warn,
        target_lang=config.defaults.target_lang,
        operating_mode=config.defaults.mode,
        nsfw=config.defaults.nsfw,
        media_path=str(media_path) if media_path is not None else None,
        config_digest=config.config_digest(),
        started_at=started_at,
        finished_at=finished_at,
        total_latency_ms=total_latency_ms,
        checks=tuple(checks),
    )

    json_path_str: str | None = None
    md_path_str: str | None = None
    if write_reports:
        stem = (
            report_stem
            if report_stem is not None
            else (media_path.stem if media_path is not None else "kotosub")
        )
        write_md = config.preflight.write_markdown_report or not report.passed
        json_path, md_path = write_smoketest_reports(
            report,
            effective_out_dir,
            stem=stem,
            write_markdown=write_md,
        )
        json_path_str = str(json_path)
        md_path_str = str(md_path) if md_path is not None else None

    active_emitter.preflight_complete(
        passed=report.passed,
        status=report.status,
        total_latency_ms=report.total_latency_ms,
        report_json=json_path_str,
        report_md=md_path_str,
    )

    return SmokeTestOutcome(
        report=report,
        json_report_path=json_path_str,
        markdown_report_path=md_path_str,
    )
