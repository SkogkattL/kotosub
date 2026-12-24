"""Full deterministic pipeline orchestrator: Pre-Flight Gate -> Stages 1-7 & batch runs."""

from __future__ import annotations

import contextlib
import re
import shutil
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from kotosub.adapters.asr_cache import (
    AsrCacheManager,
    compute_asr_cache_key,
    compute_media_hash,
)
from kotosub.adapters.base import AsrEngine, LlmClient
from kotosub.adapters.ffmpeg import (
    discover_tracks,
    extract_binaural_wavs,
    merge_dual_channel_cues,
    probe_media,
)
from kotosub.adapters.separator import create_separator
from kotosub.adapters.subtitle_io import (
    is_subtitle_file,
    load_subtitles,
    parse_lyrics_range,
    tag_lyrics_cues,
)
from kotosub.bindings.loader import load_bindings
from kotosub.bindings.matcher import normalize_cues
from kotosub.config import KotosubConfig
from kotosub.events import EventEmitter
from kotosub.languages import TargetLang
from kotosub.models import (
    AsrError,
    BatchRunReport,
    BinauralMode,
    Cue,
    ExitCode,
    FrozenModel,
    IngestError,
    KotosubError,
    MediaInfo,
    MergedBindings,
    OperatingMode,
    PreflightMode,
    RunReport,
    RunStatus,
    SmokeTestReport,
    SubtitleFormat,
    TranscriptCache,
)
from kotosub.output.ass import write_ass_outputs
from kotosub.output.lrc import write_lrc_outputs
from kotosub.output.report import (
    aggregate_batch_report,
    build_run_report,
    write_batch_report,
    write_run_report,
)
from kotosub.output.srt import write_srt_outputs
from kotosub.output.vtt import write_vtt_outputs
from kotosub.smoketest import (
    PipelineAdapters,
    create_asr_engine,
    create_frontier_llm,
    create_local_llm,
    run_smoketest,
    select_primary_audio_stem,
)
from kotosub.translate.batcher import translate_cues
from kotosub.translate.checkpoint import CheckpointStore
from kotosub.translate.segmenter import process_stage2_5

_ASR_JSON_STEM_HASH_RE: Final[re.Pattern[str]] = re.compile(r"\.[0-9a-f]{16}$", re.IGNORECASE)
_UNSAFE_WORK_STEM_RE: Final[re.Pattern[str]] = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _cleanup_temp_wav_dir(work_dir: Path, temp_wavs_root: Path) -> None:
    """Delete extracted temporary WAV files without touching `*.asr.json` or checkpoints."""
    for wav_file in work_dir.rglob("*.wav"):
        with contextlib.suppress(OSError):
            wav_file.unlink(missing_ok=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    with contextlib.suppress(OSError):
        if temp_wavs_root.is_dir() and not any(temp_wavs_root.iterdir()):
            temp_wavs_root.rmdir()


class SingleRunOutcome(FrozenModel):
    """Immutable result for a single-file `run` or `retranslate` execution."""

    report: RunReport
    report_path: str
    output_paths: tuple[str, ...] = ()
    smoketest_json_path: str | None = None
    smoketest_md_path: str | None = None
    exit_code: ExitCode


class BatchRunOutcome(FrozenModel):
    """Immutable result for a multi-track folder batch `run` execution."""

    batch_report: BatchRunReport
    batch_report_path: str
    track_outcomes: tuple[SingleRunOutcome, ...] = ()
    smoketest_json_path: str | None = None
    smoketest_md_path: str | None = None
    exit_code: ExitCode


PipelineOutcome = SingleRunOutcome | BatchRunOutcome


def _resolve_cache_dir(config: KotosubConfig) -> Path:
    cache_path = Path(config.defaults.cache_dir)
    if not cache_path.is_absolute():
        cache_path = Path.cwd() / cache_path
    return cache_path


def _effective_binaural_mode(config: KotosubConfig) -> BinauralMode:
    if config.defaults.mode == OperatingMode.ASMR:
        return config.asmr.binaural_mode
    return BinauralMode.MONO_MIX


def _is_asr_json_file(path: Path) -> bool:
    return path.name.lower().endswith(".asr.json") or path.suffix.lower() == ".json"


def _derive_retranslate_stem(input_path: Path, transcript: TranscriptCache) -> str:
    if _is_asr_json_file(input_path):
        if transcript.source_path.strip():
            source_stem = Path(transcript.source_path).stem
            if source_stem:
                return source_stem
        name = input_path.name
        base = name[: -len(".asr.json")] if name.lower().endswith(".asr.json") else input_path.stem
        cleaned = _ASR_JSON_STEM_HASH_RE.sub("", base).strip()
        return cleaned or "track"
    return input_path.stem


def _validate_lyrics_ranges(
    lyrics_ranges: Sequence[str | tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    parsed: list[tuple[int, int]] = []
    for item in lyrics_ranges:
        if isinstance(item, str):
            parsed.append(parse_lyrics_range(item))
        else:
            parsed.append(item)
    return tuple(parsed)


def _preflight_failure_summary(report: SmokeTestReport) -> str:
    failed = [
        f"Step {c.step} ({c.id}): {c.error_code or c.status.value} - {c.message}"
        for c in report.checks
        if c.status.value in ("fail", "warn")
    ]
    if failed:
        return "Pre-flight smoke test failed: " + "; ".join(failed)
    return f"Pre-flight smoke test failed (status={report.status.value})."


def _emit_subtitle_formats(
    cues: Sequence[Cue],
    out_dir: Path,
    *,
    stem: str,
    config: KotosubConfig,
    media_info: MediaInfo | None,
) -> tuple[Path, ...]:
    written: list[Path] = []
    for fmt in config.defaults.formats:
        if fmt == SubtitleFormat.SRT:
            written.extend(write_srt_outputs(cues, out_dir, stem=stem, config=config))
        elif fmt == SubtitleFormat.ASS:
            written.extend(
                write_ass_outputs(
                    cues,
                    out_dir,
                    stem=stem,
                    config=config,
                    media_info=media_info,
                )
            )
        elif fmt == SubtitleFormat.LRC:
            written.extend(write_lrc_outputs(cues, out_dir, stem=stem, config=config))
        elif fmt == SubtitleFormat.VTT:
            written.extend(write_vtt_outputs(cues, out_dir, stem=stem, config=config))
    return tuple(written)


def _lookup_retranslate_transcript(
    input_path: Path,
    *,
    config: KotosubConfig,
    cache_manager: AsrCacheManager,
) -> TranscriptCache:
    if _is_asr_json_file(input_path):
        return AsrCacheManager.load_file(input_path)

    if not input_path.is_file():
        raise AsrError(
            f"Input file not found for retranslate: {input_path}. "
            "Pass an existing media file with cached ASR or a `*.asr.json` path."
        )

    try:
        media_hash = compute_media_hash(input_path)
    except IngestError as exc:
        raise AsrError(exc.message) from exc

    cache_key = compute_asr_cache_key(
        media_hash=media_hash,
        separator_mode=config.ingest.separator.value,
        asr_config=config.asr,
        operating_mode=config.defaults.mode,
        binaural_mode=_effective_binaural_mode(config),
        sample_rate=config.ingest.sample_rate,
        separator_cmd=config.ingest.separator_cmd,
        whisper_audio_filter=config.asmr.whisper_audio_filter,
    )
    cached = cache_manager.load(cache_key)
    if cached is not None:
        return cached

    # Fallback: locate the most recent cached transcript for the exact same media_hash
    # inside cache_dir (e.g., if separator/mode flags were omitted on `retranslate`).
    if cache_manager.cache_dir.is_dir():
        matches: list[TranscriptCache] = []
        for candidate in sorted(cache_manager.cache_dir.glob("*.asr.json")):
            try:
                loaded = AsrCacheManager.load_file(candidate)
            except AsrError:
                continue
            if loaded.media_hash == media_hash:
                matches.append(loaded)
        if matches:
            matches.sort(key=lambda t: t.created_at, reverse=True)
            return matches[0]

    raise AsrError(
        f"Missing cached ASR transcript for {input_path} in {cache_manager.cache_dir}. "
        "Run `kotosub run` first or pass a direct `*.asr.json` file."
    )


def _run_stages_1_and_2_media(
    media_path: Path,
    *,
    config: KotosubConfig,
    cache_manager: AsrCacheManager,
    force_asr: bool,
    adapters: PipelineAdapters,
    emitter: EventEmitter,
    shared_asr_slot: list[AsrEngine] | None = None,
) -> tuple[tuple[Cue, ...], MediaInfo | None, bool]:
    """Execute Stage 1 (ingest/separation) + Stage 2 (ASR & immutable disk cache)."""
    media_hash = compute_media_hash(media_path)
    binaural = _effective_binaural_mode(config)
    cache_key = compute_asr_cache_key(
        media_hash=media_hash,
        separator_mode=config.ingest.separator.value,
        asr_config=config.asr,
        operating_mode=config.defaults.mode,
        binaural_mode=binaural,
        sample_rate=config.ingest.sample_rate,
        separator_cmd=config.ingest.separator_cmd,
        whisper_audio_filter=config.asmr.whisper_audio_filter,
    )

    if not force_asr:
        asr_check_start = time.perf_counter()
        cached = cache_manager.load(cache_key)
        if cached is not None:
            emitter.stage_start(stage="asr")
            latency_ms = int((time.perf_counter() - asr_check_start) * 1000)
            emitter.stage_complete(stage="asr", latency_ms=latency_ms, cached=True)
            return cached.cues, cached.media_info, True

    # Stage 1: Media probing, WAV extraction, and vocal separation
    emitter.stage_start(stage="ingest")
    stage1_start = time.perf_counter()

    media_info = probe_media(
        media_path,
        ffmpeg_bin=config.ingest.ffmpeg_bin,
        runner=adapters.runner,
    )
    if not media_info.has_audio:
        raise IngestError(f"Media file contains no audio stream: {media_path}")

    separator = (
        adapters.separator
        if adapters.separator is not None
        else create_separator(
            config,
            runner=adapters.runner,
            which_fn=adapters.which_fn,
        )
    )

    use_cache_wav_dir = config.defaults.nsfw
    temp_wavs_root = cache_manager.cache_dir / "temp_wavs"
    safe_work_stem = (
        _UNSAFE_WORK_STEM_RE.sub("_", media_path.stem.strip())[:32].strip(". ") or "track"
    )

    with contextlib.ExitStack() as work_stack:
        if use_cache_wav_dir:
            work_dir = temp_wavs_root / f"{safe_work_stem}.{cache_key[:16]}"
            work_dir.mkdir(parents=True, exist_ok=True)
            if config.nsfw.clean_temp_wavs:
                work_stack.callback(_cleanup_temp_wav_dir, work_dir, temp_wavs_root)
        else:
            tmp_dir_str = work_stack.enter_context(
                tempfile.TemporaryDirectory(prefix="kotosub_stage1_")
            )
            work_dir = Path(tmp_dir_str)

        wav_dir = work_dir / "wav"
        sep_root = work_dir / "stems"

        channel_wavs = extract_binaural_wavs(
            media_path,
            wav_dir,
            config=config,
            stem="audio",
            media_info=media_info,
            runner=adapters.runner,
        )

        separated_channels: dict[str, Path] = {}
        for channel_key, wav_path in channel_wavs.items():
            stems = separator.separate(wav_path, sep_root / channel_key)
            separated_channels[channel_key] = select_primary_audio_stem(stems)

        stage1_ms = int((time.perf_counter() - stage1_start) * 1000)
        emitter.stage_complete(stage="ingest", latency_ms=stage1_ms, cached=False)

        # Stage 2: Timestamped ASR & immutable cache persistence
        emitter.stage_start(stage="asr")
        stage2_start = time.perf_counter()

        asr_engine: AsrEngine
        if adapters.asr_engine is not None:
            asr_engine = adapters.asr_engine
        elif shared_asr_slot is not None and shared_asr_slot:
            asr_engine = shared_asr_slot[0]
        else:
            asr_engine = create_asr_engine(config)
            if shared_asr_slot is not None:
                shared_asr_slot.append(asr_engine)

        if "left" in separated_channels and "right" in separated_channels:
            left_cues = asr_engine.transcribe(
                separated_channels["left"],
                language=config.asr.language,
                word_timestamps=config.asr.word_timestamps,
                vad_threshold=config.asr.vad_threshold,
            )
            right_cues = asr_engine.transcribe(
                separated_channels["right"],
                language=config.asr.language,
                word_timestamps=config.asr.word_timestamps,
                vad_threshold=config.asr.vad_threshold,
            )
            raw_cues = merge_dual_channel_cues(left_cues, right_cues)
        else:
            single_audio = next(iter(separated_channels.values()))
            raw_cues = asr_engine.transcribe(
                single_audio,
                language=config.asr.language,
                word_timestamps=config.asr.word_timestamps,
                vad_threshold=config.asr.vad_threshold,
            )

        transcript = TranscriptCache(
            cache_key=cache_key,
            media_hash=media_hash,
            source_path=str(media_path),
            separator_mode=config.ingest.separator.value,
            asr_backend=asr_engine.name,
            asr_model=asr_engine.model_name,
            language=config.asr.language,
            media_info=media_info,
            cues=tuple(raw_cues),
        )
        saved_asr_path = cache_manager.save(transcript, stem=media_path.stem)

        # Immediately purge extracted temp WAVs once immutable *.asr.json is durably persisted
        if use_cache_wav_dir and config.nsfw.clean_temp_wavs and saved_asr_path.is_file():
            _cleanup_temp_wav_dir(work_dir, temp_wavs_root)

        stage2_ms = int((time.perf_counter() - stage2_start) * 1000)
        emitter.stage_complete(stage="asr", latency_ms=stage2_ms, cached=False)

    return transcript.cues, media_info, False


def _execute_single_track(
    input_path: Path,
    *,
    config: KotosubConfig,
    bindings: MergedBindings,
    out_dir: Path,
    cache_manager: AsrCacheManager,
    checkpoint_store: CheckpointStore,
    lyrics_ranges: tuple[tuple[int, int], ...],
    force_asr: bool,
    retranslate: bool,
    preloaded_transcript: TranscriptCache | None = None,
    preflight_report: SmokeTestReport | None,
    smoketest_json_path: str | None,
    smoketest_md_path: str | None,
    adapters: PipelineAdapters,
    local_llm: LlmClient | None,
    frontier_llm: LlmClient | None,
    emitter: EventEmitter,
    shared_asr_slot: list[AsrEngine] | None = None,
) -> SingleRunOutcome:
    """Run Stages 1-7 for one track and always write `<stem>.report.json`."""
    track_started_at = datetime.now(UTC)
    track_wall_start = time.perf_counter()

    stem = input_path.stem
    asr_cached = False
    asr_bypassed = False
    media_info: MediaInfo | None = None

    if retranslate:
        emitter.stage_start(stage="asr")
        asr_start = time.perf_counter()
        transcript = (
            preloaded_transcript
            if preloaded_transcript is not None
            else _lookup_retranslate_transcript(
                input_path,
                config=config,
                cache_manager=cache_manager,
            )
        )
        stem = _derive_retranslate_stem(input_path, transcript)
        raw_cues = transcript.cues
        media_info = transcript.media_info
        asr_cached = True
        asr_bypassed = False
        asr_ms = int((time.perf_counter() - asr_start) * 1000)
        emitter.stage_complete(stage="asr", latency_ms=asr_ms, cached=True)

        # Stage 2.5 over cached raw ASR output
        emitter.stage_start(stage="segment")
        seg_start = time.perf_counter()
        working_cues = process_stage2_5(
            raw_cues,
            config.segment,
            operating_mode=config.defaults.mode,
            nsfw=config.defaults.nsfw,
            vocalization_policy=config.effective_vocalization_policy(),
        )
        working_cues = tag_lyrics_cues(working_cues, lyrics_ranges)
        emitter.stage_complete(
            stage="segment",
            latency_ms=int((time.perf_counter() - seg_start) * 1000),
            cached=False,
        )
    elif is_subtitle_file(input_path):
        # Subtitle input bypasses Stages 1, 2, and ASR resegmentation (Stage 2.5)
        emitter.stage_start(stage="ingest")
        sub_start = time.perf_counter()
        parsed_cues = load_subtitles(input_path)
        working_cues = tag_lyrics_cues(parsed_cues, lyrics_ranges)
        asr_cached = False
        asr_bypassed = True
        emitter.stage_complete(
            stage="ingest",
            latency_ms=int((time.perf_counter() - sub_start) * 1000),
            cached=False,
        )
    else:
        raw_cues, media_info, asr_cached = _run_stages_1_and_2_media(
            input_path,
            config=config,
            cache_manager=cache_manager,
            force_asr=force_asr,
            adapters=adapters,
            emitter=emitter,
            shared_asr_slot=shared_asr_slot,
        )
        # Stage 2.5: Deterministic hallucination filter & SOV clause resegmentation
        emitter.stage_start(stage="segment")
        seg_start = time.perf_counter()
        working_cues = process_stage2_5(
            raw_cues,
            config.segment,
            operating_mode=config.defaults.mode,
            nsfw=config.defaults.nsfw,
            vocalization_policy=config.effective_vocalization_policy(),
        )
        working_cues = tag_lyrics_cues(working_cues, lyrics_ranges)
        emitter.stage_complete(
            stage="segment",
            latency_ms=int((time.perf_counter() - seg_start) * 1000),
            cached=False,
        )

    # Stage 3: Alias normalization (longest-match-first `asr_aliases -> canonical`)
    emitter.stage_start(stage="bindings")
    bind_start = time.perf_counter()
    normalized_cues = normalize_cues(working_cues, bindings)
    emitter.stage_complete(
        stage="bindings",
        latency_ms=int((time.perf_counter() - bind_start) * 1000),
        cached=False,
    )

    # Stages 4-6: Translation, Verification, Checkpointing & Frontier Escalation
    emitter.stage_start(stage="translate")
    trans_start = time.perf_counter()
    translation = translate_cues(
        normalized_cues,
        config=config,
        bindings=bindings,
        local_client=local_llm,
        frontier_client=frontier_llm,
        checkpoint_store=checkpoint_store,
        emitter=emitter,
    )
    emitter.stage_complete(
        stage="translate",
        latency_ms=int((time.perf_counter() - trans_start) * 1000),
        cached=False,
    )

    # Stage 7: Subtitle Assembly & Always-On Run Report
    emitter.stage_start(stage="emit")
    emit_start = time.perf_counter()

    out_dir.mkdir(parents=True, exist_ok=True)
    subtitle_paths = _emit_subtitle_formats(
        translation.cues,
        out_dir,
        stem=stem,
        config=config,
        media_info=media_info,
    )
    report_path = out_dir / f"{stem}.report.json"
    all_outputs = tuple(str(p) for p in (*subtitle_paths, report_path))

    finished_at = datetime.now(UTC)
    duration_ms = int((time.perf_counter() - track_wall_start) * 1000)

    report = build_run_report(
        input_path=input_path,
        config=config,
        outputs=all_outputs,
        total_cues=len(translation.cues),
        flagged_cues=translation.flags,
        bindings=bindings,
        media_info=media_info,
        preflight=preflight_report,
        escalated_cues=translation.escalated_cues,
        escalated_batches=translation.escalated_batches,
        asr_cached=asr_cached,
        asr_bypassed=asr_bypassed,
        resumed_batches=translation.resumed_batches,
        started_at=track_started_at,
        finished_at=finished_at,
        duration_ms=duration_ms,
    )
    write_run_report(report, out_dir, stem=stem)

    emitter.stage_complete(
        stage="emit",
        latency_ms=int((time.perf_counter() - emit_start) * 1000),
        cached=False,
    )

    return SingleRunOutcome(
        report=report,
        report_path=str(report_path),
        output_paths=all_outputs,
        smoketest_json_path=smoketest_json_path,
        smoketest_md_path=smoketest_md_path,
        exit_code=report.exit_code,
    )


def _open_llm_clients(
    stack: contextlib.ExitStack,
    *,
    config: KotosubConfig,
    adapters: PipelineAdapters,
) -> tuple[LlmClient | None, LlmClient | None]:
    if config.defaults.target_lang == TargetLang.JA:
        return None, None

    local_llm: LlmClient
    if adapters.local_llm is not None:
        local_llm = adapters.local_llm
    else:
        owned_local = create_local_llm(config)
        local_close = getattr(owned_local, "close", None)
        if callable(local_close):
            stack.callback(local_close)
        local_llm = owned_local

    frontier_llm: LlmClient | None = None
    if config.effective_frontier_enabled():
        if adapters.frontier_llm is not None:
            frontier_llm = adapters.frontier_llm
        else:
            owned_frontier = create_frontier_llm(config)
            if owned_frontier is not None:
                frontier_close = getattr(owned_frontier, "close", None)
                if callable(frontier_close):
                    stack.callback(frontier_close)
            frontier_llm = owned_frontier

    return local_llm, frontier_llm


def run_pipeline(
    input_path: Path,
    *,
    config: KotosubConfig,
    binding_paths: Sequence[Path | str] = (),
    out_dir: Path | None = None,
    lyrics_ranges: Sequence[str | tuple[int, int]] = (),
    force_asr: bool = False,
    emitter: EventEmitter | None = None,
    adapters: PipelineAdapters | None = None,
) -> PipelineOutcome:
    """Execute the full deterministic kotosub pipeline for a single file or folder batch."""
    active_emitter = emitter if emitter is not None else EventEmitter(enabled=False)
    active_adapters = adapters if adapters is not None else PipelineAdapters()
    parsed_lyrics_ranges = _validate_lyrics_ranges(lyrics_ranges)

    is_batch = input_path.is_dir()
    tracks = discover_tracks(input_path)
    effective_out_dir = (
        out_dir
        if out_dir is not None
        else (input_path if is_batch else input_path.parent)
    )
    effective_out_dir.mkdir(parents=True, exist_ok=True)

    run_started_at = datetime.now(UTC)
    run_wall_start = time.perf_counter()

    # Pre-Flight Gate (runs once on single input or first track for directory batches)
    preflight_report: SmokeTestReport | None = None
    smoketest_json_path: str | None = None
    smoketest_md_path: str | None = None
    preflight_target = tracks[0]

    if config.preflight.enabled and config.preflight.mode != PreflightMode.OFF:
        smoketest_outcome = run_smoketest(
            config,
            binding_paths=binding_paths,
            media_path=preflight_target,
            out_dir=effective_out_dir,
            mode=config.preflight.mode,
            emitter=active_emitter,
            write_reports=True,
            report_stem=preflight_target.stem,
            skip_audio_stages=False,
            adapters=active_adapters,
        )
        preflight_report = smoketest_outcome.report
        smoketest_json_path = smoketest_outcome.json_report_path
        smoketest_md_path = smoketest_outcome.markdown_report_path

        if not preflight_report.passed:
            abort_msg = _preflight_failure_summary(preflight_report)
            abort_duration = int((time.perf_counter() - run_wall_start) * 1000)
            abort_finished = datetime.now(UTC)
            first_report_path = effective_out_dir / f"{preflight_target.stem}.report.json"

            aborted_track_report = build_run_report(
                input_path=preflight_target,
                config=config,
                outputs=(str(first_report_path),),
                preflight=preflight_report,
                asr_bypassed=is_subtitle_file(preflight_target),
                status=RunStatus.ABORTED_PREFLIGHT,
                exit_code=ExitCode.PREFLIGHT_FAILED,
                started_at=run_started_at,
                finished_at=abort_finished,
                duration_ms=abort_duration,
                error_message=abort_msg,
            )
            write_run_report(
                aborted_track_report,
                effective_out_dir,
                stem=preflight_target.stem,
            )
            active_emitter.error(
                exit_code=ExitCode.PREFLIGHT_FAILED,
                code="PREFLIGHT_FAILED",
                message=abort_msg,
            )

            if is_batch:
                aborted_batch = aggregate_batch_report(
                    input_dir=input_path,
                    output_dir=effective_out_dir,
                    tracks=(),
                    track_report_paths=(),
                    config=config,
                    preflight=preflight_report,
                    started_at=run_started_at,
                    finished_at=abort_finished,
                    duration_ms=abort_duration,
                )
                batch_report_path = write_batch_report(aborted_batch, effective_out_dir)
                return BatchRunOutcome(
                    batch_report=aborted_batch,
                    batch_report_path=str(batch_report_path),
                    track_outcomes=(),
                    smoketest_json_path=smoketest_json_path,
                    smoketest_md_path=smoketest_md_path,
                    exit_code=ExitCode.PREFLIGHT_FAILED,
                )

            return SingleRunOutcome(
                report=aborted_track_report,
                report_path=str(first_report_path),
                output_paths=(str(first_report_path),),
                smoketest_json_path=smoketest_json_path,
                smoketest_md_path=smoketest_md_path,
                exit_code=ExitCode.PREFLIGHT_FAILED,
            )

    # Load and merge stackable bindings once for the entire run/batch
    merged_bindings = load_bindings(binding_paths)
    resolved_cache_dir = _resolve_cache_dir(config)
    cache_manager = AsrCacheManager(resolved_cache_dir)
    checkpoint_store = CheckpointStore(resolved_cache_dir)

    with contextlib.ExitStack() as stack:
        local_llm, frontier_llm = _open_llm_clients(
            stack,
            config=config,
            adapters=active_adapters,
        )

        if not is_batch:
            track = tracks[0]
            try:
                outcome = _execute_single_track(
                    track,
                    config=config,
                    bindings=merged_bindings,
                    out_dir=effective_out_dir,
                    cache_manager=cache_manager,
                    checkpoint_store=checkpoint_store,
                    lyrics_ranges=parsed_lyrics_ranges,
                    force_asr=force_asr,
                    retranslate=False,
                    preflight_report=preflight_report,
                    smoketest_json_path=smoketest_json_path,
                    smoketest_md_path=smoketest_md_path,
                    adapters=active_adapters,
                    local_llm=local_llm,
                    frontier_llm=frontier_llm,
                    emitter=active_emitter,
                )
            except KotosubError as exc:
                failed_report = build_run_report(
                    input_path=track,
                    config=config,
                    bindings=merged_bindings,
                    preflight=preflight_report,
                    asr_bypassed=is_subtitle_file(track),
                    status=RunStatus.FAILED,
                    exit_code=exc.exit_code,
                    started_at=run_started_at,
                    finished_at=datetime.now(UTC),
                    duration_ms=int((time.perf_counter() - run_wall_start) * 1000),
                    error_message=exc.message,
                )
                with contextlib.suppress(OSError):
                    write_run_report(failed_report, effective_out_dir, stem=track.stem)
                active_emitter.error(
                    exit_code=exc.exit_code,
                    code=exc.exit_code.name,
                    message=exc.message,
                )
                raise

            active_emitter.run_complete(
                outputs=outcome.output_paths,
                total_cues=outcome.report.total_cues,
                flagged_cues=outcome.report.flagged_cues_count,
                exit_code=outcome.exit_code,
            )
            return outcome

        # Folder batch execution across all discovered tracks
        track_outcomes: list[SingleRunOutcome] = []
        track_reports: list[RunReport] = []
        track_report_paths: list[str] = []
        all_batch_outputs: list[str] = []
        total_tracks = len(tracks)
        shared_asr_slot: list[AsrEngine] = []

        for idx, track in enumerate(tracks, start=1):
            active_emitter.track_start(
                track_index=idx,
                total_tracks=total_tracks,
                input_path=str(track),
            )
            rel_parent = track.parent.relative_to(input_path)
            track_out_dir = (
                effective_out_dir / rel_parent if rel_parent != Path(".") else effective_out_dir
            )
            track_started = datetime.now(UTC)
            track_t0 = time.perf_counter()

            try:
                t_outcome = _execute_single_track(
                    track,
                    config=config,
                    bindings=merged_bindings,
                    out_dir=track_out_dir,
                    cache_manager=cache_manager,
                    checkpoint_store=checkpoint_store,
                    lyrics_ranges=parsed_lyrics_ranges,
                    force_asr=force_asr,
                    retranslate=False,
                    preflight_report=preflight_report,
                    smoketest_json_path=smoketest_json_path,
                    smoketest_md_path=smoketest_md_path,
                    adapters=active_adapters,
                    local_llm=local_llm,
                    frontier_llm=frontier_llm,
                    emitter=active_emitter,
                    shared_asr_slot=shared_asr_slot,
                )
            except KotosubError as exc:
                failed_report = build_run_report(
                    input_path=track,
                    config=config,
                    bindings=merged_bindings,
                    preflight=preflight_report,
                    status=RunStatus.FAILED,
                    exit_code=exc.exit_code,
                    started_at=track_started,
                    finished_at=datetime.now(UTC),
                    duration_ms=int((time.perf_counter() - track_t0) * 1000),
                    error_message=exc.message,
                )
                failed_path = write_run_report(failed_report, track_out_dir, stem=track.stem)
                t_outcome = SingleRunOutcome(
                    report=failed_report,
                    report_path=str(failed_path),
                    output_paths=(str(failed_path),),
                    smoketest_json_path=smoketest_json_path,
                    smoketest_md_path=smoketest_md_path,
                    exit_code=exc.exit_code,
                )
                active_emitter.error(
                    exit_code=exc.exit_code,
                    code=exc.exit_code.name,
                    message=exc.message,
                )

            track_outcomes.append(t_outcome)
            track_reports.append(t_outcome.report)
            track_report_paths.append(t_outcome.report_path)
            all_batch_outputs.extend(t_outcome.output_paths)

            active_emitter.track_complete(
                track_index=idx,
                total_tracks=total_tracks,
                input_path=str(track),
                exit_code=t_outcome.exit_code,
                flagged_cues=t_outcome.report.flagged_cues_count,
            )

        batch_finished_at = datetime.now(UTC)
        batch_duration_ms = int((time.perf_counter() - run_wall_start) * 1000)
        batch_report = aggregate_batch_report(
            input_dir=input_path,
            output_dir=effective_out_dir,
            tracks=track_reports,
            track_report_paths=track_report_paths,
            config=config,
            bindings=merged_bindings,
            preflight=preflight_report,
            started_at=run_started_at,
            finished_at=batch_finished_at,
            duration_ms=batch_duration_ms,
        )
        batch_report_path = write_batch_report(batch_report, effective_out_dir)
        all_batch_outputs.append(str(batch_report_path))

        active_emitter.run_complete(
            outputs=tuple(all_batch_outputs),
            total_cues=batch_report.total_cues,
            flagged_cues=batch_report.total_flagged_cues,
            exit_code=batch_report.exit_code,
        )
        return BatchRunOutcome(
            batch_report=batch_report,
            batch_report_path=str(batch_report_path),
            track_outcomes=tuple(track_outcomes),
            smoketest_json_path=smoketest_json_path,
            smoketest_md_path=smoketest_md_path,
            exit_code=batch_report.exit_code,
        )


def retranslate_pipeline(
    input_path: Path,
    *,
    config: KotosubConfig,
    binding_paths: Sequence[Path | str] = (),
    out_dir: Path | None = None,
    lyrics_ranges: Sequence[str | tuple[int, int]] = (),
    emitter: EventEmitter | None = None,
    adapters: PipelineAdapters | None = None,
) -> SingleRunOutcome:
    """Run Pre-Flight + Stages 3-7 directly from an existing cached `*.asr.json` transcript."""
    active_emitter = emitter if emitter is not None else EventEmitter(enabled=False)
    active_adapters = adapters if adapters is not None else PipelineAdapters()
    parsed_lyrics_ranges = _validate_lyrics_ranges(lyrics_ranges)

    resolved_cache_dir = _resolve_cache_dir(config)
    cache_manager = AsrCacheManager(resolved_cache_dir)

    # Verify cached ASR transcript exists up front so missing caches yield ExitCode.ASR_ERROR (30).
    try:
        transcript = _lookup_retranslate_transcript(
            input_path,
            config=config,
            cache_manager=cache_manager,
        )
    except KotosubError as exc:
        active_emitter.error(
            exit_code=exc.exit_code,
            code=exc.exit_code.name,
            message=exc.message,
        )
        raise

    effective_out_dir = (
        out_dir
        if out_dir is not None
        else (Path.cwd() if _is_asr_json_file(input_path) else input_path.parent)
    )
    effective_out_dir.mkdir(parents=True, exist_ok=True)

    run_started_at = datetime.now(UTC)
    run_wall_start = time.perf_counter()
    stem = _derive_retranslate_stem(input_path, transcript)

    # Pre-Flight Gate (skips audio/ffmpeg/separator/ASR stages since ASR is cached)
    preflight_report: SmokeTestReport | None = None
    smoketest_json_path: str | None = None
    smoketest_md_path: str | None = None

    if config.preflight.enabled and config.preflight.mode != PreflightMode.OFF:
        smoketest_outcome = run_smoketest(
            config,
            binding_paths=binding_paths,
            media_path=input_path,
            out_dir=effective_out_dir,
            mode=config.preflight.mode,
            emitter=active_emitter,
            write_reports=True,
            report_stem=stem,
            skip_audio_stages=True,
            adapters=active_adapters,
        )
        preflight_report = smoketest_outcome.report
        smoketest_json_path = smoketest_outcome.json_report_path
        smoketest_md_path = smoketest_outcome.markdown_report_path

        if not preflight_report.passed:
            abort_msg = _preflight_failure_summary(preflight_report)
            abort_report_path = effective_out_dir / f"{stem}.report.json"
            aborted = build_run_report(
                input_path=input_path,
                config=config,
                outputs=(str(abort_report_path),),
                preflight=preflight_report,
                asr_cached=True,
                status=RunStatus.ABORTED_PREFLIGHT,
                exit_code=ExitCode.PREFLIGHT_FAILED,
                started_at=run_started_at,
                finished_at=datetime.now(UTC),
                duration_ms=int((time.perf_counter() - run_wall_start) * 1000),
                error_message=abort_msg,
            )
            write_run_report(aborted, effective_out_dir, stem=stem)
            active_emitter.error(
                exit_code=ExitCode.PREFLIGHT_FAILED,
                code="PREFLIGHT_FAILED",
                message=abort_msg,
            )
            return SingleRunOutcome(
                report=aborted,
                report_path=str(abort_report_path),
                output_paths=(str(abort_report_path),),
                smoketest_json_path=smoketest_json_path,
                smoketest_md_path=smoketest_md_path,
                exit_code=ExitCode.PREFLIGHT_FAILED,
            )

    merged_bindings = load_bindings(binding_paths)
    checkpoint_store = CheckpointStore(resolved_cache_dir)

    with contextlib.ExitStack() as stack:
        local_llm, frontier_llm = _open_llm_clients(
            stack,
            config=config,
            adapters=active_adapters,
        )
        try:
            outcome = _execute_single_track(
                input_path,
                config=config,
                bindings=merged_bindings,
                out_dir=effective_out_dir,
                cache_manager=cache_manager,
                checkpoint_store=checkpoint_store,
                lyrics_ranges=parsed_lyrics_ranges,
                force_asr=False,
                retranslate=True,
                preloaded_transcript=transcript,
                preflight_report=preflight_report,
                smoketest_json_path=smoketest_json_path,
                smoketest_md_path=smoketest_md_path,
                adapters=active_adapters,
                local_llm=local_llm,
                frontier_llm=frontier_llm,
                emitter=active_emitter,
            )
        except KotosubError as exc:
            failed_report = build_run_report(
                input_path=input_path,
                config=config,
                bindings=merged_bindings,
                preflight=preflight_report,
                status=RunStatus.FAILED,
                exit_code=exc.exit_code,
                started_at=run_started_at,
                finished_at=datetime.now(UTC),
                duration_ms=int((time.perf_counter() - run_wall_start) * 1000),
                error_message=exc.message,
            )
            with contextlib.suppress(OSError):
                write_run_report(failed_report, effective_out_dir, stem=stem)
            active_emitter.error(
                exit_code=exc.exit_code,
                code=exc.exit_code.name,
                message=exc.message,
            )
            raise

    active_emitter.run_complete(
        outputs=outcome.output_paths,
        total_cues=outcome.report.total_cues,
        flagged_cues=outcome.report.flagged_cues_count,
        exit_code=outcome.exit_code,
    )
    return outcome
