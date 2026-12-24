"""Always-on per-track `*.report.json` and folder `kotosub.batch.report.json` writers."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from kotosub.config import KotosubConfig
from kotosub.languages import TargetLang
from kotosub.models import (
    BatchRunReport,
    ExitCode,
    MediaInfo,
    MergedBindings,
    ModelMetadata,
    RunReport,
    RunStatus,
    SeparatorMode,
    SmokeTestReport,
    VerificationFlag,
)


def build_model_metadata(
    config: KotosubConfig,
    *,
    asr_bypassed: bool = False,
) -> ModelMetadata:
    """Construct `ModelMetadata` from resolved configuration for audit reports."""
    is_ja_only = config.defaults.target_lang == TargetLang.JA
    frontier_enabled = False if is_ja_only else config.effective_frontier_enabled()
    return ModelMetadata(
        asr_backend=None if asr_bypassed else config.asr.backend,
        asr_model=None if asr_bypassed else config.asr.model,
        separator=SeparatorMode.NONE.value if asr_bypassed else config.ingest.separator.value,
        local_llm_model=None if is_ja_only else config.llm.local.model,
        local_llm_base_url=None if is_ja_only else config.llm.local.base_url,
        frontier_llm_enabled=frontier_enabled,
        frontier_llm_model=(config.llm.frontier.model if frontier_enabled else None),
    )


def _resolve_status_and_exit(
    *,
    status: RunStatus | None,
    exit_code: ExitCode | None,
    unique_flagged_count: int,
    error_message: str | None,
) -> tuple[RunStatus, ExitCode]:
    resolved_status: RunStatus
    if status is not None:
        resolved_status = status
    elif exit_code == ExitCode.PREFLIGHT_FAILED:
        resolved_status = RunStatus.ABORTED_PREFLIGHT
    elif (
        exit_code is not None and exit_code not in (ExitCode.OK, ExitCode.FLAGGED)
    ) or error_message is not None:
        resolved_status = RunStatus.FAILED
    elif unique_flagged_count > 0 or exit_code == ExitCode.FLAGGED:
        resolved_status = RunStatus.FLAGGED
    else:
        resolved_status = RunStatus.SUCCESS

    if exit_code is not None:
        resolved_exit_code = exit_code
    elif resolved_status == RunStatus.SUCCESS:
        resolved_exit_code = ExitCode.OK
    elif resolved_status == RunStatus.FLAGGED:
        resolved_exit_code = ExitCode.FLAGGED
    elif resolved_status == RunStatus.ABORTED_PREFLIGHT:
        resolved_exit_code = ExitCode.PREFLIGHT_FAILED
    else:
        resolved_exit_code = ExitCode.INTERNAL_ERROR

    return resolved_status, resolved_exit_code


def build_run_report(
    *,
    input_path: str | Path,
    config: KotosubConfig,
    outputs: Sequence[str | Path] = (),
    total_cues: int = 0,
    flagged_cues: Sequence[VerificationFlag] = (),
    bindings: MergedBindings | None = None,
    media_info: MediaInfo | None = None,
    preflight: SmokeTestReport | None = None,
    models: ModelMetadata | None = None,
    escalated_cues: int = 0,
    escalated_batches: int = 0,
    asr_cached: bool = False,
    asr_bypassed: bool = False,
    resumed_batches: int = 0,
    status: RunStatus | None = None,
    exit_code: ExitCode | None = None,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
    duration_ms: int | None = None,
    error_message: str | None = None,
) -> RunReport:
    """Build a strictly validated per-track `RunReport` with unique-cue flag accounting."""
    flags_tuple = tuple(flagged_cues)
    unique_flagged_count = len({flag.cue_id for flag in flags_tuple})
    resolved_status, resolved_exit_code = _resolve_status_and_exit(
        status=status,
        exit_code=exit_code,
        unique_flagged_count=unique_flagged_count,
        error_message=error_message,
    )

    safe_total_cues = max(0, total_cues)
    flagged_cues_count = min(unique_flagged_count, safe_total_cues)
    passed_cues = max(0, safe_total_cues - flagged_cues_count)
    if safe_total_cues > 0:
        pass_rate = max(0.0, min(1.0, passed_cues / safe_total_cues))
    elif (
        resolved_status in (RunStatus.ABORTED_PREFLIGHT, RunStatus.FAILED)
        or unique_flagged_count > 0
    ):
        pass_rate = 0.0
    else:
        pass_rate = 1.0

    now = datetime.now(UTC)
    resolved_started = started_at if started_at is not None else now
    resolved_finished = finished_at if finished_at is not None else resolved_started
    if duration_ms is not None:
        resolved_duration_ms = max(0, duration_ms)
    else:
        delta_ms = int((resolved_finished - resolved_started).total_seconds() * 1000)
        resolved_duration_ms = max(0, delta_ms)

    binding_files = bindings.source_files if bindings is not None else ()
    binding_hashes = dict(bindings.source_hashes) if bindings is not None else {}
    resolved_models = (
        models if models is not None else build_model_metadata(config, asr_bypassed=asr_bypassed)
    )

    return RunReport(
        status=resolved_status,
        exit_code=resolved_exit_code,
        operating_mode=config.defaults.mode,
        nsfw=config.defaults.nsfw,
        vocalization_policy=(
            config.effective_vocalization_policy() or config.nsfw.vocalization_policy
        ),
        target_lang=config.defaults.target_lang,
        input_path=str(input_path),
        outputs=tuple(str(item) for item in outputs),
        config_digest=config.config_digest(),
        binding_files=binding_files,
        binding_hashes=binding_hashes,
        models=resolved_models,
        media_info=media_info,
        preflight=preflight,
        total_cues=safe_total_cues,
        passed_cues=passed_cues,
        flagged_cues_count=flagged_cues_count,
        pass_rate=pass_rate,
        escalated_cues=max(0, escalated_cues),
        escalated_batches=max(0, escalated_batches),
        asr_cached=asr_cached,
        resumed_batches=max(0, resumed_batches),
        flagged_cues=flags_tuple,
        started_at=resolved_started,
        finished_at=resolved_finished,
        duration_ms=resolved_duration_ms,
        error_message=error_message,
    )


def render_run_report_json(report: RunReport) -> str:
    """Serialize `RunReport` as deterministic pretty-printed UTF-8 JSON."""
    return report.model_dump_json(indent=2) + "\n"


def write_run_report(report: RunReport, out_dir: Path, *, stem: str) -> Path:
    """Write always-on `<stem>.report.json` under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{stem}.report.json"
    report_path.write_text(render_run_report_json(report), encoding="utf-8", newline="\n")
    return report_path


def aggregate_batch_report(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    tracks: Sequence[RunReport],
    track_report_paths: Sequence[str | Path],
    config: KotosubConfig,
    bindings: MergedBindings | None = None,
    preflight: SmokeTestReport | None = None,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
    duration_ms: int | None = None,
) -> BatchRunReport:
    """Aggregate per-track `RunReport` records into a folder-level `BatchRunReport`."""
    tracks_tuple = tuple(tracks)
    track_reports_tuple = tuple(str(path) for path in track_report_paths)

    total_tracks = len(tracks_tuple)
    succeeded_tracks = sum(1 for track in tracks_tuple if track.status == RunStatus.SUCCESS)
    flagged_tracks = sum(1 for track in tracks_tuple if track.status == RunStatus.FLAGGED)
    failed_list = [
        track
        for track in tracks_tuple
        if track.status in (RunStatus.FAILED, RunStatus.ABORTED_PREFLIGHT)
    ]
    failed_tracks = len(failed_list)

    total_cues = sum(track.total_cues for track in tracks_tuple)
    total_flagged_cues = sum(track.flagged_cues_count for track in tracks_tuple)

    batch_status: RunStatus
    batch_exit_code: ExitCode
    if (preflight is not None and not preflight.passed) or (
        failed_list and all(track.status == RunStatus.ABORTED_PREFLIGHT for track in failed_list)
    ):
        batch_status = RunStatus.ABORTED_PREFLIGHT
        batch_exit_code = ExitCode.PREFLIGHT_FAILED
    elif failed_list:
        batch_status = RunStatus.FAILED
        first_failed = failed_list[0]
        if first_failed.exit_code != ExitCode.OK:
            batch_exit_code = first_failed.exit_code
        else:
            batch_exit_code = ExitCode.INTERNAL_ERROR
    elif flagged_tracks > 0:
        batch_status = RunStatus.FLAGGED
        batch_exit_code = ExitCode.FLAGGED
    else:
        batch_status = RunStatus.SUCCESS
        batch_exit_code = ExitCode.OK

    if total_cues > 0:
        passed_total = sum(track.passed_cues for track in tracks_tuple)
        overall_pass_rate = max(0.0, min(1.0, passed_total / total_cues))
    elif batch_status in (RunStatus.FAILED, RunStatus.ABORTED_PREFLIGHT):
        overall_pass_rate = 0.0
    else:
        overall_pass_rate = 1.0

    now = datetime.now(UTC)
    if started_at is not None:
        resolved_started = started_at
    elif tracks_tuple:
        resolved_started = min(track.started_at for track in tracks_tuple)
    else:
        resolved_started = now

    if finished_at is not None:
        resolved_finished = finished_at
    elif tracks_tuple:
        resolved_finished = max(track.finished_at for track in tracks_tuple)
    else:
        resolved_finished = resolved_started

    if duration_ms is not None:
        resolved_duration_ms = max(0, duration_ms)
    else:
        delta_ms = int((resolved_finished - resolved_started).total_seconds() * 1000)
        resolved_duration_ms = max(0, delta_ms)

    binding_files = bindings.source_files if bindings is not None else ()
    binding_hashes = dict(bindings.source_hashes) if bindings is not None else {}

    return BatchRunReport(
        status=batch_status,
        exit_code=batch_exit_code,
        operating_mode=config.defaults.mode,
        nsfw=config.defaults.nsfw,
        target_lang=config.defaults.target_lang,
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        config_digest=config.config_digest(),
        binding_files=binding_files,
        binding_hashes=binding_hashes,
        preflight=preflight,
        total_tracks=total_tracks,
        succeeded_tracks=succeeded_tracks,
        flagged_tracks=flagged_tracks,
        failed_tracks=failed_tracks,
        total_cues=total_cues,
        total_flagged_cues=total_flagged_cues,
        overall_pass_rate=overall_pass_rate,
        track_reports=track_reports_tuple,
        tracks=tracks_tuple,
        started_at=resolved_started,
        finished_at=resolved_finished,
        duration_ms=resolved_duration_ms,
    )


def render_batch_report_json(report: BatchRunReport) -> str:
    """Serialize `BatchRunReport` as deterministic pretty-printed UTF-8 JSON."""
    return report.model_dump_json(indent=2) + "\n"


def write_batch_report(report: BatchRunReport, out_dir: Path) -> Path:
    """Write folder-level `kotosub.batch.report.json` under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "kotosub.batch.report.json"
    report_path.write_text(render_batch_report_json(report), encoding="utf-8", newline="\n")
    return report_path
