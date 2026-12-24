"""NDJSON stdout event models and emitter for GUI / subprocess consumers.

FROZEN CONTRACT (Milestone 1). Do not modify without lead approval.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from typing import Literal, TextIO

from pydantic import Field

from kotosub.models import CheckStatus, ExitCode, FrozenModel


def utc_timestamp_iso() -> str:
    """Return an ISO-8601 UTC timestamp formatted with trailing `Z`."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class PreflightStartEvent(FrozenModel):
    event: Literal["preflight_start"] = "preflight_start"
    mode: str
    checks: int = Field(ge=0)


class PreflightCheckEvent(FrozenModel):
    event: Literal["preflight_check"] = "preflight_check"
    id: str
    status: CheckStatus
    latency_ms: int = Field(default=0, ge=0)
    error_code: str | None = None
    message: str | None = None


class PreflightCompleteEvent(FrozenModel):
    event: Literal["preflight_complete"] = "preflight_complete"
    passed: bool
    status: CheckStatus
    total_latency_ms: int = Field(default=0, ge=0)
    report_json: str | None = None
    report_md: str | None = None


class StageStartEvent(FrozenModel):
    event: Literal["stage_start"] = "stage_start"
    stage: str
    ts: str = Field(default_factory=utc_timestamp_iso)


class StageCompleteEvent(FrozenModel):
    event: Literal["stage_complete"] = "stage_complete"
    stage: str
    ts: str = Field(default_factory=utc_timestamp_iso)
    latency_ms: int = Field(default=0, ge=0)
    cached: bool = False


class BatchDoneEvent(FrozenModel):
    event: Literal["batch_done"] = "batch_done"
    batch: int = Field(ge=1)
    total_batches: int = Field(ge=1)
    pass_rate: float = Field(ge=0.0, le=1.0)
    escalated: bool = False
    resumed: bool = False


class BatchEscalatedEvent(FrozenModel):
    event: Literal["batch_escalated"] = "batch_escalated"
    batch: int = Field(ge=1)
    reason: str
    pass_rate: float = Field(ge=0.0, le=1.0)
    cues: int = Field(ge=0)


class TrackStartEvent(FrozenModel):
    event: Literal["track_start"] = "track_start"
    track_index: int = Field(ge=1)
    total_tracks: int = Field(ge=1)
    input_path: str
    ts: str = Field(default_factory=utc_timestamp_iso)


class TrackCompleteEvent(FrozenModel):
    event: Literal["track_complete"] = "track_complete"
    track_index: int = Field(ge=1)
    total_tracks: int = Field(ge=1)
    input_path: str
    exit_code: int
    flagged_cues: int = Field(ge=0)


class RunCompleteEvent(FrozenModel):
    event: Literal["run_complete"] = "run_complete"
    outputs: tuple[str, ...]
    total_cues: int = Field(ge=0)
    flagged_cues: int = Field(ge=0)
    exit_code: int


class ErrorEvent(FrozenModel):
    event: Literal["error"] = "error"
    exit_code: int
    code: str
    message: str


KotosubEvent = (
    PreflightStartEvent
    | PreflightCheckEvent
    | PreflightCompleteEvent
    | StageStartEvent
    | StageCompleteEvent
    | BatchDoneEvent
    | BatchEscalatedEvent
    | TrackStartEvent
    | TrackCompleteEvent
    | RunCompleteEvent
    | ErrorEvent
)


class EventEmitter:
    """Writes structured NDJSON event envelopes to `stdout` when enabled.

    When `enabled=False`, every emit method is a strict no-op so `stdout`
    remains completely empty for human CLI runs.
    """

    def __init__(self, *, enabled: bool = False, stream: TextIO | None = None) -> None:
        self._enabled = enabled
        self._stream = stream

    @property
    def enabled(self) -> bool:
        return self._enabled

    def emit(self, event: KotosubEvent) -> None:
        """Serialize a single event as compact NDJSON to the configured stream."""
        if not self._enabled:
            return
        payload = event.model_dump(mode="json", exclude_none=True)
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        out = self._stream if self._stream is not None else sys.stdout
        out.write(line + "\n")
        out.flush()

    def preflight_start(self, *, mode: str, checks: int) -> None:
        self.emit(PreflightStartEvent(mode=mode, checks=checks))

    def preflight_check(
        self,
        *,
        check_id: str,
        status: CheckStatus,
        latency_ms: int,
        error_code: str | None = None,
        message: str | None = None,
    ) -> None:
        self.emit(
            PreflightCheckEvent(
                id=check_id,
                status=status,
                latency_ms=latency_ms,
                error_code=error_code,
                message=message,
            )
        )

    def preflight_complete(
        self,
        *,
        passed: bool,
        status: CheckStatus,
        total_latency_ms: int,
        report_json: str | None = None,
        report_md: str | None = None,
    ) -> None:
        self.emit(
            PreflightCompleteEvent(
                passed=passed,
                status=status,
                total_latency_ms=total_latency_ms,
                report_json=report_json,
                report_md=report_md,
            )
        )

    def stage_start(self, *, stage: str, ts: str | None = None) -> None:
        self.emit(
            StageStartEvent(stage=stage, ts=ts if ts is not None else utc_timestamp_iso())
        )

    def stage_complete(
        self,
        *,
        stage: str,
        latency_ms: int,
        cached: bool = False,
        ts: str | None = None,
    ) -> None:
        self.emit(
            StageCompleteEvent(
                stage=stage,
                latency_ms=latency_ms,
                cached=cached,
                ts=ts if ts is not None else utc_timestamp_iso(),
            )
        )

    def batch_done(
        self,
        *,
        batch: int,
        total_batches: int,
        pass_rate: float,
        escalated: bool = False,
        resumed: bool = False,
    ) -> None:
        self.emit(
            BatchDoneEvent(
                batch=batch,
                total_batches=total_batches,
                pass_rate=pass_rate,
                escalated=escalated,
                resumed=resumed,
            )
        )

    def batch_escalated(
        self,
        *,
        batch: int,
        reason: str,
        pass_rate: float,
        cues: int,
    ) -> None:
        self.emit(
            BatchEscalatedEvent(
                batch=batch,
                reason=reason,
                pass_rate=pass_rate,
                cues=cues,
            )
        )

    def track_start(
        self,
        *,
        track_index: int,
        total_tracks: int,
        input_path: str,
        ts: str | None = None,
    ) -> None:
        self.emit(
            TrackStartEvent(
                track_index=track_index,
                total_tracks=total_tracks,
                input_path=input_path,
                ts=ts if ts is not None else utc_timestamp_iso(),
            )
        )

    def track_complete(
        self,
        *,
        track_index: int,
        total_tracks: int,
        input_path: str,
        exit_code: ExitCode | int,
        flagged_cues: int,
    ) -> None:
        self.emit(
            TrackCompleteEvent(
                track_index=track_index,
                total_tracks=total_tracks,
                input_path=input_path,
                exit_code=int(exit_code),
                flagged_cues=flagged_cues,
            )
        )

    def run_complete(
        self,
        *,
        outputs: tuple[str, ...],
        total_cues: int,
        flagged_cues: int,
        exit_code: ExitCode | int,
    ) -> None:
        self.emit(
            RunCompleteEvent(
                outputs=outputs,
                total_cues=total_cues,
                flagged_cues=flagged_cues,
                exit_code=int(exit_code),
            )
        )

    def error(self, *, exit_code: ExitCode | int, code: str, message: str) -> None:
        self.emit(ErrorEvent(exit_code=int(exit_code), code=code, message=message))
