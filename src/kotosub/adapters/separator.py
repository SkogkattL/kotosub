"""Pluggable audio separation adapters (`none`, `2pass`, `custom`, and `3stem` hook).

Pure Python CLI wrappers only — ZERO top-level imports of `audio_separator`, `demucs`, or `torch`.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal

from kotosub.adapters.base import HealthCheckResult, Separator
from kotosub.adapters.ffmpeg import CommandRunner, default_runner
from kotosub.config import KotosubConfig
from kotosub.models import IngestError, SeparatorMode, StemKind

_STEM_AUDIO_EXTENSIONS: Final[frozenset[str]] = frozenset({".wav", ".flac", ".mp3", ".ogg"})


def _split_windows_cmd(cleaned: str) -> list[str]:
    """Split a Windows CLI template preserving backslashes while unquoting values."""
    tokens: list[str] = []
    current: list[str] = []
    quote_char: str | None = None
    in_token = False

    for ch in cleaned:
        if quote_char is not None:
            if ch == quote_char:
                quote_char = None
            else:
                current.append(ch)
        elif ch in ('"', "'"):
            quote_char = ch
            in_token = True
        elif ch.isspace():
            if in_token:
                tokens.append("".join(current))
                current.clear()
                in_token = False
        else:
            current.append(ch)
            in_token = True

    if quote_char is not None:
        raise IngestError(
            f"Malformed separator_cmd template {cleaned!r}: unclosed quote {quote_char!r}."
        )
    if in_token:
        tokens.append("".join(current))
    return tokens


def _tokenize_cmd_template(cmd_template: str) -> list[str]:
    """Tokenize a CLI command template without invoking a shell."""
    cleaned = cmd_template.strip()
    if not cleaned:
        raise IngestError("Separator command template (`separator_cmd`) is empty.")

    use_non_posix = os.name == "nt" and "\\" in cleaned
    if use_non_posix:
        tokens = _split_windows_cmd(cleaned)
    else:
        try:
            tokens = shlex.split(cleaned, posix=True)
        except ValueError as exc:
            raise IngestError(
                f"Malformed separator_cmd template {cmd_template!r}: {exc}"
            ) from exc

    if not tokens:
        raise IngestError("Separator command template (`separator_cmd`) produced no arguments.")
    return tokens


def _format_cmd_template(cmd_template: str, *, input_path: Path, out_dir: Path) -> list[str]:
    tokens = _tokenize_cmd_template(cmd_template)
    return [
        token.replace("{input}", str(input_path)).replace("{out_dir}", str(out_dir))
        for token in tokens
    ]


def _resolve_binary(binary: str, which_fn: Callable[[str], str | None]) -> str | None:
    if Path(binary).is_file():
        return binary
    return which_fn(binary)


def _list_audio_outputs(out_dir: Path) -> list[Path]:
    if not out_dir.is_dir():
        return []
    files = [
        p
        for p in out_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _STEM_AUDIO_EXTENSIONS
    ]
    # Prefer .wav over compressed outputs, then deterministic lexicographical path order.
    files.sort(key=lambda p: (0 if p.suffix.lower() == ".wav" else 1, str(p)))
    return files


def _snapshot_audio_outputs(out_dir: Path) -> dict[Path, tuple[int, int]]:
    snapshot: dict[Path, tuple[int, int]] = {}
    for candidate in _list_audio_outputs(out_dir):
        try:
            st = candidate.stat()
        except OSError:
            continue
        snapshot[candidate] = (st.st_mtime_ns, st.st_size)
    return snapshot


def _select_candidate_outputs(
    out_dir: Path,
    *,
    before: dict[Path, tuple[int, int]],
    input_stem: str,
) -> list[Path]:
    """Prefer files created/modified by this run; fall back cleanly on in-place reuse."""
    all_outputs = _list_audio_outputs(out_dir)
    fresh: list[Path] = []
    for candidate in all_outputs:
        try:
            st = candidate.stat()
        except OSError:
            continue
        sig = (st.st_mtime_ns, st.st_size)
        if candidate not in before or before[candidate] != sig:
            fresh.append(candidate)

    if fresh:
        return fresh

    lower_stem = input_stem.lower()
    if lower_stem:
        matching = [
            p
            for p in all_outputs
            if lower_stem in p.stem.lower() or lower_stem in p.parent.name.lower()
        ]
        if matching:
            return matching

    return all_outputs


def _extract_stem_label(candidate: Path, input_stem: str) -> str:
    """Strip the known `input_stem` prefix (case-insensitive) before stem-role classification."""
    raw = candidate.stem.lower()
    prefix = input_stem.lower()
    if prefix and raw.startswith(prefix):
        remainder = raw[len(prefix) :].lstrip(" _-().[]")
        if remainder:
            return remainder
    return raw


def _run_separator_command(
    cmd: list[str],
    *,
    runner: CommandRunner,
    timeout_s: float,
    label: str,
) -> None:
    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise IngestError(f"Separator executable not found for {label}: {cmd[0]!r}") from exc
    except subprocess.TimeoutExpired as exc:
        raise IngestError(f"Separator ({label}) timed out after {timeout_s}s.") from exc
    except OSError as exc:
        raise IngestError(f"Failed to execute separator ({label}): {exc}") from exc

    if proc.returncode != 0:
        stderr_msg = (proc.stderr or "").strip()
        raise IngestError(
            f"Separator ({label}) failed with exit code {proc.returncode}: {stderr_msg}"
        )


class NoneSeparator:
    """Pass-through separator returning the original mix untouched."""

    @property
    def name(self) -> str:
        return "none"

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
        if not audio_path.is_file():
            raise IngestError(f"Input audio file not found: {audio_path}")
        return {StemKind.MIX: audio_path}

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(
            ok=True,
            latency_ms=0,
            message="Audio separation disabled (mode=none).",
            details={"backend": "none"},
        )


class TwoPassSeparator:
    """Two-pass vocal/BGM separator wrapping `separator_cmd`, `audio-separator`, or `demucs`."""

    def __init__(
        self,
        *,
        separator_cmd: str = "",
        backend: Literal["auto", "audio-separator", "demucs", "custom"] = "auto",
        model: str | None = None,
        runner: CommandRunner | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        timeout_s: float = 1800.0,
    ) -> None:
        self._separator_cmd = separator_cmd
        self._backend = backend
        self._model = model
        self._runner = runner if runner is not None else default_runner
        self._which = which_fn if which_fn is not None else shutil.which
        self._timeout_s = timeout_s

    def _detect_backend(self) -> tuple[str, str] | None:
        if self._separator_cmd.strip():
            tokens = _tokenize_cmd_template(self._separator_cmd)
            resolved = _resolve_binary(tokens[0], self._which)
            if resolved is None:
                return None
            return ("custom", resolved)

        if self._backend == "custom":
            return None

        if self._backend in ("auto", "audio-separator"):
            resolved = _resolve_binary("audio-separator", self._which)
            if resolved is not None:
                return ("audio-separator", resolved)

        if self._backend in ("auto", "demucs"):
            resolved = _resolve_binary("demucs", self._which)
            if resolved is not None:
                return ("demucs", resolved)

        return None

    @property
    def name(self) -> str:
        if self._separator_cmd.strip() or self._backend == "custom":
            return "2pass:custom"
        detected = self._detect_backend()
        if detected is not None:
            return f"2pass:{detected[0]}"
        return "2pass"

    def _discover_two_pass_stems(
        self,
        candidates: list[Path],
        *,
        input_stem: str,
    ) -> dict[StemKind, Path]:
        stems: dict[StemKind, Path] = {}
        for candidate in candidates:
            label = _extract_stem_label(candidate, input_stem)
            if any(marker in label for marker in ("no_vocals", "non_vocals", "novocal")):
                stems.setdefault(StemKind.MUSIC, candidate)
            elif "vocal" in label:
                stems.setdefault(StemKind.VOCALS, candidate)
            elif any(
                marker in label
                for marker in ("instrumental", "accompaniment", "bgm", "music")
            ):
                stems.setdefault(StemKind.MUSIC, candidate)
        return stems

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
        if not audio_path.is_file():
            raise IngestError(f"Input audio file not found: {audio_path}")

        detected = self._detect_backend()
        if detected is None:
            raise IngestError(
                "No 2-pass audio separator backend found (`audio-separator`, `demucs`, or "
                "`[ingest].separator_cmd`). Install with `uv pip install 'kotosub[separator]'` "
                "or switch to `--separator none`."
            )

        backend_kind, binary = detected
        out_dir.mkdir(parents=True, exist_ok=True)
        before_snapshot = _snapshot_audio_outputs(out_dir)

        if backend_kind == "custom":
            cmd = _format_cmd_template(
                self._separator_cmd, input_path=audio_path, out_dir=out_dir
            )
            cmd[0] = binary
        elif backend_kind == "audio-separator":
            cmd = [
                binary,
                str(audio_path),
                "--output_dir",
                str(out_dir),
                "--output_format",
                "wav",
            ]
            if self._model:
                cmd.extend(["--model_filename", self._model])
        else:
            cmd = [binary, "--two-stems=vocals", "-o", str(out_dir), str(audio_path)]
            if self._model:
                cmd.extend(["-n", self._model])

        _run_separator_command(
            cmd,
            runner=self._runner,
            timeout_s=self._timeout_s,
            label=backend_kind,
        )

        candidates = _select_candidate_outputs(
            out_dir,
            before=before_snapshot,
            input_stem=audio_path.stem,
        )
        stems = self._discover_two_pass_stems(candidates, input_stem=audio_path.stem)
        if StemKind.VOCALS not in stems:
            raise IngestError(
                f"Separator ({backend_kind}) completed but no vocals stem was found in {out_dir}."
            )
        return stems

    def health_check(self) -> HealthCheckResult:
        start = time.perf_counter()
        if self._backend == "custom" and not self._separator_cmd.strip():
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_SEPARATOR_CMD_MISSING",
                message="Custom separator mode requires `[ingest].separator_cmd` to be configured.",
                details={"backend": "custom"},
            )

        try:
            detected = self._detect_backend()
        except IngestError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_SEPARATOR_CMD_INVALID",
                message=exc.message,
                details={"backend": self._backend},
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        if detected is None:
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_SEPARATOR_NOT_FOUND",
                message=(
                    "No 2-pass separator CLI available (`audio-separator`, `demucs`, or "
                    "`separator_cmd`)."
                ),
                details={"backend": self._backend},
            )

        backend_kind, binary = detected
        return HealthCheckResult(
            ok=True,
            latency_ms=latency_ms,
            message=f"Separator ready ({backend_kind}: {binary}).",
            details={"backend": backend_kind, "binary": binary},
        )


class ThreeStemSeparator:
    """Three-stem (`dialogue`, `music`, `sfx`) CLI hook ready for speech/music/sfx separation."""

    def __init__(
        self,
        *,
        separator_cmd: str = "",
        runner: CommandRunner | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        timeout_s: float = 1800.0,
    ) -> None:
        self._separator_cmd = separator_cmd
        self._runner = runner if runner is not None else default_runner
        self._which = which_fn if which_fn is not None else shutil.which
        self._timeout_s = timeout_s

    @property
    def name(self) -> str:
        return "3stem"

    def _discover_three_stems(
        self,
        candidates: list[Path],
        *,
        input_stem: str,
    ) -> dict[StemKind, Path]:
        stems: dict[StemKind, Path] = {}
        for candidate in candidates:
            label = _extract_stem_label(candidate, input_stem)
            has_no_vocal = any(tok in label for tok in ("no_vocal", "non_vocal", "novocal"))
            if any(tok in label for tok in ("dialogue", "dialog", "speech")) or (
                "vocal" in label and not has_no_vocal
            ):
                stems.setdefault(StemKind.DIALOGUE, candidate)
            elif any(tok in label for tok in ("sfx", "effects", "fx")):
                stems.setdefault(StemKind.SFX, candidate)
            elif has_no_vocal or any(
                tok in label for tok in ("music", "bgm", "instrumental", "accompaniment")
            ):
                stems.setdefault(StemKind.MUSIC, candidate)
        return stems

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
        if not audio_path.is_file():
            raise IngestError(f"Input audio file not found: {audio_path}")
        if not self._separator_cmd.strip():
            raise IngestError(
                "3-stem separator requires `[ingest].separator_cmd` to be configured."
            )

        cmd = _format_cmd_template(
            self._separator_cmd, input_path=audio_path, out_dir=out_dir
        )
        resolved = _resolve_binary(cmd[0], self._which)
        if resolved is None:
            raise IngestError(f"3-stem separator executable not found: {cmd[0]!r}")
        cmd[0] = resolved

        out_dir.mkdir(parents=True, exist_ok=True)
        before_snapshot = _snapshot_audio_outputs(out_dir)
        _run_separator_command(
            cmd,
            runner=self._runner,
            timeout_s=self._timeout_s,
            label="3stem",
        )

        candidates = _select_candidate_outputs(
            out_dir,
            before=before_snapshot,
            input_stem=audio_path.stem,
        )
        stems = self._discover_three_stems(candidates, input_stem=audio_path.stem)
        if StemKind.DIALOGUE not in stems:
            raise IngestError(
                f"3-stem separator completed but no dialogue/speech stem was found in {out_dir}."
            )
        return stems

    def health_check(self) -> HealthCheckResult:
        start = time.perf_counter()
        if not self._separator_cmd.strip():
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_SEPARATOR_CMD_MISSING",
                message="3-stem separator requires `[ingest].separator_cmd` to be configured.",
                details={"backend": "3stem"},
            )

        try:
            tokens = _tokenize_cmd_template(self._separator_cmd)
        except IngestError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_SEPARATOR_CMD_INVALID",
                message=exc.message,
                details={"backend": "3stem"},
            )

        resolved = _resolve_binary(tokens[0], self._which)
        latency_ms = int((time.perf_counter() - start) * 1000)
        if resolved is None:
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_SEPARATOR_NOT_FOUND",
                message=f"3-stem separator executable not found: {tokens[0]!r}.",
                details={"backend": "3stem"},
            )

        return HealthCheckResult(
            ok=True,
            latency_ms=latency_ms,
            message=f"3-stem separator ready ({resolved}).",
            details={"backend": "3stem", "binary": resolved},
        )


def create_separator(
    config: KotosubConfig,
    *,
    runner: CommandRunner | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> Separator:
    """Instantiate the configured `Separator` adapter from `KotosubConfig`."""
    mode = config.ingest.separator
    separator_cmd = config.ingest.separator_cmd

    if mode == SeparatorMode.NONE:
        return NoneSeparator()

    if mode == SeparatorMode.TWO_PASS:
        backend: Literal["auto", "custom"] = "custom" if separator_cmd.strip() else "auto"
        return TwoPassSeparator(
            separator_cmd=separator_cmd,
            backend=backend,
            runner=runner,
            which_fn=which_fn,
        )

    if mode == SeparatorMode.CUSTOM:
        if not separator_cmd.strip():
            raise IngestError(
                "Separator mode 'custom' requires `[ingest].separator_cmd` to be set."
            )
        return TwoPassSeparator(
            separator_cmd=separator_cmd,
            backend="custom",
            runner=runner,
            which_fn=which_fn,
        )

    if mode == SeparatorMode.THREE_STEM:
        return ThreeStemSeparator(
            separator_cmd=separator_cmd,
            runner=runner,
            which_fn=which_fn,
        )

    raise IngestError(f"Unsupported separator mode: {mode!r}")
