"""Media probing (`ffprobe`), WAV extraction (`ffmpeg`), binaural channel handling, and discovery.

All external `ffmpeg`/`ffprobe` invocations accept an injectable `CommandRunner` so unit tests
execute 100% offline with zero external binary dependencies.
"""

from __future__ import annotations

import difflib
import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Final, Literal, Protocol, runtime_checkable

from kotosub.adapters.base import HealthCheckResult
from kotosub.config import AsmrConfig, KotosubConfig
from kotosub.models import BinauralMode, Cue, IngestError, MediaInfo, OperatingMode

VIDEO_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".m2ts", ".flv", ".wmv"}
)
AUDIO_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
)
MEDIA_EXTENSIONS: Final[frozenset[str]] = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
SUBTITLE_EXTENSIONS: Final[frozenset[str]] = frozenset({".srt", ".ass", ".ssa"})

_NATURAL_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(\d+)")
_FFMPEG_NAME_RE: Final[re.Pattern[str]] = re.compile(r"ffmpeg", re.IGNORECASE)
_DEDUP_STRIP_RE: Final[re.Pattern[str]] = re.compile(
    r"[\s。、！？!?…・,.\-—〜～「」『』()（）【】]+"
)


@runtime_checkable
class CommandRunner(Protocol):
    """Injectable subprocess runner protocol for deterministic offline testing."""

    def __call__(
        self,
        args: Sequence[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]: ...


def default_runner(
    args: Sequence[str],
    *,
    capture_output: bool = True,
    text: bool = True,
    check: bool = False,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command with UTF-8 decoding safe for Windows/CJK metadata."""
    return subprocess.run(
        list(args),
        capture_output=capture_output,
        text=text,
        check=check,
        timeout=timeout,
        encoding="utf-8" if text else None,
        errors="replace" if text else None,
    )


def resolve_ffprobe_bin(ffmpeg_bin: str) -> str:
    """Derive the sibling `ffprobe` binary path or command name from `ffmpeg_bin`."""
    cleaned = ffmpeg_bin.strip()
    if not cleaned:
        return "ffprobe"

    has_posix_sep = "/" in cleaned
    has_win_sep = "\\" in cleaned

    if has_posix_sep and not has_win_sep:
        posix_path = PurePosixPath(cleaned)
        name = posix_path.name
        probe_name = (
            _FFMPEG_NAME_RE.sub("ffprobe", name, count=1)
            if _FFMPEG_NAME_RE.search(name)
            else f"ffprobe{posix_path.suffix}"
        )
        return str(posix_path.with_name(probe_name))

    if has_win_sep:
        win_path = PureWindowsPath(cleaned)
        name = win_path.name
        probe_name = (
            _FFMPEG_NAME_RE.sub("ffprobe", name, count=1)
            if _FFMPEG_NAME_RE.search(name)
            else f"ffprobe{win_path.suffix}"
        )
        return str(win_path.with_name(probe_name))

    if _FFMPEG_NAME_RE.search(cleaned):
        return _FFMPEG_NAME_RE.sub("ffprobe", cleaned, count=1)
    return "ffprobe"


def _parse_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(str(value).strip())
    except (ValueError, TypeError):
        return None
    return parsed if parsed > 0 else None


def _parse_duration_ms(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(str(value).strip())
    except (ValueError, TypeError):
        return None
    if seconds < 0.0:
        return None
    return round(seconds * 1000.0)


def _extract_rotation_degrees(stream: dict[str, Any]) -> int:
    """Inspect stream tags and displaymatrix side data for 90/270-degree video rotation."""
    tags = stream.get("tags")
    if isinstance(tags, dict):
        raw_rotate = tags.get("rotate")
        if raw_rotate is not None:
            try:
                return round(float(str(raw_rotate))) % 360
            except (ValueError, TypeError):
                pass

    side_data_list = stream.get("side_data_list")
    if isinstance(side_data_list, list):
        for entry in side_data_list:
            if not isinstance(entry, dict):
                continue
            raw_rotation = entry.get("rotation")
            if raw_rotation is not None:
                try:
                    return round(float(str(raw_rotation))) % 360
                except (ValueError, TypeError):
                    continue
    return 0


def _format_subtitle_stream(stream: dict[str, Any]) -> str:
    idx = stream.get("index")
    codec = str(stream.get("codec_name") or "unknown")
    raw_tags = stream.get("tags")
    tags: dict[str, Any] = raw_tags if isinstance(raw_tags, dict) else {}
    lang = str(tags.get("language") or "").strip()
    title = str(tags.get("title") or "").strip()

    parts: list[str] = []
    if idx is not None:
        parts.append(f"#{idx}")
    parts.append(codec)
    if lang:
        parts.append(lang)
    if title:
        parts.append(title)
    return ":".join(parts)


def probe_media(
    media_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    runner: CommandRunner | None = None,
    timeout_s: float = 30.0,
) -> MediaInfo:
    """Probe a media file with `ffprobe` and return immutable stream geometry metadata."""
    if not media_path.is_file():
        raise IngestError(f"Media file not found: {media_path}")

    ffprobe_bin = resolve_ffprobe_bin(ffmpeg_bin)
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    active_runner = runner if runner is not None else default_runner

    try:
        proc = active_runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise IngestError(
            f"ffprobe binary not found ({ffprobe_bin!r}). Install FFmpeg or set "
            "`[ingest].ffmpeg_bin`."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise IngestError(f"ffprobe timed out after {timeout_s}s for {media_path}.") from exc
    except OSError as exc:
        raise IngestError(f"Failed to invoke ffprobe ({ffprobe_bin!r}): {exc}") from exc

    if proc.returncode != 0:
        stderr_msg = (proc.stderr or "").strip()
        raise IngestError(
            f"ffprobe failed (exit {proc.returncode}) for {media_path}: {stderr_msg}"
        )

    try:
        payload = json.loads(proc.stdout or "")
    except json.JSONDecodeError as exc:
        raise IngestError(
            f"ffprobe returned malformed JSON for {media_path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise IngestError(f"ffprobe JSON root must be an object for {media_path}.")

    raw_streams = payload.get("streams")
    if raw_streams is None:
        raw_streams = []
    if not isinstance(raw_streams, list):
        raise IngestError(f"ffprobe `streams` field must be a list for {media_path}.")

    fmt = payload.get("format")
    duration_ms: int | None = None
    if isinstance(fmt, dict):
        duration_ms = _parse_duration_ms(fmt.get("duration"))

    has_audio = False
    has_video = False
    width: int | None = None
    height: int | None = None
    audio_channels: int | None = None
    audio_sample_rate: int | None = None
    audio_codec: str | None = None
    video_codec: str | None = None
    subtitle_streams: list[str] = []
    stream_durations: list[int] = []

    for item in raw_streams:
        if not isinstance(item, dict):
            continue
        stream_dur = _parse_duration_ms(item.get("duration"))
        if stream_dur is not None:
            stream_durations.append(stream_dur)

        codec_type = str(item.get("codec_type") or "").lower()
        if codec_type == "video":
            disposition = item.get("disposition")
            is_attached_pic = (
                isinstance(disposition, dict) and disposition.get("attached_pic") == 1
            )
            if is_attached_pic:
                continue
            if not has_video:
                has_video = True
                raw_vcodec = item.get("codec_name")
                video_codec = str(raw_vcodec) if raw_vcodec else None
                raw_w = _parse_positive_int(item.get("width"))
                raw_h = _parse_positive_int(item.get("height"))
                if raw_w is not None and raw_h is not None:
                    rotation = _extract_rotation_degrees(item)
                    if rotation in (90, 270):
                        width, height = raw_h, raw_w
                    else:
                        width, height = raw_w, raw_h
        elif codec_type == "audio":
            if not has_audio:
                has_audio = True
                raw_acodec = item.get("codec_name")
                audio_codec = str(raw_acodec) if raw_acodec else None
                audio_channels = _parse_positive_int(item.get("channels"))
                audio_sample_rate = _parse_positive_int(item.get("sample_rate"))
        elif codec_type == "subtitle":
            subtitle_streams.append(_format_subtitle_stream(item))

    if duration_ms is None and stream_durations:
        duration_ms = max(stream_durations)

    return MediaInfo(
        path=str(media_path),
        duration_ms=duration_ms,
        has_audio=has_audio,
        has_video=has_video,
        width=width,
        height=height,
        audio_channels=audio_channels,
        audio_sample_rate=audio_sample_rate,
        audio_codec=audio_codec,
        video_codec=video_codec,
        subtitle_streams=tuple(subtitle_streams),
    )


def build_audio_filter_chain(
    *,
    operating_mode: OperatingMode,
    asmr_config: AsmrConfig | None = None,
    binaural_mode: BinauralMode = BinauralMode.MONO_MIX,
    channel_select: Literal["mono_mix", "left", "right"] | None = None,
) -> str | None:
    """Construct the `-af` FFmpeg audio filter chain for video/ASMR & binaural channel modes."""
    effective_asmr = asmr_config if asmr_config is not None else AsmrConfig()

    effective_channel: Literal["mono_mix", "left", "right"]
    if channel_select is not None:
        effective_channel = channel_select
    elif binaural_mode == BinauralMode.LEFT:
        effective_channel = "left"
    elif binaural_mode == BinauralMode.RIGHT:
        effective_channel = "right"
    else:
        effective_channel = "mono_mix"

    filters: list[str] = []
    if effective_channel == "left":
        filters.append("pan=mono|c0=c0")
    elif effective_channel == "right":
        filters.append("pan=mono|c0=c1")

    if operating_mode == OperatingMode.ASMR:
        whisper_filter = effective_asmr.whisper_audio_filter.strip()
        if whisper_filter:
            filters.append(whisper_filter)

    return ",".join(filters) if filters else None


def _resolve_effective_binaural(
    *,
    operating_mode: OperatingMode,
    binaural_mode: BinauralMode | None,
    config: KotosubConfig | None,
) -> BinauralMode:
    if binaural_mode is not None:
        return binaural_mode
    if config is not None and operating_mode == OperatingMode.ASMR:
        return config.asmr.binaural_mode
    return BinauralMode.MONO_MIX


def extract_wav(
    media_path: Path,
    out_wav: Path,
    *,
    config: KotosubConfig | None = None,
    sample_rate: int | None = None,
    operating_mode: OperatingMode | None = None,
    binaural_mode: BinauralMode | None = None,
    channel_select: Literal["mono_mix", "left", "right"] | None = None,
    audio_channels: int | None = None,
    media_info: MediaInfo | None = None,
    duration_s: float | None = None,
    ffmpeg_bin: str | None = None,
    runner: CommandRunner | None = None,
    timeout_s: float = 300.0,
) -> Path:
    """Extract a 16-bit PCM mono WAV suitable for ASR or vocal separation."""
    if not media_path.is_file():
        raise IngestError(f"Media file not found: {media_path}")
    if duration_s is not None and duration_s <= 0.0:
        raise IngestError(f"duration_s must be positive, got {duration_s}.")

    eff_ffmpeg = (
        ffmpeg_bin
        if ffmpeg_bin is not None
        else (config.ingest.ffmpeg_bin if config is not None else "ffmpeg")
    )
    eff_sample_rate = (
        sample_rate
        if sample_rate is not None
        else (config.ingest.sample_rate if config is not None else 16000)
    )
    eff_mode = (
        operating_mode
        if operating_mode is not None
        else (config.defaults.mode if config is not None else OperatingMode.VIDEO)
    )
    eff_asmr = config.asmr if config is not None else AsmrConfig()
    eff_binaural = _resolve_effective_binaural(
        operating_mode=eff_mode,
        binaural_mode=binaural_mode,
        config=config,
    )

    known_channels = (
        audio_channels
        if audio_channels is not None
        else (media_info.audio_channels if media_info is not None else None)
    )
    eff_channel_select = channel_select
    if known_channels == 1:
        effective_target = (
            eff_channel_select
            if eff_channel_select is not None
            else (
                "right"
                if eff_binaural == BinauralMode.RIGHT
                else ("left" if eff_binaural == BinauralMode.LEFT else "mono_mix")
            )
        )
        if effective_target == "right":
            raise IngestError(
                f"Cannot extract right channel from 1-channel mono audio: {media_path}"
            )
        eff_channel_select = "mono_mix"

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    audio_filter = build_audio_filter_chain(
        operating_mode=eff_mode,
        asmr_config=eff_asmr,
        binaural_mode=eff_binaural,
        channel_select=eff_channel_select,
    )

    cmd: list[str] = [eff_ffmpeg, "-y", "-v", "error", "-i", str(media_path), "-vn"]
    if duration_s is not None:
        cmd.extend(["-t", f"{duration_s:.3f}"])
    if audio_filter is not None:
        cmd.extend(["-af", audio_filter])
    cmd.extend(["-ac", "1", "-ar", str(eff_sample_rate), "-c:a", "pcm_s16le", str(out_wav)])

    active_runner = runner if runner is not None else default_runner
    try:
        proc = active_runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise IngestError(
            f"ffmpeg binary not found ({eff_ffmpeg!r}). Install FFmpeg or set "
            "`[ingest].ffmpeg_bin`."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise IngestError(
            f"ffmpeg WAV extraction timed out after {timeout_s}s for {media_path}."
        ) from exc
    except OSError as exc:
        raise IngestError(f"Failed to invoke ffmpeg ({eff_ffmpeg!r}): {exc}") from exc

    if proc.returncode != 0:
        stderr_msg = (proc.stderr or "").strip()
        raise IngestError(
            f"ffmpeg WAV extraction failed (exit {proc.returncode}) for {media_path}: {stderr_msg}"
        )

    return out_wav


def extract_binaural_wavs(
    media_path: Path,
    out_dir: Path,
    *,
    config: KotosubConfig | None = None,
    stem: str | None = None,
    sample_rate: int | None = None,
    operating_mode: OperatingMode | None = None,
    binaural_mode: BinauralMode | None = None,
    audio_channels: int | None = None,
    media_info: MediaInfo | None = None,
    duration_s: float | None = None,
    ffmpeg_bin: str | None = None,
    runner: CommandRunner | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Path]:
    """Extract channel-specific WAV(s) according to `binaural_mode`.

    Returns:
      - `mono_mix`: `{"mix": path}`
      - `left`: `{"left": path}`
      - `right`: `{"right": path}`
      - `dual_merge`: `{"left": left_path, "right": right_path}` (falls back to `{"mix": path}`
        when the source is known 1-channel mono)
    """
    eff_mode = (
        operating_mode
        if operating_mode is not None
        else (config.defaults.mode if config is not None else OperatingMode.VIDEO)
    )
    eff_binaural = _resolve_effective_binaural(
        operating_mode=eff_mode,
        binaural_mode=binaural_mode,
        config=config,
    )
    known_channels = (
        audio_channels
        if audio_channels is not None
        else (media_info.audio_channels if media_info is not None else None)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    base = stem if stem is not None else media_path.stem

    if known_channels == 1:
        if eff_binaural == BinauralMode.RIGHT:
            raise IngestError(
                f"Cannot extract right channel from 1-channel mono audio: {media_path}"
            )
        if eff_binaural in (BinauralMode.DUAL_MERGE, BinauralMode.LEFT):
            eff_binaural = BinauralMode.MONO_MIX

    if eff_binaural == BinauralMode.MONO_MIX:
        mix_path = extract_wav(
            media_path,
            out_dir / f"{base}.mix.wav",
            config=config,
            sample_rate=sample_rate,
            operating_mode=eff_mode,
            binaural_mode=eff_binaural,
            channel_select="mono_mix",
            audio_channels=known_channels,
            duration_s=duration_s,
            ffmpeg_bin=ffmpeg_bin,
            runner=runner,
            timeout_s=timeout_s,
        )
        return {"mix": mix_path}

    if eff_binaural == BinauralMode.LEFT:
        left_path = extract_wav(
            media_path,
            out_dir / f"{base}.left.wav",
            config=config,
            sample_rate=sample_rate,
            operating_mode=eff_mode,
            binaural_mode=eff_binaural,
            channel_select="left",
            audio_channels=known_channels,
            duration_s=duration_s,
            ffmpeg_bin=ffmpeg_bin,
            runner=runner,
            timeout_s=timeout_s,
        )
        return {"left": left_path}

    if eff_binaural == BinauralMode.RIGHT:
        right_path = extract_wav(
            media_path,
            out_dir / f"{base}.right.wav",
            config=config,
            sample_rate=sample_rate,
            operating_mode=eff_mode,
            binaural_mode=eff_binaural,
            channel_select="right",
            audio_channels=known_channels,
            duration_s=duration_s,
            ffmpeg_bin=ffmpeg_bin,
            runner=runner,
            timeout_s=timeout_s,
        )
        return {"right": right_path}

    left_path = extract_wav(
        media_path,
        out_dir / f"{base}.left.wav",
        config=config,
        sample_rate=sample_rate,
        operating_mode=eff_mode,
        binaural_mode=eff_binaural,
        channel_select="left",
        audio_channels=known_channels,
        duration_s=duration_s,
        ffmpeg_bin=ffmpeg_bin,
        runner=runner,
        timeout_s=timeout_s,
    )
    right_path = extract_wav(
        media_path,
        out_dir / f"{base}.right.wav",
        config=config,
        sample_rate=sample_rate,
        operating_mode=eff_mode,
        binaural_mode=eff_binaural,
        channel_select="right",
        audio_channels=known_channels,
        duration_s=duration_s,
        ffmpeg_bin=ffmpeg_bin,
        runner=runner,
        timeout_s=timeout_s,
    )
    return {"left": left_path, "right": right_path}


def _normalize_for_dedup(text: str) -> str:
    return _DEDUP_STRIP_RE.sub("", text).lower()


def _overlap_ratio(a: Cue, b: Cue) -> float:
    if a.duration_ms == 0 and b.duration_ms == 0:
        return 1.0 if a.start_ms == b.start_ms else 0.0
    inter = min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
    if inter <= 0:
        return 0.0
    denom = min(a.duration_ms, b.duration_ms)
    if denom <= 0:
        return 1.0
    return inter / denom


def _is_duplicate_dual_cue(
    a: Cue,
    b: Cue,
    *,
    overlap_threshold: float,
    text_similarity_threshold: float,
) -> bool:
    if _overlap_ratio(a, b) < overlap_threshold:
        return False
    norm_a = _normalize_for_dedup(a.source_text)
    norm_b = _normalize_for_dedup(b.source_text)
    if not norm_a or not norm_b:
        return norm_a == norm_b
    if norm_a == norm_b:
        return True
    if norm_a in norm_b or norm_b in norm_a:
        shorter = min(len(norm_a), len(norm_b))
        longer = max(len(norm_a), len(norm_b))
        if shorter / longer >= text_similarity_threshold:
            return True
    ratio = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
    return ratio >= text_similarity_threshold


def _prefer_cue(left_cue: Cue, right_cue: Cue) -> Cue:
    left_conf = left_cue.confidence if left_cue.confidence is not None else -1.0
    right_conf = right_cue.confidence if right_cue.confidence is not None else -1.0
    if right_conf > left_conf:
        return right_cue
    if left_conf > right_conf:
        return left_cue
    if len(right_cue.raw_text.strip()) > len(left_cue.raw_text.strip()):
        return right_cue
    return left_cue


def merge_dual_channel_cues(
    left_cues: Sequence[Cue],
    right_cues: Sequence[Cue],
    *,
    overlap_threshold: float = 0.5,
    text_similarity_threshold: float = 0.75,
) -> tuple[Cue, ...]:
    """Deterministically merge and deduplicate left/right dual-channel binaural ASR cues."""
    original_left = tuple(left_cues)
    left_slots: list[Cue] = list(original_left)
    unique_right: list[Cue] = []

    for r_cue in right_cues:
        matched_idx: int | None = None
        for idx, l_cue in enumerate(original_left):
            if _is_duplicate_dual_cue(
                l_cue,
                r_cue,
                overlap_threshold=overlap_threshold,
                text_similarity_threshold=text_similarity_threshold,
            ):
                matched_idx = idx
                break
        if matched_idx is not None:
            left_slots[matched_idx] = _prefer_cue(left_slots[matched_idx], r_cue)
        else:
            unique_right.append(r_cue)

    kept = left_slots + unique_right
    kept.sort(key=lambda c: (c.start_ms, c.end_ms, c.raw_text))
    return tuple(cue.model_copy(update={"cue_id": idx}) for idx, cue in enumerate(kept, start=1))


def extract_probe_slice(
    media_path: Path,
    out_wav: Path,
    *,
    duration_s: float = 3.0,
    config: KotosubConfig | None = None,
    ffmpeg_bin: str | None = None,
    runner: CommandRunner | None = None,
) -> Path:
    """Extract a short 16 kHz mono WAV slice for pre-flight / smoketest Steps 3-5."""
    return extract_wav(
        media_path,
        out_wav,
        config=config,
        sample_rate=config.ingest.sample_rate if config is not None else 16000,
        operating_mode=config.defaults.mode if config is not None else OperatingMode.VIDEO,
        binaural_mode=BinauralMode.MONO_MIX,
        channel_select="mono_mix",
        duration_s=duration_s,
        ffmpeg_bin=ffmpeg_bin,
        runner=runner,
    )


def _natural_sort_key(
    path: Path, root: Path
) -> tuple[tuple[tuple[int, int | str], ...], str]:
    rel = path.relative_to(root)
    part_keys: list[tuple[int, int | str]] = []
    for part in rel.parts:
        for chunk in _NATURAL_SPLIT_RE.split(part.lower()):
            if not chunk:
                continue
            if chunk.isdigit():
                part_keys.append((0, int(chunk)))
            else:
                part_keys.append((1, chunk))
        part_keys.append((2, "/"))
    return (tuple(part_keys), str(rel))


def _is_hidden_or_cache(rel_path: Path) -> bool:
    return any(part.startswith(".") or part == ".kotosub_cache" for part in rel_path.parts)


def discover_tracks(input_path: Path, *, recursive: bool = True) -> tuple[Path, ...]:
    """Discover a single supported file or naturally sorted media tracks inside a directory."""
    if not input_path.exists():
        raise IngestError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix not in MEDIA_EXTENSIONS and suffix not in SUBTITLE_EXTENSIONS:
            raise IngestError(
                f"Unsupported input file extension {input_path.suffix!r}: {input_path}"
            )
        return (input_path,)

    if not input_path.is_dir():
        raise IngestError(f"Input path is neither a file nor a directory: {input_path}")

    candidates: list[Path] = []
    iterator = input_path.rglob("*") if recursive else input_path.iterdir()
    for entry in iterator:
        if not entry.is_file():
            continue
        rel = entry.relative_to(input_path)
        if _is_hidden_or_cache(rel):
            continue
        if entry.suffix.lower() not in MEDIA_EXTENSIONS:
            continue
        candidates.append(entry)

    if not candidates:
        raise IngestError(f"No supported media tracks found in directory: {input_path}")

    candidates.sort(key=lambda p: _natural_sort_key(p, input_path))
    return tuple(candidates)


def _resolve_executable(
    binary: str,
    which_fn: Callable[[str], str | None],
) -> str | None:
    if Path(binary).is_file():
        return binary
    return which_fn(binary)


def ffmpeg_health_check(
    ffmpeg_bin: str = "ffmpeg",
    *,
    which_fn: Callable[[str], str | None] | None = None,
    runner: CommandRunner | None = None,
    timeout_s: float = 10.0,
) -> HealthCheckResult:
    """Verify `ffmpeg` and `ffprobe` availability and responsiveness."""
    start = time.perf_counter()
    active_which = which_fn if which_fn is not None else shutil.which
    active_runner = runner if runner is not None else default_runner

    ffprobe_bin = resolve_ffprobe_bin(ffmpeg_bin)
    resolved_ffmpeg = _resolve_executable(ffmpeg_bin, active_which)
    if resolved_ffmpeg is None:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return HealthCheckResult(
            ok=False,
            latency_ms=latency_ms,
            error_code="ERR_FFMPEG_NOT_FOUND",
            message=f"ffmpeg binary not found: {ffmpeg_bin!r}.",
            details={"ffmpeg_bin": ffmpeg_bin, "ffprobe_bin": ffprobe_bin},
        )

    resolved_ffprobe = _resolve_executable(ffprobe_bin, active_which)
    if resolved_ffprobe is None:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return HealthCheckResult(
            ok=False,
            latency_ms=latency_ms,
            error_code="ERR_FFPROBE_NOT_FOUND",
            message=f"ffprobe binary not found: {ffprobe_bin!r}.",
            details={
                "ffmpeg_bin": resolved_ffmpeg,
                "ffprobe_bin": ffprobe_bin,
            },
        )

    try:
        proc = active_runner(
            [resolved_ffmpeg, "-version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return HealthCheckResult(
            ok=False,
            latency_ms=latency_ms,
            error_code="ERR_FFMPEG_EXEC",
            message=f"Failed to execute ffmpeg ({resolved_ffmpeg!r}): {exc}",
            details={"ffmpeg_bin": resolved_ffmpeg, "ffprobe_bin": resolved_ffprobe},
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    if proc.returncode != 0:
        return HealthCheckResult(
            ok=False,
            latency_ms=latency_ms,
            error_code="ERR_FFMPEG_NONZERO",
            message=(
                f"ffmpeg -version exited with code {proc.returncode}: "
                f"{(proc.stderr or '').strip()}"
            ),
            details={"ffmpeg_bin": resolved_ffmpeg, "ffprobe_bin": resolved_ffprobe},
        )

    first_line = (proc.stdout or "").strip().splitlines()
    version_banner = first_line[0] if first_line else "ffmpeg available"
    return HealthCheckResult(
        ok=True,
        latency_ms=latency_ms,
        message=version_banner,
        details={
            "ffmpeg_bin": resolved_ffmpeg,
            "ffprobe_bin": resolved_ffprobe,
            "ffmpeg_version": version_banner,
        },
    )
