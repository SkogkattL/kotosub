"""Subtitle input parsing (`.srt`, `.ass`/`.ssa`) and deterministic `--lyrics-range` tagging."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from kotosub.models import ConfigError, Cue, IngestError, StemKind

SUBTITLE_EXTENSIONS: Final[frozenset[str]] = frozenset({".srt", ".ass", ".ssa"})

_SRT_TIME_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?P<sh>\d{1,2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{1,3})"
    r"\s*-->\s*"
    r"(?P<eh>\d{1,2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{1,3})"
    r"(?:\s+.*)?$"
)
_ASS_TIME_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})[.:](?P<frac>\d{2,3})\s*$"
)
_ASS_OVERRIDE_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\\)\{[^}]*\}")
_LYRICS_TS_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?P<h>\d{1,2}):)?(?P<m>\d{1,3}):(?P<s>\d{2})(?:[.,](?P<ms>\d{1,3}))?$"
)
_DEFAULT_ASS_FORMAT: Final[tuple[str, ...]] = (
    "layer",
    "start",
    "end",
    "style",
    "name",
    "marginl",
    "marginr",
    "marginv",
    "effect",
    "text",
)


def is_subtitle_file(path: Path) -> bool:
    """Return `True` when `path` has a supported subtitle extension (`.srt`, `.ass`, `.ssa`)."""
    return path.suffix.lower() in SUBTITLE_EXTENSIONS


def _frac_to_ms(raw_frac: str) -> int:
    padded = raw_frac.ljust(3, "0")[:3]
    return int(padded)


def _hms_to_ms(hours: int, minutes: int, seconds: int, millis: int) -> int:
    return ((hours * 3600) + (minutes * 60) + seconds) * 1000 + millis


def _parse_srt_time_line(line: str, block_num: int) -> tuple[int, int]:
    match = _SRT_TIME_LINE_RE.match(line)
    if match is None:
        raise IngestError(f"Invalid SRT timestamp line in block #{block_num}: {line!r}")

    sh, sm, ss = int(match.group("sh")), int(match.group("sm")), int(match.group("ss"))
    eh, em, es = int(match.group("eh")), int(match.group("em")), int(match.group("es"))
    if sm >= 60 or ss >= 60 or em >= 60 or es >= 60:
        raise IngestError(f"Out-of-range SRT timestamp values in block #{block_num}: {line!r}")

    start_ms = _hms_to_ms(sh, sm, ss, _frac_to_ms(match.group("sms")))
    end_ms = _hms_to_ms(eh, em, es, _frac_to_ms(match.group("ems")))
    if end_ms < start_ms:
        raise IngestError(
            f"Inverted SRT timestamp range in block #{block_num}: {start_ms}ms > {end_ms}ms."
        )
    return start_ms, end_ms


def parse_srt(text: str) -> tuple[Cue, ...]:
    """Parse SubRip (`.srt`) subtitle content into immutable 1-based `Cue` objects."""
    cleaned = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return ()

    blocks = re.split(r"\n[ \t]*\n+", cleaned)
    cues: list[Cue] = []
    for block_idx, block in enumerate(blocks, start=1):
        lines = [line.rstrip() for line in block.split("\n")]
        if not lines:
            continue

        time_line_idx: int
        if "-->" in lines[0]:
            time_line_idx = 0
        elif len(lines) >= 2 and lines[0].strip().isdigit():
            time_line_idx = 1
        else:
            raise IngestError(
                f"Malformed SRT cue block #{block_idx}: expected index or timestamp line, "
                f"got {lines[0]!r}."
            )

        start_ms, end_ms = _parse_srt_time_line(lines[time_line_idx], block_idx)
        body_lines = lines[time_line_idx + 1 :]
        raw_text = "\n".join(line.strip() for line in body_lines).strip()

        cues.append(
            Cue(
                cue_id=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                raw_text=raw_text,
                stem_kind=StemKind.DIALOGUE,
            )
        )

    return tuple(cues)


def _parse_ass_timestamp(raw: str, line_num: int) -> int:
    match = _ASS_TIME_RE.match(raw)
    if match is None:
        raise IngestError(f"Invalid ASS timestamp on line {line_num}: {raw!r}")

    hours = int(match.group("h"))
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    if minutes >= 60 or seconds >= 60:
        raise IngestError(f"Out-of-range ASS timestamp on line {line_num}: {raw!r}")

    frac = match.group("frac")
    millis = int(frac) * 10 if len(frac) == 2 else int(frac)
    return _hms_to_ms(hours, minutes, seconds, millis)


def _clean_ass_text(raw: str) -> str:
    without_tags = _ASS_OVERRIDE_RE.sub("", raw)
    unescaped = without_tags.replace("\\{", "{").replace("\\}", "}")
    normalized = (
        unescaped.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
    )
    lines = [line.strip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def parse_ass(text: str) -> tuple[Cue, ...]:
    """Parse SubStation Alpha (`.ass`/`.ssa`) `[Events]` into immutable `Cue` objects.

    Dynamically respects the `[Events]` `Format:` column layout, strips `{...}` override blocks,
    maps styles containing `"lyric"` (case-insensitive) to `StemKind.LYRICS`, and captures
    non-empty `Name`/`Actor` values into `speaker_id`.
    """
    cleaned = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = cleaned.split("\n")

    in_events = False
    found_events_section = False
    columns: list[str] | None = None
    cues: list[Cue] = []

    for line_num, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(";"):
            continue

        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip().lower()
            in_events = section == "events"
            if in_events:
                found_events_section = True
            continue

        if not in_events:
            continue

        lower_line = stripped.lower()
        if lower_line.startswith("format:"):
            raw_cols = stripped.split(":", 1)[1]
            columns = [col.strip().lower() for col in raw_cols.split(",") if col.strip()]
            for required in ("start", "end", "text"):
                if required not in columns:
                    raise IngestError(
                        f"ASS [Events] Format line missing required column {required!r} "
                        f"(line {line_num})."
                    )
            continue

        if lower_line.startswith("dialogue:"):
            active_cols = columns if columns is not None else list(_DEFAULT_ASS_FORMAT)
            payload = stripped.split(":", 1)[1].lstrip()
            parts = payload.split(",", maxsplit=len(active_cols) - 1)
            if len(parts) < len(active_cols):
                raise IngestError(
                    f"Malformed ASS Dialogue line {line_num}: expected {len(active_cols)} "
                    f"columns, got {len(parts)}."
                )

            field_map = dict(zip(active_cols, parts, strict=True))
            start_ms = _parse_ass_timestamp(field_map["start"], line_num)
            end_ms = _parse_ass_timestamp(field_map["end"], line_num)
            if end_ms < start_ms:
                raise IngestError(
                    f"Inverted ASS timestamp range on line {line_num}: "
                    f"{start_ms}ms > {end_ms}ms."
                )

            style = field_map.get("style", "").strip()
            stem_kind = StemKind.LYRICS if "lyric" in style.lower() else StemKind.DIALOGUE

            raw_speaker = (field_map.get("name") or field_map.get("actor") or "").strip()
            speaker_id = raw_speaker if raw_speaker else None

            raw_text = _clean_ass_text(field_map["text"])
            if not raw_text:
                continue
            cues.append(
                Cue(
                    cue_id=len(cues) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    raw_text=raw_text,
                    speaker_id=speaker_id,
                    stem_kind=stem_kind,
                )
            )

    if not found_events_section:
        raise IngestError("ASS/SSA file does not contain an [Events] section.")

    return tuple(cues)


def load_subtitles(path: Path) -> tuple[Cue, ...]:
    """Load `.srt`, `.ass`, or `.ssa` subtitle cues directly from disk."""
    if not path.is_file():
        raise IngestError(f"Subtitle file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUBTITLE_EXTENSIONS:
        raise IngestError(
            f"Unsupported subtitle file extension {path.suffix!r} (expected .srt, .ass, or .ssa)."
        )

    try:
        content = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise IngestError(f"Failed to read subtitle file {path}: {exc}") from exc

    if suffix == ".srt":
        return parse_srt(content)
    return parse_ass(content)


def _parse_lyrics_endpoint(raw: str, full_spec: str) -> int:
    match = _LYRICS_TS_RE.match(raw.strip())
    if match is None:
        raise ConfigError(
            f"Invalid --lyrics-range timestamp {raw!r} in {full_spec!r}. "
            "Expected MM:SS-MM:SS or HH:MM:SS-HH:MM:SS (with optional .mmm)."
        )

    raw_h = match.group("h")
    hours = int(raw_h) if raw_h is not None else 0
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    if seconds >= 60 or (raw_h is not None and minutes >= 60):
        raise ConfigError(
            f"Out-of-range --lyrics-range timestamp {raw!r} in {full_spec!r}."
        )
    millis = _frac_to_ms(match.group("ms")) if match.group("ms") is not None else 0
    return _hms_to_ms(hours, minutes, seconds, millis)


def parse_lyrics_range(spec: str) -> tuple[int, int]:
    """Parse a deterministic `--lyrics-range` spec (`MM:SS-MM:SS` or `HH:MM:SS-HH:MM:SS`)."""
    cleaned = spec.strip()
    parts = [part.strip() for part in cleaned.split("-")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ConfigError(
            f"Invalid --lyrics-range specification {spec!r}. "
            "Expected MM:SS-MM:SS or HH:MM:SS-HH:MM:SS."
        )

    start_ms = _parse_lyrics_endpoint(parts[0], spec)
    end_ms = _parse_lyrics_endpoint(parts[1], spec)
    if end_ms <= start_ms:
        raise ConfigError(
            f"Invalid --lyrics-range {spec!r}: end time ({end_ms}ms) must be greater than "
            f"start time ({start_ms}ms)."
        )
    return start_ms, end_ms


def _cue_in_lyrics_range(cue: Cue, start_ms: int, end_ms: int) -> bool:
    if cue.duration_ms == 0:
        return start_ms <= cue.start_ms <= end_ms
    midpoint = (cue.start_ms + cue.end_ms) / 2.0
    if start_ms <= midpoint < end_ms:
        return True
    overlap = min(cue.end_ms, end_ms) - max(cue.start_ms, start_ms)
    return overlap >= cue.duration_ms * 0.5


def tag_lyrics_cues(
    cues: Sequence[Cue],
    lyrics_ranges: Sequence[str | tuple[int, int]],
) -> tuple[Cue, ...]:
    """Deterministically tag immutable cues overlapping any lyrics range as `StemKind.LYRICS`."""
    if not lyrics_ranges:
        return tuple(cues)

    resolved_ranges: list[tuple[int, int]] = []
    for item in lyrics_ranges:
        if isinstance(item, str):
            resolved_ranges.append(parse_lyrics_range(item))
        else:
            r_start, r_end = item
            if r_start < 0 or r_end <= r_start:
                raise ConfigError(
                    f"Invalid numeric lyrics range ({r_start}, {r_end}): "
                    "must satisfy 0 <= start_ms < end_ms."
                )
            resolved_ranges.append((r_start, r_end))

    updated: list[Cue] = []
    for cue in cues:
        if cue.stem_kind == StemKind.LYRICS:
            updated.append(cue)
            continue
        if any(_cue_in_lyrics_range(cue, r_start, r_end) for r_start, r_end in resolved_ranges):
            updated.append(cue.model_copy(update={"stem_kind": StemKind.LYRICS}))
        else:
            updated.append(cue)

    return tuple(updated)
