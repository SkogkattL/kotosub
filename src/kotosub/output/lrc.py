"""Synchronized lyrics (`.lrc`) emitter for ASMR & audio players."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from kotosub.config import KotosubConfig
from kotosub.languages import TargetLang, resolve_language
from kotosub.models import (
    BilingualOrder,
    Cue,
    LrcBilingualStyle,
    LyricsMode,
    SourceTrackMode,
    StemKind,
)


def format_lrc_timestamp(ms: int) -> str:
    """Format milliseconds as an LRC timestamp (`[MM:SS.xx]`, supports >=100 minutes)."""
    clamped = max(0, ms)
    total_cs = clamped // 10
    minutes, rem_cs = divmod(total_cs, 6_000)
    seconds, centis = divmod(rem_cs, 100)
    return f"[{minutes:02d}:{seconds:02d}.{centis:02d}]"


def _normalize_lrc_text(text: str) -> str:
    """Normalize text to a clean single line for LRC players."""
    return " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split())


def _sanitize_lrc_tag_value(text: str) -> str:
    """Sanitize metadata tag text so `[` and `]` cannot create malformed nested tags."""
    return _normalize_lrc_text(text.replace("[", "(").replace("]", ")"))


def _resolve_primary_text(cue: Cue, target_lang: TargetLang, *, is_source_only: bool) -> str:
    if is_source_only or target_lang == TargetLang.JA:
        return cue.source_text
    return cue.translated_text if cue.translated_text is not None else cue.source_text


def render_lrc(
    cues: Sequence[Cue],
    *,
    target: TargetLang | str,
    source_track: SourceTrackMode = SourceTrackMode.OFF,
    bilingual_order: BilingualOrder = BilingualOrder.TARGET_TOP,
    lrc_bilingual_style: LrcBilingualStyle = LrcBilingualStyle.SAME_TIMESTAMP,
    is_source_only: bool = False,
    title: str | None = None,
) -> str:
    """Render subtitle cues into a deterministic UTF-8 LRC document."""
    target_lang = resolve_language(target)
    bilingual = (
        not is_source_only
        and source_track == SourceTrackMode.BILINGUAL
        and target_lang != TargetLang.JA
    )

    lines: list[str] = []
    if title is not None:
        clean_title = _sanitize_lrc_tag_value(title)
        if clean_title:
            lines.append(f"[ti:{clean_title}]")

    for cue in cues:
        ts = format_lrc_timestamp(cue.start_ms)
        primary = _normalize_lrc_text(
            _resolve_primary_text(cue, target_lang, is_source_only=is_source_only)
        )

        if not bilingual:
            lines.append(f"{ts} {primary}" if primary else ts)
            continue

        source = _normalize_lrc_text(cue.source_text)
        if bilingual_order == BilingualOrder.TARGET_TOP:
            first, second = primary, source
        else:
            first, second = source, primary

        if lrc_bilingual_style == LrcBilingualStyle.SAME_TIMESTAMP:
            lines.append(f"{ts} {first}" if first else ts)
            lines.append(f"{ts} {second}" if second else ts)
        else:
            if first and second:
                lines.append(f"{ts} {first} / {second}")
            elif first or second:
                lines.append(f"{ts} {first or second}")
            else:
                lines.append(ts)

    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def _partition_cues(
    cues: Sequence[Cue],
    lyrics_mode: LyricsMode,
) -> tuple[tuple[str | None, tuple[Cue, ...]], ...]:
    if lyrics_mode == LyricsMode.COMBINED:
        return ((None, tuple(cues)),)

    dialogue_cues = tuple(cue for cue in cues if cue.stem_kind != StemKind.LYRICS)
    if lyrics_mode == LyricsMode.OFF:
        return ((None, dialogue_cues),)

    lyrics_cues = tuple(cue for cue in cues if cue.stem_kind == StemKind.LYRICS)
    tracks: list[tuple[str | None, tuple[Cue, ...]]] = []
    if dialogue_cues or not lyrics_cues:
        tracks.append(("dialogue", dialogue_cues))
    if lyrics_cues:
        tracks.append(("lyrics", lyrics_cues))
    return tuple(tracks)


def _build_output_path(out_dir: Path, stem: str, lang_tag: str, track_suffix: str | None) -> Path:
    if track_suffix is None:
        return out_dir / f"{stem}.{lang_tag}.lrc"
    return out_dir / f"{stem}.{lang_tag}.{track_suffix}.lrc"


def write_lrc_outputs(
    cues: Sequence[Cue],
    out_dir: Path,
    *,
    stem: str,
    config: KotosubConfig,
) -> tuple[Path, ...]:
    """Write `.lrc` output file(s) honoring ASMR bilingual style, lyrics mode, and source track."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_lang = config.defaults.target_lang
    lyrics_mode = config.defaults.lyrics_mode
    source_track = config.defaults.source_track
    bilingual_order = config.defaults.bilingual_order
    lrc_style = config.asmr.lrc_bilingual_style

    partitions = _partition_cues(cues, lyrics_mode)
    primary_source_mode = (
        SourceTrackMode.BILINGUAL
        if source_track == SourceTrackMode.BILINGUAL
        else SourceTrackMode.OFF
    )

    written: list[Path] = []
    for track_suffix, track_cues in partitions:
        path = _build_output_path(out_dir, stem, target_lang.value, track_suffix)
        content = render_lrc(
            track_cues,
            target=target_lang,
            source_track=primary_source_mode,
            bilingual_order=bilingual_order,
            lrc_bilingual_style=lrc_style,
            is_source_only=False,
            title=stem,
        )
        path.write_text(content, encoding="utf-8", newline="\n")
        written.append(path)

    if source_track == SourceTrackMode.SEPARATE and target_lang != TargetLang.JA:
        for track_suffix, track_cues in partitions:
            ja_path = _build_output_path(out_dir, stem, TargetLang.JA.value, track_suffix)
            ja_content = render_lrc(
                track_cues,
                target=TargetLang.JA,
                source_track=SourceTrackMode.OFF,
                bilingual_order=bilingual_order,
                lrc_bilingual_style=lrc_style,
                is_source_only=True,
                title=stem,
            )
            ja_path.write_text(ja_content, encoding="utf-8", newline="\n")
            written.append(ja_path)

    return tuple(written)
