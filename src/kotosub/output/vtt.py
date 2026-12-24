"""WebVTT (`.vtt`) subtitle emitter supporting combined, lyrics-split, and bilingual tracks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from kotosub.config import KotosubConfig
from kotosub.languages import TargetLang, resolve_language
from kotosub.models import BilingualOrder, Cue, LyricsMode, SourceTrackMode, StemKind
from kotosub.output.wrapper import wrap_text


def format_vtt_timestamp(ms: int) -> str:
    """Format milliseconds as a WebVTT timestamp (`HH:MM:SS.mmm`)."""
    clamped = max(0, ms)
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _resolve_primary_text(cue: Cue, target_lang: TargetLang, *, is_source_only: bool) -> str:
    if is_source_only or target_lang == TargetLang.JA:
        return cue.source_text
    return cue.translated_text if cue.translated_text is not None else cue.source_text


def _sanitize_cue_body(text: str) -> str:
    """Avoid blank/whitespace-only lines and escape literal `-->` inside WebVTT cue bodies."""
    lines = [
        line.replace("-->", "--&gt;")
        for line in text.split("\n")
        if line.strip() != ""
    ]
    return "\n".join(lines) if lines else ""


def render_vtt(
    cues: Sequence[Cue],
    *,
    target: TargetLang | str,
    source_track: SourceTrackMode = SourceTrackMode.OFF,
    bilingual_order: BilingualOrder = BilingualOrder.TARGET_TOP,
    max_line_visual_width: int = 42,
    is_source_only: bool = False,
) -> str:
    """Render subtitle cues into a deterministic UTF-8 WebVTT document."""
    target_lang = resolve_language(target)
    bilingual = (
        not is_source_only
        and source_track == SourceTrackMode.BILINGUAL
        and target_lang != TargetLang.JA
    )

    blocks: list[str] = []
    for cue in cues:
        start_ts = format_vtt_timestamp(cue.start_ms)
        end_ts = format_vtt_timestamp(cue.end_ms)

        primary = _resolve_primary_text(cue, target_lang, is_source_only=is_source_only)
        primary_wrapped = _sanitize_cue_body(
            wrap_text(primary, max_line_visual_width, newline="\n")
        )

        if bilingual:
            source_wrapped = _sanitize_cue_body(
                wrap_text(cue.source_text, max_line_visual_width, newline="\n")
            )
            if bilingual_order == BilingualOrder.TARGET_TOP:
                body = f"{primary_wrapped}\n{source_wrapped}"
            else:
                body = f"{source_wrapped}\n{primary_wrapped}"
        else:
            body = primary_wrapped

        blocks.append(f"{start_ts} --> {end_ts}\n{body}")

    if not blocks:
        return "WEBVTT\n\n"
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"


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
        return out_dir / f"{stem}.{lang_tag}.vtt"
    return out_dir / f"{stem}.{lang_tag}.{track_suffix}.vtt"


def write_vtt_outputs(
    cues: Sequence[Cue],
    out_dir: Path,
    *,
    stem: str,
    config: KotosubConfig,
) -> tuple[Path, ...]:
    """Write `.vtt` output file(s) honoring target language, lyrics mode, and source track."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_lang = config.defaults.target_lang
    lyrics_mode = config.defaults.lyrics_mode
    source_track = config.defaults.source_track
    bilingual_order = config.defaults.bilingual_order
    max_width = config.subtitles.ass.max_line_visual_width

    partitions = _partition_cues(cues, lyrics_mode)
    primary_source_mode = (
        SourceTrackMode.BILINGUAL
        if source_track == SourceTrackMode.BILINGUAL
        else SourceTrackMode.OFF
    )

    written: list[Path] = []
    for track_suffix, track_cues in partitions:
        path = _build_output_path(out_dir, stem, target_lang.value, track_suffix)
        content = render_vtt(
            track_cues,
            target=target_lang,
            source_track=primary_source_mode,
            bilingual_order=bilingual_order,
            max_line_visual_width=max_width,
            is_source_only=False,
        )
        path.write_text(content, encoding="utf-8", newline="\n")
        written.append(path)

    if source_track == SourceTrackMode.SEPARATE and target_lang != TargetLang.JA:
        for track_suffix, track_cues in partitions:
            ja_path = _build_output_path(out_dir, stem, TargetLang.JA.value, track_suffix)
            ja_content = render_vtt(
                track_cues,
                target=TargetLang.JA,
                source_track=SourceTrackMode.OFF,
                bilingual_order=bilingual_order,
                max_line_visual_width=max_width,
                is_source_only=True,
            )
            ja_path.write_text(ja_content, encoding="utf-8", newline="\n")
            written.append(ja_path)

    return tuple(written)
