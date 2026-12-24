"""Advanced SubStation Alpha (`.ass`) subtitle emitter with probed geometry & styling."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from kotosub.config import AssSubtitleConfig, KotosubConfig
from kotosub.languages import TargetLang, resolve_language
from kotosub.models import BilingualOrder, Cue, LyricsMode, MediaInfo, SourceTrackMode, StemKind
from kotosub.output.wrapper import format_ass_wrapped

_STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
    "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
    "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
)
_EVENT_FORMAT = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"


def format_ass_timestamp(ms: int) -> str:
    """Format milliseconds as an ASS timestamp (`H:MM:SS.cc`, centiseconds, clamped >= 0)."""
    clamped = max(0, ms)
    total_cs = clamped // 10
    hours, rem_cs = divmod(total_cs, 360_000)
    minutes, rem_cs = divmod(rem_cs, 6_000)
    seconds, centis = divmod(rem_cs, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def select_ass_font(target: TargetLang | str, ass_config: AssSubtitleConfig) -> str:
    """Select the configured ASS font family for the canonical target language."""
    resolved = resolve_language(target)
    if resolved == TargetLang.ZH_HANS:
        return ass_config.font_zh_hans
    if resolved == TargetLang.ZH_HANT:
        return ass_config.font_zh_hant
    if resolved == TargetLang.ZH_HK:
        return ass_config.font_zh_hk
    if resolved == TargetLang.JA:
        return ass_config.font_ja
    return ass_config.font_en


def resolve_play_res(
    media_info: MediaInfo | None,
    ass_config: AssSubtitleConfig,
) -> tuple[int, int]:
    """Resolve `(PlayResX, PlayResY)` from probed video geometry or fallback config."""
    if (
        ass_config.auto_video_resolution
        and media_info is not None
        and media_info.width is not None
        and media_info.height is not None
    ):
        return (media_info.width, media_info.height)
    return (ass_config.fallback_res_x, ass_config.fallback_res_y)


def _resolve_primary_text(cue: Cue, target_lang: TargetLang, *, is_source_only: bool) -> str:
    if is_source_only or target_lang == TargetLang.JA:
        return cue.source_text
    return cue.translated_text if cue.translated_text is not None else cue.source_text


def _sanitize_ass_field(value: str) -> str:
    """Remove characters that would break single-line CSV fields in ASS headers/events."""
    return value.replace("\r", " ").replace("\n", " ").replace(",", "_").strip()


def _format_style_line(
    *,
    name: str,
    fontname: str,
    fontsize: int,
    primary_colour: str,
    outline: float,
    shadow: float,
    alignment: int,
    margin_l: int,
    margin_r: int,
    margin_v: int,
) -> str:
    outline_str = f"{outline:g}"
    shadow_str = f"{shadow:g}"
    safe_name = _sanitize_ass_field(name)
    safe_fontname = _sanitize_ass_field(fontname)
    return (
        f"Style: {safe_name},{safe_fontname},{fontsize},{primary_colour},&H000000FF,"
        f"&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,{outline_str},{shadow_str},{alignment},"
        f"{margin_l},{margin_r},{margin_v},1"
    )


def _is_bottom_aligned(alignment: int) -> bool:
    return alignment in (1, 2, 3)


def _line_count(ass_text: str) -> int:
    return ass_text.count(r"\N") + 1


def _bilingual_style_margins(
    *,
    alignment: int,
    base_margin_v: int,
    target_size: int,
    source_size: int,
    bilingual_order: BilingualOrder,
) -> tuple[int, int]:
    """Compute non-colliding `(target_margin_v, source_margin_v)` for bilingual pairs.

    - For bottom-aligned styles (`1, 2, 3`), a larger `MarginV` places a line higher
      above the bottom edge.
    - For top/middle-aligned styles (`4..9`), a smaller `MarginV` places a line closer
      to the top edge.
    """
    bottom = _is_bottom_aligned(alignment)
    if bilingual_order == BilingualOrder.TARGET_TOP:
        if bottom:
            return (base_margin_v + round(source_size * 1.25), base_margin_v)
        return (base_margin_v, base_margin_v + round(target_size * 1.25))

    # SOURCE_TOP
    if bottom:
        return (base_margin_v, base_margin_v + round(target_size * 1.25))
    return (base_margin_v + round(source_size * 1.25), base_margin_v)


def _event_margin_overrides(
    *,
    alignment: int,
    base_margin_v: int,
    target_size: int,
    source_size: int,
    target_lines: int,
    source_lines: int,
    bilingual_order: BilingualOrder,
) -> tuple[int, int]:
    """Compute per-event `(target_margin_v, source_margin_v)` overrides for multi-line cues.

    Returns `0` when the style's default `MarginV` is already sufficient (single-line
    anchor), and expands the offset cleanly when the anchor track wraps across multiple lines.
    """
    bottom = _is_bottom_aligned(alignment)
    if bilingual_order == BilingualOrder.TARGET_TOP:
        if bottom:
            # Source sits on bottom; push target higher if source wraps onto >1 line.
            if source_lines > 1:
                return (base_margin_v + round(source_size * 1.25 * source_lines), 0)
            return (0, 0)
        # Target sits on top; push source lower if target wraps onto >1 line.
        if target_lines > 1:
            return (0, base_margin_v + round(target_size * 1.25 * target_lines))
        return (0, 0)

    # SOURCE_TOP
    if bottom:
        # Target sits on bottom; push source higher if target wraps onto >1 line.
        if target_lines > 1:
            return (0, base_margin_v + round(target_size * 1.25 * target_lines))
        return (0, 0)
    # Source sits on top; push target lower if source wraps onto >1 line.
    if source_lines > 1:
        return (base_margin_v + round(source_size * 1.25 * source_lines), 0)
    return (0, 0)


def render_ass(
    cues: Sequence[Cue],
    *,
    target: TargetLang | str,
    ass_config: AssSubtitleConfig,
    media_info: MediaInfo | None = None,
    source_track: SourceTrackMode = SourceTrackMode.OFF,
    bilingual_order: BilingualOrder = BilingualOrder.TARGET_TOP,
    title: str = "kotosub",
    is_source_only: bool = False,
) -> str:
    """Render subtitle cues into a valid ASS v4.00+ document."""
    target_lang = resolve_language(target)
    effective_lang = TargetLang.JA if is_source_only else target_lang
    bilingual = (
        not is_source_only
        and source_track == SourceTrackMode.BILINGUAL
        and target_lang != TargetLang.JA
    )

    play_res_x, play_res_y = resolve_play_res(media_info, ass_config)
    margin_h = max(20, round(play_res_x * 0.04))
    base_margin_v = max(20, round(play_res_y * 0.04))

    primary_font = select_ass_font(effective_lang, ass_config)
    dialogue_size = ass_config.dialogue_size
    lyrics_size = ass_config.lyrics_size
    dialogue_ja_size = max(1, round(dialogue_size * ass_config.source_scale))
    lyrics_ja_size = max(1, round(lyrics_size * ass_config.source_scale))

    if bilingual:
        dialogue_margin_v, dialogue_ja_margin_v = _bilingual_style_margins(
            alignment=ass_config.dialogue_alignment,
            base_margin_v=base_margin_v,
            target_size=dialogue_size,
            source_size=dialogue_ja_size,
            bilingual_order=bilingual_order,
        )
        lyrics_margin_v, lyrics_ja_margin_v = _bilingual_style_margins(
            alignment=ass_config.lyrics_alignment,
            base_margin_v=base_margin_v,
            target_size=lyrics_size,
            source_size=lyrics_ja_size,
            bilingual_order=bilingual_order,
        )
    else:
        dialogue_margin_v = base_margin_v
        lyrics_margin_v = base_margin_v
        dialogue_ja_margin_v = base_margin_v
        lyrics_ja_margin_v = base_margin_v

    clean_title = title.replace("\r", " ").replace("\n", " ").strip() or "kotosub"
    lines: list[str] = [
        "[Script Info]",
        "; Script generated by kotosub",
        f"Title: {clean_title}",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "",
        "[V4+ Styles]",
        _STYLE_FORMAT,
        _format_style_line(
            name="Dialogue",
            fontname=primary_font,
            fontsize=dialogue_size,
            primary_colour="&H00FFFFFF",
            outline=2.0,
            shadow=1.0,
            alignment=ass_config.dialogue_alignment,
            margin_l=margin_h,
            margin_r=margin_h,
            margin_v=dialogue_margin_v,
        ),
        _format_style_line(
            name="Lyrics",
            fontname=primary_font,
            fontsize=lyrics_size,
            primary_colour="&H00F0F8FF",
            outline=2.0,
            shadow=1.0,
            alignment=ass_config.lyrics_alignment,
            margin_l=margin_h,
            margin_r=margin_h,
            margin_v=lyrics_margin_v,
        ),
    ]

    if bilingual:
        lines.append(
            _format_style_line(
                name="Dialogue_JA",
                fontname=ass_config.font_ja,
                fontsize=dialogue_ja_size,
                primary_colour="&H00E0E0E0",
                outline=1.5,
                shadow=1.0,
                alignment=ass_config.dialogue_alignment,
                margin_l=margin_h,
                margin_r=margin_h,
                margin_v=dialogue_ja_margin_v,
            )
        )
        lines.append(
            _format_style_line(
                name="Lyrics_JA",
                fontname=ass_config.font_ja,
                fontsize=lyrics_ja_size,
                primary_colour="&H00DCE8F0",
                outline=1.5,
                shadow=1.0,
                alignment=ass_config.lyrics_alignment,
                margin_l=margin_h,
                margin_r=margin_h,
                margin_v=lyrics_ja_margin_v,
            )
        )

    lines.extend(["", "[Events]", _EVENT_FORMAT])

    for cue in cues:
        start_ts = format_ass_timestamp(cue.start_ms)
        end_ts = format_ass_timestamp(cue.end_ms)
        actor = _sanitize_ass_field(cue.speaker_id) if cue.speaker_id else ""
        is_lyrics = cue.stem_kind == StemKind.LYRICS
        style_name = "Lyrics" if is_lyrics else "Dialogue"

        primary_raw = _resolve_primary_text(cue, target_lang, is_source_only=is_source_only)
        primary_formatted = format_ass_wrapped(primary_raw, ass_config.max_line_visual_width)

        if not bilingual:
            lines.append(
                f"Dialogue: 0,{start_ts},{end_ts},{style_name},{actor},0,0,0,,{primary_formatted}"
            )
            continue

        source_style_name = "Lyrics_JA" if is_lyrics else "Dialogue_JA"
        source_formatted = format_ass_wrapped(cue.source_text, ass_config.max_line_visual_width)

        alignment = ass_config.lyrics_alignment if is_lyrics else ass_config.dialogue_alignment
        target_size = lyrics_size if is_lyrics else dialogue_size
        source_size = lyrics_ja_size if is_lyrics else dialogue_ja_size

        target_mv_override, source_mv_override = _event_margin_overrides(
            alignment=alignment,
            base_margin_v=base_margin_v,
            target_size=target_size,
            source_size=source_size,
            target_lines=_line_count(primary_formatted),
            source_lines=_line_count(source_formatted),
            bilingual_order=bilingual_order,
        )

        target_event = (
            f"Dialogue: 0,{start_ts},{end_ts},{style_name},{actor},0,0,"
            f"{target_mv_override},,{primary_formatted}"
        )
        source_event = (
            f"Dialogue: 0,{start_ts},{end_ts},{source_style_name},{actor},0,0,"
            f"{source_mv_override},,{source_formatted}"
        )

        if bilingual_order == BilingualOrder.TARGET_TOP:
            lines.append(target_event)
            lines.append(source_event)
        else:
            lines.append(source_event)
            lines.append(target_event)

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
        return out_dir / f"{stem}.{lang_tag}.ass"
    return out_dir / f"{stem}.{lang_tag}.{track_suffix}.ass"


def write_ass_outputs(
    cues: Sequence[Cue],
    out_dir: Path,
    *,
    stem: str,
    config: KotosubConfig,
    media_info: MediaInfo | None = None,
) -> tuple[Path, ...]:
    """Write `.ass` output file(s) honoring target language, lyrics mode, and source track."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_lang = config.defaults.target_lang
    lyrics_mode = config.defaults.lyrics_mode
    source_track = config.defaults.source_track
    bilingual_order = config.defaults.bilingual_order
    ass_config = config.subtitles.ass

    partitions = _partition_cues(cues, lyrics_mode)
    primary_source_mode = (
        SourceTrackMode.BILINGUAL
        if source_track == SourceTrackMode.BILINGUAL
        else SourceTrackMode.OFF
    )

    written: list[Path] = []
    for track_suffix, track_cues in partitions:
        path = _build_output_path(out_dir, stem, target_lang.value, track_suffix)
        content = render_ass(
            track_cues,
            target=target_lang,
            ass_config=ass_config,
            media_info=media_info,
            source_track=primary_source_mode,
            bilingual_order=bilingual_order,
            title=stem,
            is_source_only=False,
        )
        path.write_text(content, encoding="utf-8", newline="\n")
        written.append(path)

    if source_track == SourceTrackMode.SEPARATE and target_lang != TargetLang.JA:
        for track_suffix, track_cues in partitions:
            ja_path = _build_output_path(out_dir, stem, TargetLang.JA.value, track_suffix)
            ja_content = render_ass(
                track_cues,
                target=TargetLang.JA,
                ass_config=ass_config,
                media_info=media_info,
                source_track=SourceTrackMode.OFF,
                bilingual_order=bilingual_order,
                title=stem,
                is_source_only=True,
            )
            ja_path.write_text(ja_content, encoding="utf-8", newline="\n")
            written.append(ja_path)

    return tuple(written)
