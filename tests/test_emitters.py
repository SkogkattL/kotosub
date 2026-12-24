"""Offline unit tests for visual wrapper, subtitle emitters (SRT/ASS/LRC/VTT), and reports."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kotosub.config import AssSubtitleConfig, CliOverrides, KotosubConfig, load_config
from kotosub.languages import TargetLang
from kotosub.models import (
    BatchRunReport,
    BilingualOrder,
    BindingEntry,
    CheckStatus,
    Cue,
    ExitCode,
    FlagCode,
    FlagSeverity,
    LrcBilingualStyle,
    LyricsMode,
    MediaInfo,
    MergedBindings,
    OperatingMode,
    PreflightMode,
    RunReport,
    RunStatus,
    SmokeTestCheck,
    SmokeTestReport,
    SourceTrackMode,
    StemKind,
    VerificationFlag,
)
from kotosub.output.ass import (
    format_ass_timestamp,
    render_ass,
    resolve_play_res,
    select_ass_font,
    write_ass_outputs,
)
from kotosub.output.lrc import format_lrc_timestamp, render_lrc, write_lrc_outputs
from kotosub.output.report import (
    aggregate_batch_report,
    build_run_report,
    render_batch_report_json,
    render_run_report_json,
    write_batch_report,
    write_run_report,
)
from kotosub.output.srt import format_srt_timestamp, render_srt, write_srt_outputs
from kotosub.output.vtt import format_vtt_timestamp, render_vtt, write_vtt_outputs
from kotosub.output.wrapper import (
    char_visual_width,
    escape_ass_text,
    format_ass_wrapped,
    visual_width,
    wrap_text,
)


def _sample_cues() -> tuple[Cue, ...]:
    """Deterministic mixed dialogue + lyrics fixture with normalized Japanese & translations."""
    return (
        Cue(
            cue_id=0,
            start_ms=1_250,
            end_ms=3_800,
            raw_text="星野ひかり、おはよう！",
            normalized_text="星野光、おはよう！",
            translated_text="星野光，早上好！",
            confidence=0.95,
            speaker_id="Ren",
            stem_kind=StemKind.DIALOGUE,
        ),
        Cue(
            cue_id=1,
            start_ms=4_500,
            end_ms=8_120,
            raw_text="今日は学園祭の準備をしよう。",
            normalized_text="今日は学園祭の準備をしよう。",
            translated_text="今天一起准备学园祭吧。",
            confidence=0.91,
            speaker_id="Hikari",
            stem_kind=StemKind.DIALOGUE,
        ),
        Cue(
            cue_id=2,
            start_ms=10_000,
            end_ms=15_500,
            raw_text="空へ羽ばたく光のように",
            normalized_text="空へ羽ばたく光のように",
            translated_text="宛如向天空展翅的光芒",
            confidence=0.88,
            stem_kind=StemKind.LYRICS,
        ),
    )


def _dialogue_only_cues() -> tuple[Cue, ...]:
    return tuple(cue for cue in _sample_cues() if cue.stem_kind != StemKind.LYRICS)


def _make_config(
    *,
    target_lang: TargetLang = TargetLang.ZH_HANS,
    lyrics_mode: LyricsMode = LyricsMode.COMBINED,
    source_track: SourceTrackMode = SourceTrackMode.OFF,
    bilingual_order: BilingualOrder = BilingualOrder.TARGET_TOP,
    mode: OperatingMode = OperatingMode.VIDEO,
    lrc_bilingual_style: LrcBilingualStyle = LrcBilingualStyle.SAME_TIMESTAMP,
    max_line_visual_width: int = 42,
) -> KotosubConfig:
    base = load_config(
        discover=False,
        env={},
        cli_overrides=CliOverrides(
            mode=mode,
            target_lang=target_lang,
            lyrics_mode=lyrics_mode,
            source_track=source_track,
            bilingual_order=bilingual_order,
        ),
    )
    return base.model_copy(
        update={
            "asmr": base.asmr.model_copy(update={"lrc_bilingual_style": lrc_bilingual_style}),
            "subtitles": base.subtitles.model_copy(
                update={
                    "ass": base.subtitles.ass.model_copy(
                        update={"max_line_visual_width": max_line_visual_width}
                    )
                }
            ),
        }
    )


# ---------------------------------------------------------------------------
# 1. Visual wrapper & ASS escaping tests
# ---------------------------------------------------------------------------


class TestWrapper:
    def test_char_and_line_visual_width(self) -> None:
        assert char_visual_width("A") == 1
        assert char_visual_width(" ") == 1
        assert char_visual_width("ｱ") == 1  # Halfwidth katakana
        assert char_visual_width("漢") == 2
        assert char_visual_width("あ") == 2
        assert char_visual_width("。") == 2
        assert char_visual_width("Ａ") == 2  # Fullwidth Latin
        assert char_visual_width("\u0301") == 0  # Combining acute accent

        assert visual_width("Hello") == 5
        assert visual_width("日本語") == 6
        assert visual_width("Hello日本語!") == 12
        assert visual_width("cafe\u0301") == 4

        with pytest.raises(ValueError, match="single character"):
            char_visual_width("ab")

    def test_latin_word_wrapping_and_hard_break(self) -> None:
        wrapped = wrap_text("Hello world this is a subtitle line", 12)
        lines = wrapped.split("\n")
        assert lines == ["Hello world", "this is a", "subtitle", "line"]
        assert all(visual_width(line) <= 12 for line in lines)

        # Single overlong token falls back to hard break
        hard = wrap_text("Hi supercalifragilistic", 10)
        assert hard.split("\n") == ["Hi", "supercalif", "ragilistic"]

        # Explicit paragraph breaks preserved
        para = wrap_text("Line one\r\nLine two\rLine three", 40)
        assert para == "Line one\nLine two\nLine three"

        with pytest.raises(ValueError, match="max_visual_width"):
            wrap_text("abc", 0)

    def test_cjk_wrapping_and_kinsoku(self) -> None:
        # "今日は晴れ" has width 10; next char is "。" (kinsoku no-start).
        # Kinsoku pulls "れ" onto line 2 so line 2 starts with "れ。", not "。".
        text = "今日は晴れ。明日も晴れ。"
        wrapped = wrap_text(text, 10)
        lines = wrapped.split("\n")
        assert lines == ["今日は晴", "れ。明日も", "晴れ。"]
        assert all(visual_width(line) <= 10 for line in lines)
        for line in lines[1:]:
            assert line[0] not in "。、！？」』），．：；"

        # Multiple punctuation types checked
        quoted = "「今日は本当に楽しかったね！」と言った。"
        q_lines = wrap_text(quoted, 12).split("\n")
        assert all(visual_width(line) <= 12 for line in q_lines)
        for line in q_lines[1:]:
            assert line[0] not in "。、！？」』），．：；"

        # Graceful termination even when max_visual_width is too narrow for kinsoku pull
        tiny = wrap_text("あい。", 2)
        assert tiny == "あ\nい\n。"

    def test_mixed_cjk_latin_wrapping(self) -> None:
        text = "今日はTokyo Towerに行く。"
        lines = wrap_text(text, 12).split("\n")
        assert lines == ["今日はTokyo", "Towerに行く", "。"] or all(
            visual_width(line) <= 12 for line in lines
        )
        # Ensure "Tokyo" and "Tower" are not split mid-word
        assert "Tokyo" in lines[0]
        assert "Tower" in "".join(lines)
        assert all(visual_width(line) <= 12 for line in lines)

    def test_ass_escape_and_wrap_composition(self) -> None:
        raw = "Hello {\\an8}world\r\nSecond {tag} line"
        escaped = escape_ass_text(raw)
        assert escaped == r"Hello \{\an8\}world" + "\n" + r"Second \{tag\} line"

        # Explicit newline conversion mode
        assert escape_ass_text("A\r\nB {x}", convert_newlines=True) == r"A\NB \{x\}"

        # Escaping already-wrapped text does NOT corrupt \N
        pre_wrapped = wrap_text("Hello {world} again", 12, newline=r"\N")
        post_escaped = escape_ass_text(pre_wrapped)
        assert r"\N" in post_escaped
        assert r"\{world\}" in post_escaped
        assert re.search(r"(?<!\\)[{}]", post_escaped) is None

        # format_ass_wrapped escapes then wraps with \N without splitting \{ or \}
        cjk_braces = "あいう{え}おかき"
        formatted = format_ass_wrapped(cjk_braces, 7)
        assert r"\N" in formatted
        assert r"\{" in formatted
        assert r"\}" in formatted
        # Verify no unescaped { or } exists anywhere across split lines
        for line in formatted.split(r"\N"):
            assert re.search(r"(?<!\\)[{}]", line) is None
            assert visual_width(line) <= 7

        # Hard-breaking an overlong Latin token with braces keeps \{ and \} intact
        overlong = format_ass_wrapped("abcdefgh{ijklm}nopq", 10)
        for line in overlong.split(r"\N"):
            assert re.search(r"(?<!\\)[{}]", line) is None
            assert not line.endswith("\\")
            assert visual_width(line) <= 10


# ---------------------------------------------------------------------------
# 2. SRT emitter tests
# ---------------------------------------------------------------------------


class TestSrtEmitter:
    def test_format_srt_timestamp(self) -> None:
        assert format_srt_timestamp(-100) == "00:00:00,000"
        assert format_srt_timestamp(0) == "00:00:00,000"
        assert format_srt_timestamp(1_250) == "00:00:01,250"
        assert format_srt_timestamp(3_661_005) == "01:01:01,005"

    def test_render_srt_single_bilingual_and_ja(self) -> None:
        cues = _sample_cues()

        single = render_srt(cues, target=TargetLang.ZH_HANS)
        assert "1\n00:00:01,250 --> 00:00:03,800\n星野光，早上好！\n" in single
        assert "3\n00:00:10,000 --> 00:00:15,500\n宛如向天空展翅的光芒\n" in single

        # Bilingual target_top vs source_top (uses normalized Japanese, not raw ASR alias)
        bi_top = render_srt(
            cues[:1],
            target="zh-Hans",
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.TARGET_TOP,
        )
        assert bi_top == "1\n00:00:01,250 --> 00:00:03,800\n星野光，早上好！\n星野光、おはよう！\n"

        bi_src = render_srt(
            cues[:1],
            target="zh-Hans",
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.SOURCE_TOP,
        )
        assert bi_src == "1\n00:00:01,250 --> 00:00:03,800\n星野光、おはよう！\n星野光，早上好！\n"

        # Standalone -t ja avoids duplicating Japanese even if source_track=bilingual
        ja_only = render_srt(
            cues[:1],
            target=TargetLang.JA,
            source_track=SourceTrackMode.BILINGUAL,
        )
        assert ja_only == "1\n00:00:01,250 --> 00:00:03,800\n星野光、おはよう！\n"

    def test_srt_strips_whitespace_only_lines_in_cue_body(self) -> None:
        cue = Cue(
            cue_id=0,
            start_ms=0,
            end_ms=2_000,
            raw_text="Line 1\n   \n\t \nLine 2",
            translated_text="Line 1\n   \n\t \nLine 2",
        )
        rendered = render_srt([cue], target=TargetLang.EN)
        assert rendered == "1\n00:00:00,000 --> 00:00:02,000\nLine 1\nLine 2\n"

    def test_write_srt_lyrics_modes_and_separate_source_track(self, tmp_path: Path) -> None:
        cues = _sample_cues()

        # Combined + separate Japanese track -> identical locked timestamps
        cfg_sep = _make_config(
            lyrics_mode=LyricsMode.COMBINED,
            source_track=SourceTrackMode.SEPARATE,
        )
        paths = write_srt_outputs(cues, tmp_path / "comb", stem="ep04", config=cfg_sep)
        assert [p.name for p in paths] == ["ep04.zh-Hans.srt", "ep04.ja.srt"]
        ts_pat = r"\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}"
        zh_ts = re.findall(ts_pat, paths[0].read_text("utf-8"))
        ja_ts = re.findall(ts_pat, paths[1].read_text("utf-8"))
        assert zh_ts == ja_ts
        assert len(zh_ts) == 3
        assert "星野光、おはよう！" in paths[1].read_text("utf-8")

        # Separate lyrics + separate source track -> 4 files
        cfg_lyrics_sep = _make_config(
            lyrics_mode=LyricsMode.SEPARATE,
            source_track=SourceTrackMode.SEPARATE,
        )
        paths_lsep = write_srt_outputs(cues, tmp_path / "lsep", stem="ep04", config=cfg_lyrics_sep)
        assert [p.name for p in paths_lsep] == [
            "ep04.zh-Hans.dialogue.srt",
            "ep04.zh-Hans.lyrics.srt",
            "ep04.ja.dialogue.srt",
            "ep04.ja.lyrics.srt",
        ]
        assert "学园祭" in paths_lsep[0].read_text("utf-8")
        assert "展翅" not in paths_lsep[0].read_text("utf-8")
        assert "展翅" in paths_lsep[1].read_text("utf-8")

        # Separate lyrics with ZERO lyrics cues -> emits dialogue cleanly without empty lyrics file
        paths_no_lyrics = write_srt_outputs(
            _dialogue_only_cues(),
            tmp_path / "nolyrics",
            stem="ep04",
            config=_make_config(lyrics_mode=LyricsMode.SEPARATE),
        )
        assert [p.name for p in paths_no_lyrics] == ["ep04.zh-Hans.dialogue.srt"]

        # Lyrics OFF filters out lyrics completely
        paths_off = write_srt_outputs(
            cues,
            tmp_path / "off",
            stem="ep04",
            config=_make_config(lyrics_mode=LyricsMode.OFF),
        )
        assert [p.name for p in paths_off] == ["ep04.zh-Hans.srt"]
        off_text = paths_off[0].read_text("utf-8")
        assert "展翅" not in off_text
        assert "早上好" in off_text

        # Target JA with source_track=SEPARATE does NOT emit duplicate .ja.srt
        paths_ja = write_srt_outputs(
            cues,
            tmp_path / "ja",
            stem="ep04",
            config=_make_config(target_lang=TargetLang.JA, source_track=SourceTrackMode.SEPARATE),
        )
        assert [p.name for p in paths_ja] == ["ep04.ja.srt"]


# ---------------------------------------------------------------------------
# 3. ASS emitter tests
# ---------------------------------------------------------------------------


class TestAssEmitter:
    def test_format_ass_timestamp(self) -> None:
        assert format_ass_timestamp(-50) == "0:00:00.00"
        assert format_ass_timestamp(0) == "0:00:00.00"
        assert format_ass_timestamp(1_250) == "0:00:01.25"
        assert format_ass_timestamp(3_661_999) == "1:01:01.99"

    def test_select_ass_font_all_five_targets(self) -> None:
        cfg = AssSubtitleConfig()
        assert select_ass_font(TargetLang.ZH_HANS, cfg) == "Noto Sans CJK SC"
        assert select_ass_font("cn", cfg) == "Noto Sans CJK SC"
        assert select_ass_font(TargetLang.ZH_HANT, cfg) == "Noto Sans CJK TC"
        assert select_ass_font("tw", cfg) == "Noto Sans CJK TC"
        assert select_ass_font(TargetLang.ZH_HK, cfg) == "Noto Sans CJK HK"
        assert select_ass_font("hk", cfg) == "Noto Sans CJK HK"
        assert select_ass_font(TargetLang.JA, cfg) == "Noto Sans CJK JP"
        assert select_ass_font("jp", cfg) == "Noto Sans CJK JP"
        assert select_ass_font(TargetLang.EN, cfg) == "Noto Sans"

    def test_resolve_play_res_video_geometry_and_fallback(self) -> None:
        cfg = AssSubtitleConfig()
        landscape = MediaInfo(path="ep.mp4", has_video=True, width=1920, height=1080)
        vertical = MediaInfo(path="short.mp4", has_video=True, width=1080, height=1920)
        audio_only = MediaInfo(path="track.flac", has_video=False)

        assert resolve_play_res(landscape, cfg) == (1920, 1080)
        assert resolve_play_res(vertical, cfg) == (1080, 1920)
        assert resolve_play_res(audio_only, cfg) == (1920, 1080)
        assert resolve_play_res(None, cfg) == (1920, 1080)

        fixed_cfg = AssSubtitleConfig(
            auto_video_resolution=False,
            fallback_res_x=1280,
            fallback_res_y=720,
        )
        assert resolve_play_res(vertical, fixed_cfg) == (1280, 720)

    def test_render_ass_headers_styles_escaping_and_wrapping(self) -> None:
        ass_cfg = AssSubtitleConfig(max_line_visual_width=14)
        vertical = MediaInfo(path="vertical.mp4", has_video=True, width=1080, height=1920)
        cue = Cue(
            cue_id=0,
            start_ms=1_000,
            end_ms=4_000,
            raw_text="これは{テスト}です。",
            translated_text="这是{测试}字幕内容很长需要换行。",
            speaker_id="Speaker,1",
            stem_kind=StemKind.DIALOGUE,
        )
        lyrics_cue = Cue(
            cue_id=1,
            start_ms=5_000,
            end_ms=9_000,
            raw_text="ラララ",
            translated_text="啦啦啦",
            stem_kind=StemKind.LYRICS,
        )

        output = render_ass(
            [cue, lyrics_cue],
            target=TargetLang.ZH_HANT,
            ass_config=ass_cfg,
            media_info=vertical,
            title="Vertical Clip",
        )

        assert "ScriptType: v4.00+" in output
        assert "WrapStyle: 2" in output
        assert "ScaledBorderAndShadow: yes" in output
        assert "PlayResX: 1080" in output
        assert "PlayResY: 1920" in output
        assert "Style: Dialogue,Noto Sans CJK TC,54," in output
        assert "Style: Lyrics,Noto Sans CJK TC,44," in output
        assert "Dialogue_JA" not in output
        assert "Lyrics_JA" not in output

        event_lines = [line for line in output.splitlines() if line.startswith("Dialogue:")]
        assert len(event_lines) == 2
        assert ",Dialogue,Speaker_1,0,0,0,," in event_lines[0]
        assert r"\{测试\}" in event_lines[0]
        assert r"\N" in event_lines[0]
        assert ",Lyrics,,0,0,0,,啦啦啦" in event_lines[1]

    def test_render_ass_bilingual_styles_margins_and_order(self) -> None:
        ass_cfg = AssSubtitleConfig(dialogue_size=54, lyrics_size=44, source_scale=0.78)
        cues = _sample_cues()

        expected_d_ja = round(54 * 0.78)
        expected_l_ja = round(44 * 0.78)

        # TARGET_TOP
        top_ass = render_ass(
            cues,
            target=TargetLang.ZH_HK,
            ass_config=ass_cfg,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.TARGET_TOP,
        )
        assert f"Style: Dialogue_JA,Noto Sans CJK JP,{expected_d_ja}," in top_ass
        assert f"Style: Lyrics_JA,Noto Sans CJK JP,{expected_l_ja}," in top_ass
        assert "Style: Dialogue,Noto Sans CJK HK,54," in top_ass

        styles_top = {
            line.split(":")[1].split(",")[0].strip(): int(line.split(",")[-2])
            for line in top_ass.splitlines()
            if line.startswith("Style:")
        }
        # Bottom-aligned Dialogue: target higher => larger MarginV than Dialogue_JA
        assert styles_top["Dialogue"] > styles_top["Dialogue_JA"]
        # Top-aligned Lyrics: target higher => smaller MarginV than Lyrics_JA
        assert styles_top["Lyrics"] < styles_top["Lyrics_JA"]

        events_top = [line for line in top_ass.splitlines() if line.startswith("Dialogue:")]
        assert len(events_top) == 6  # 3 cues * 2 tracks
        # First cue pair shares exact timestamps; target emitted before JA
        assert events_top[0].startswith("Dialogue: 0,0:00:01.25,0:00:03.80,Dialogue,")
        assert events_top[1].startswith("Dialogue: 0,0:00:01.25,0:00:03.80,Dialogue_JA,")
        # Lyrics cue pair uses Lyrics + Lyrics_JA
        assert events_top[4].startswith("Dialogue: 0,0:00:10.00,0:00:15.50,Lyrics,")
        assert events_top[5].startswith("Dialogue: 0,0:00:10.00,0:00:15.50,Lyrics_JA,")

        # SOURCE_TOP flips both margins and event order
        src_ass = render_ass(
            cues,
            target=TargetLang.EN,
            ass_config=ass_cfg,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.SOURCE_TOP,
        )
        styles_src = {
            line.split(":")[1].split(",")[0].strip(): int(line.split(",")[-2])
            for line in src_ass.splitlines()
            if line.startswith("Style:")
        }
        assert styles_src["Dialogue_JA"] > styles_src["Dialogue"]
        assert styles_src["Lyrics_JA"] < styles_src["Lyrics"]

        events_src = [line for line in src_ass.splitlines() if line.startswith("Dialogue:")]
        assert events_src[0].startswith("Dialogue: 0,0:00:01.25,0:00:03.80,Dialogue_JA,")
        assert events_src[1].startswith("Dialogue: 0,0:00:01.25,0:00:03.80,Dialogue,")

    def test_write_ass_outputs_lyrics_separate_and_source_separate(self, tmp_path: Path) -> None:
        cues = _sample_cues()
        media = MediaInfo(path="ep04.mkv", has_video=True, width=1080, height=1920)
        cfg = _make_config(
            target_lang=TargetLang.ZH_HANS,
            lyrics_mode=LyricsMode.SEPARATE,
            source_track=SourceTrackMode.SEPARATE,
        )
        paths = write_ass_outputs(cues, tmp_path, stem="ep04", config=cfg, media_info=media)
        assert [p.name for p in paths] == [
            "ep04.zh-Hans.dialogue.ass",
            "ep04.zh-Hans.lyrics.ass",
            "ep04.ja.dialogue.ass",
            "ep04.ja.lyrics.ass",
        ]
        zh_dialogue = paths[0].read_text("utf-8")
        ja_dialogue = paths[2].read_text("utf-8")
        assert "PlayResX: 1080" in zh_dialogue
        assert "PlayResY: 1920" in ja_dialogue
        assert "Style: Dialogue,Noto Sans CJK JP,54," in ja_dialogue

        # Identical timestamps between zh-Hans and ja dialogue tracks
        ass_ts_pat = r"Dialogue: 0,(\d:\d{2}:\d{2}\.\d{2},\d:\d{2}:\d{2}\.\d{2}),"
        zh_times = re.findall(ass_ts_pat, zh_dialogue)
        ja_times = re.findall(ass_ts_pat, ja_dialogue)
        assert zh_times == ja_times == ["0:00:01.25,0:00:03.80", "0:00:04.50,0:00:08.12"]

        # Zero lyrics cues with lyrics_mode=SEPARATE emits dialogue only (no empty lyrics file)
        no_lyrics_ass = write_ass_outputs(
            _dialogue_only_cues(),
            tmp_path / "ass_nolyrics",
            stem="ep04",
            config=_make_config(lyrics_mode=LyricsMode.SEPARATE),
        )
        assert [p.name for p in no_lyrics_ass] == ["ep04.zh-Hans.dialogue.ass"]

    def test_render_ass_bilingual_multiline_margin_override(self) -> None:
        ass_cfg = AssSubtitleConfig(max_line_visual_width=12)
        cue = Cue(
            cue_id=0,
            start_ms=1_000,
            end_ms=4_000,
            raw_text="今日はとてもいい天気ですね。",
            translated_text="今天天气真好。",
        )
        output = render_ass(
            [cue],
            target=TargetLang.ZH_HANS,
            ass_config=ass_cfg,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.TARGET_TOP,
        )
        events = [line for line in output.splitlines() if line.startswith("Dialogue:")]
        assert len(events) == 2
        # Source line wraps to >=2 lines, so target event gets an explicit >0 MarginV override
        target_margin_v = int(events[0].split(",")[7])
        source_margin_v = int(events[1].split(",")[7])
        assert r"\N" in events[1]
        assert target_margin_v > 0
        assert source_margin_v == 0

    def test_ass_sanitizes_font_name_commas_and_newlines(self) -> None:
        ass_cfg = AssSubtitleConfig(
            font_en="Noto Sans, Bold\nAlt",
            font_ja="Noto Sans CJK JP, Regular",
        )
        output = render_ass(
            _sample_cues()[:1],
            target=TargetLang.EN,
            ass_config=ass_cfg,
            source_track=SourceTrackMode.BILINGUAL,
        )
        style_lines = [line for line in output.splitlines() if line.startswith("Style:")]
        assert len(style_lines) == 4
        for style_line in style_lines:
            # Standard ASS V4+ Styles Format has exactly 23 comma-separated fields
            assert len(style_line.removeprefix("Style: ").split(",")) == 23
        assert "Style: Dialogue,Noto Sans_ Bold Alt," in output
        assert "Style: Dialogue_JA,Noto Sans CJK JP_ Regular," in output


# ---------------------------------------------------------------------------
# 4. LRC emitter tests
# ---------------------------------------------------------------------------


class TestLrcEmitter:
    def test_format_lrc_timestamp_including_over_100_min(self) -> None:
        assert format_lrc_timestamp(-10) == "[00:00.00]"
        assert format_lrc_timestamp(0) == "[00:00.00]"
        assert format_lrc_timestamp(83_450) == "[01:23.45]"
        assert format_lrc_timestamp(105 * 60 * 1_000) == "[105:00.00]"

    def test_render_lrc_bilingual_styles_and_orders(self) -> None:
        cue = Cue(
            cue_id=0,
            start_ms=83_450,
            end_ms=86_000,
            raw_text="耳元で\nささやくよ",
            translated_text="在耳边\r\n轻声细语",
        )

        # SAME_TIMESTAMP + TARGET_TOP
        same_top = render_lrc(
            [cue],
            target=TargetLang.ZH_HANS,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.TARGET_TOP,
            lrc_bilingual_style=LrcBilingualStyle.SAME_TIMESTAMP,
        )
        assert same_top == "[01:23.45] 在耳边 轻声细语\n[01:23.45] 耳元で ささやくよ\n"

        # SAME_TIMESTAMP + SOURCE_TOP
        same_src = render_lrc(
            [cue],
            target=TargetLang.ZH_HANS,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.SOURCE_TOP,
            lrc_bilingual_style=LrcBilingualStyle.SAME_TIMESTAMP,
        )
        assert same_src == "[01:23.45] 耳元で ささやくよ\n[01:23.45] 在耳边 轻声细语\n"

        # INLINE + TARGET_TOP
        inline_top = render_lrc(
            [cue],
            target=TargetLang.ZH_HANS,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.TARGET_TOP,
            lrc_bilingual_style=LrcBilingualStyle.INLINE,
            title="Track 01",
        )
        assert inline_top == "[ti:Track 01]\n[01:23.45] 在耳边 轻声细语 / 耳元で ささやくよ\n"

        # INLINE + SOURCE_TOP
        inline_src = render_lrc(
            [cue],
            target=TargetLang.ZH_HANS,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.SOURCE_TOP,
            lrc_bilingual_style=LrcBilingualStyle.INLINE,
        )
        assert inline_src == "[01:23.45] 耳元で ささやくよ / 在耳边 轻声细语\n"

        # Standalone -t ja avoids duplication
        ja_lrc = render_lrc(
            [cue],
            target=TargetLang.JA,
            source_track=SourceTrackMode.BILINGUAL,
        )
        assert ja_lrc == "[01:23.45] 耳元で ささやくよ\n"

    def test_lrc_sanitizes_brackets_in_title_metadata(self) -> None:
        cue = Cue(cue_id=0, start_ms=1_000, end_ms=3_000, raw_text="おやすみ")
        rendered = render_lrc(
            [cue],
            target=TargetLang.JA,
            title="[RJ01234567] 01_whisper",
        )
        first_line = rendered.splitlines()[0]
        assert first_line == "[ti:(RJ01234567) 01_whisper]"
        assert first_line.count("[") == 1
        assert first_line.count("]") == 1

    def test_write_lrc_outputs_separate_and_lyrics_mode(self, tmp_path: Path) -> None:
        cues = _sample_cues()
        cfg = _make_config(
            mode=OperatingMode.ASMR,
            target_lang=TargetLang.EN,
            lyrics_mode=LyricsMode.SEPARATE,
            source_track=SourceTrackMode.SEPARATE,
            lrc_bilingual_style=LrcBilingualStyle.INLINE,
        )
        paths = write_lrc_outputs(cues, tmp_path, stem="track01", config=cfg)
        assert [p.name for p in paths] == [
            "track01.en.dialogue.lrc",
            "track01.en.lyrics.lrc",
            "track01.ja.dialogue.lrc",
            "track01.ja.lyrics.lrc",
        ]
        en_ts = re.findall(r"\[\d{2,}:\d{2}\.\d{2}\]", paths[0].read_text("utf-8"))
        ja_ts = re.findall(r"\[\d{2,}:\d{2}\.\d{2}\]", paths[2].read_text("utf-8"))
        assert en_ts == ja_ts == ["[00:01.25]", "[00:04.50]"]

        # Lyrics OFF
        off_paths = write_lrc_outputs(
            cues,
            tmp_path / "off",
            stem="track01",
            config=_make_config(lyrics_mode=LyricsMode.OFF),
        )
        assert [p.name for p in off_paths] == ["track01.zh-Hans.lrc"]
        assert "[00:10.00]" not in off_paths[0].read_text("utf-8")

        # Separate lyrics with zero lyrics cues -> no empty lyrics file
        no_lyrics_lrc = write_lrc_outputs(
            _dialogue_only_cues(),
            tmp_path / "lrc_nolyrics",
            stem="track01",
            config=_make_config(lyrics_mode=LyricsMode.SEPARATE),
        )
        assert [p.name for p in no_lyrics_lrc] == ["track01.zh-Hans.dialogue.lrc"]


# ---------------------------------------------------------------------------
# 5. WebVTT emitter tests
# ---------------------------------------------------------------------------


class TestVttEmitter:
    def test_format_vtt_timestamp(self) -> None:
        assert format_vtt_timestamp(-5) == "00:00:00.000"
        assert format_vtt_timestamp(0) == "00:00:00.000"
        assert format_vtt_timestamp(1_250) == "00:00:01.250"
        assert format_vtt_timestamp(3_661_005) == "01:01:01.005"

    def test_render_vtt_header_wrapping_and_bilingual(self) -> None:
        assert render_vtt([], target=TargetLang.ZH_HANS) == "WEBVTT\n\n"

        cue = Cue(
            cue_id=0,
            start_ms=1_000,
            end_ms=3_500,
            raw_text="今日は晴れです。",
            translated_text="Hello world this wraps cleanly",
        )
        rendered = render_vtt(
            [cue],
            target=TargetLang.EN,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.TARGET_TOP,
            max_line_visual_width=14,
        )
        assert rendered.startswith("WEBVTT\n\n")
        assert "00:00:01.000 --> 00:00:03.500\n" in rendered
        lines = rendered.strip().splitlines()[3:]
        # Target lines precede source lines
        assert lines[0] == "Hello world"
        assert lines[-1] == "れです。" or "今日は" in "".join(lines)
        assert lines.index("Hello world") < next(
            i for i, line in enumerate(lines) if "今日は" in line
        )

        # SOURCE_TOP
        rendered_src = render_vtt(
            [cue],
            target=TargetLang.EN,
            source_track=SourceTrackMode.BILINGUAL,
            bilingual_order=BilingualOrder.SOURCE_TOP,
            max_line_visual_width=40,
        )
        assert (
            rendered_src
            == "WEBVTT\n\n00:00:01.000 --> 00:00:03.500\n"
            "今日は晴れです。\nHello world this wraps cleanly\n"
        )

    def test_write_vtt_outputs_separate_and_lyrics(self, tmp_path: Path) -> None:
        cues = _sample_cues()
        cfg = _make_config(
            target_lang=TargetLang.ZH_HANT,
            lyrics_mode=LyricsMode.SEPARATE,
            source_track=SourceTrackMode.SEPARATE,
        )
        paths = write_vtt_outputs(cues, tmp_path, stem="ep04", config=cfg)
        assert [p.name for p in paths] == [
            "ep04.zh-Hant.dialogue.vtt",
            "ep04.zh-Hant.lyrics.vtt",
            "ep04.ja.dialogue.vtt",
            "ep04.ja.lyrics.vtt",
        ]
        zh_text = paths[0].read_text("utf-8")
        ja_text = paths[2].read_text("utf-8")
        assert zh_text.startswith("WEBVTT\n\n")
        assert ja_text.startswith("WEBVTT\n\n")
        zh_ts = re.findall(r"\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3}", zh_text)
        ja_ts = re.findall(r"\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3}", ja_text)
        assert zh_ts == ja_ts == [
            "00:00:01.250 --> 00:00:03.800",
            "00:00:04.500 --> 00:00:08.120",
        ]

        # Separate lyrics with zero lyrics cues -> no empty lyrics file
        no_lyrics_vtt = write_vtt_outputs(
            _dialogue_only_cues(),
            tmp_path / "vtt_nolyrics",
            stem="ep04",
            config=_make_config(lyrics_mode=LyricsMode.SEPARATE),
        )
        assert [p.name for p in no_lyrics_vtt] == ["ep04.zh-Hans.dialogue.vtt"]

    def test_untranslated_fallback_to_source_text_across_emitters(self) -> None:
        cue = Cue(
            cue_id=0,
            start_ms=0,
            end_ms=2_000,
            raw_text="ひかり",
            normalized_text="光",
            translated_text=None,
        )
        assert "光" in render_srt([cue], target=TargetLang.EN)
        assert "光" in render_ass([cue], target=TargetLang.EN, ass_config=AssSubtitleConfig())
        assert render_lrc([cue], target=TargetLang.EN) == "[00:00.00] 光\n"
        assert "光" in render_vtt([cue], target=TargetLang.EN)

    def test_vtt_sanitizes_whitespace_lines_and_escapes_arrow(self) -> None:
        cue = Cue(
            cue_id=0,
            start_ms=1_000,
            end_ms=3_000,
            raw_text="A --> B",
            translated_text="Step A --> Step B\n   \n\t\nNext line",
        )
        rendered = render_vtt([cue], target=TargetLang.EN)
        assert rendered == (
            "WEBVTT\n\n"
            "00:00:01.000 --> 00:00:03.000\n"
            "Step A --&gt; Step B\n"
            "Next line\n"
        )
        body_lines = rendered.splitlines()[3:]
        assert all("-->" not in line for line in body_lines)


# ---------------------------------------------------------------------------
# 6. Always-on RunReport & BatchRunReport writer tests
# ---------------------------------------------------------------------------


class TestReports:
    def _sample_bindings(self) -> MergedBindings:
        return MergedBindings(
            source_files=("series.yaml", "ep04.yaml"),
            source_hashes={"series.yaml": "aaa111", "ep04.yaml": "bbb222"},
            combined_hash="ccc333",
            entries=(BindingEntry(canonical="星野光", zh="星野光", en="Hikari Hoshino"),),
        )

    def _sample_preflight(self, *, passed: bool) -> SmokeTestReport:
        return SmokeTestReport(
            mode=PreflightMode.FAST,
            passed=passed,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            target_lang=TargetLang.ZH_HANS,
            checks=(
                SmokeTestCheck(
                    id="llm_local_roundtrip",
                    step=6,
                    name="Local LLM Round-Trip",
                    status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                    latency_ms=120,
                    message="OK" if passed else "Server unreachable",
                    error_code=None if passed else "ERR_LLM_UNREACHABLE",
                ),
            ),
        )

    def test_clean_run_report_always_written_and_roundtrips(self, tmp_path: Path) -> None:
        cfg = _make_config(target_lang=TargetLang.ZH_HANS)
        start = datetime(2026, 12, 23, 10, 0, 0, tzinfo=UTC)
        end = start + timedelta(seconds=12)

        report = build_run_report(
            input_path=tmp_path / "ep04.mkv",
            config=cfg,
            outputs=[tmp_path / "ep04.zh-Hans.ass", tmp_path / "ep04.zh-Hans.srt"],
            total_cues=10,
            flagged_cues=[],
            bindings=self._sample_bindings(),
            preflight=self._sample_preflight(passed=True),
            asr_cached=True,
            resumed_batches=2,
            started_at=start,
            finished_at=end,
        )

        assert report.status == RunStatus.SUCCESS
        assert report.exit_code == ExitCode.OK
        assert report.total_cues == 10
        assert report.passed_cues == 10
        assert report.flagged_cues_count == 0
        assert report.pass_rate == 1.0
        assert report.duration_ms == 12_000
        assert report.binding_files == ("series.yaml", "ep04.yaml")
        assert report.binding_hashes == {"series.yaml": "aaa111", "ep04.yaml": "bbb222"}
        assert report.config_digest == cfg.config_digest()

        report_path = write_run_report(report, tmp_path, stem="ep04")
        assert report_path == tmp_path / "ep04.report.json"
        raw_json = report_path.read_text("utf-8")
        assert raw_json == render_run_report_json(report)
        parsed = RunReport.model_validate_json(raw_json)
        assert parsed == report

    def test_flagged_run_report_deduplicates_multi_flag_cue(self) -> None:
        cfg = _make_config(target_lang=TargetLang.ZH_HANS)
        flags = (
            VerificationFlag(
                cue_id=1,
                code=FlagCode.ERR_CPS_EXCEEDED.value,
                severity=FlagSeverity.ERROR,
                message="CPS 18.2 exceeds max 12.0",
                start_ms=1000,
                end_ms=2000,
            ),
            VerificationFlag(
                cue_id=1,
                code=FlagCode.ERR_BINDING_MISSING.value,
                severity=FlagSeverity.ERROR,
                message="Missing strict binding 星野光",
                start_ms=1000,
                end_ms=2000,
            ),
            VerificationFlag(
                cue_id=3,
                code=FlagCode.WARN_LOW_ASR_CONFIDENCE.value,
                severity=FlagSeverity.WARNING,
                message="Low ASR confidence 0.41",
                start_ms=4000,
                end_ms=5500,
            ),
        )

        report = build_run_report(
            input_path="ep04.mkv",
            config=cfg,
            total_cues=4,
            flagged_cues=flags,
            escalated_cues=1,
            escalated_batches=1,
        )

        assert report.status == RunStatus.FLAGGED
        assert report.exit_code == ExitCode.FLAGGED
        assert len(report.flagged_cues) == 3  # All 3 flag records retained
        assert report.flagged_cues_count == 2  # Deduplicated to 2 unique cue_ids {1, 3}
        assert report.passed_cues == 2
        assert report.pass_rate == pytest.approx(0.5)

    def test_aborted_preflight_and_failed_reports(self) -> None:
        cfg = _make_config(target_lang=TargetLang.ZH_HANS)
        aborted = build_run_report(
            input_path="ep04.mkv",
            config=cfg,
            preflight=self._sample_preflight(passed=False),
            status=RunStatus.ABORTED_PREFLIGHT,
            error_message="Pre-flight check failed",
        )
        assert aborted.status == RunStatus.ABORTED_PREFLIGHT
        assert aborted.exit_code == ExitCode.PREFLIGHT_FAILED
        assert aborted.pass_rate == 0.0

        failed = build_run_report(
            input_path="ep04.mkv",
            config=cfg,
            exit_code=ExitCode.LLM_ERROR,
            error_message="Connection refused",
        )
        assert failed.status == RunStatus.FAILED
        assert failed.exit_code == ExitCode.LLM_ERROR
        assert failed.pass_rate == 0.0

    def test_batch_report_aggregation_and_roundtrip(self, tmp_path: Path) -> None:
        cfg = _make_config(mode=OperatingMode.ASMR, target_lang=TargetLang.ZH_HANS)
        bindings = self._sample_bindings()
        preflight_ok = self._sample_preflight(passed=True)

        clean_track = build_run_report(
            input_path="album/01.flac",
            config=cfg,
            total_cues=10,
            flagged_cues=[],
        )
        flagged_track = build_run_report(
            input_path="album/02.flac",
            config=cfg,
            total_cues=10,
            flagged_cues=[
                VerificationFlag(
                    cue_id=2,
                    code=FlagCode.ERR_LLM_REFUSAL.value,
                    message="Refusal pattern detected",
                ),
                VerificationFlag(
                    cue_id=2,
                    code=FlagCode.ERR_CPS_EXCEEDED.value,
                    message="CPS exceeded",
                ),
                VerificationFlag(
                    cue_id=5,
                    code=FlagCode.WARN_LOW_ASR_CONFIDENCE.value,
                    severity=FlagSeverity.WARNING,
                    message="Whisper low confidence",
                ),
            ],
        )
        failed_track = build_run_report(
            input_path="album/03.flac",
            config=cfg,
            exit_code=ExitCode.LLM_ERROR,
            error_message="LLM timeout",
        )

        # Case 1: All clean -> SUCCESS / OK
        batch_ok = aggregate_batch_report(
            input_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            tracks=[clean_track],
            track_report_paths=[tmp_path / "out" / "01.report.json"],
            config=cfg,
            bindings=bindings,
            preflight=preflight_ok,
            duration_ms=5_000,
        )
        assert batch_ok.status == RunStatus.SUCCESS
        assert batch_ok.exit_code == ExitCode.OK
        assert batch_ok.total_tracks == 1
        assert batch_ok.succeeded_tracks == 1
        assert batch_ok.flagged_tracks == 0
        assert batch_ok.failed_tracks == 0
        assert batch_ok.overall_pass_rate == 1.0

        # Case 2: Clean + flagged -> FLAGGED / ExitCode.FLAGGED
        batch_flagged = aggregate_batch_report(
            input_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            tracks=[clean_track, flagged_track],
            track_report_paths=["01.report.json", "02.report.json"],
            config=cfg,
            bindings=bindings,
            preflight=preflight_ok,
            duration_ms=9_500,
        )
        assert batch_flagged.status == RunStatus.FLAGGED
        assert batch_flagged.exit_code == ExitCode.FLAGGED
        assert batch_flagged.total_tracks == 2
        assert batch_flagged.succeeded_tracks == 1
        assert batch_flagged.flagged_tracks == 1
        assert batch_flagged.failed_tracks == 0
        assert batch_flagged.total_cues == 20
        assert batch_flagged.total_flagged_cues == 2
        assert batch_flagged.overall_pass_rate == pytest.approx(0.9)

        # Case 3: Clean + flagged + failed -> FAILED / first failure exit_code
        batch_failed = aggregate_batch_report(
            input_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            tracks=[clean_track, flagged_track, failed_track],
            track_report_paths=["01.report.json", "02.report.json", "03.report.json"],
            config=cfg,
            bindings=bindings,
            preflight=preflight_ok,
            duration_ms=14_000,
        )
        assert batch_failed.status == RunStatus.FAILED
        assert batch_failed.exit_code == ExitCode.LLM_ERROR
        assert batch_failed.total_tracks == 3
        assert batch_failed.succeeded_tracks == 1
        assert batch_failed.flagged_tracks == 1
        assert batch_failed.failed_tracks == 1
        assert batch_failed.total_cues == 20
        assert batch_failed.total_flagged_cues == 2
        assert batch_failed.overall_pass_rate == pytest.approx(0.9)

        out_path = write_batch_report(batch_failed, tmp_path / "batch_out")
        assert out_path == tmp_path / "batch_out" / "kotosub.batch.report.json"
        raw = out_path.read_text("utf-8")
        assert raw == render_batch_report_json(batch_failed)
        roundtripped = BatchRunReport.model_validate_json(raw)
        assert roundtripped == batch_failed

        # Case 4: Batch aborted at preflight before any track processed
        batch_aborted = aggregate_batch_report(
            input_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            tracks=[],
            track_report_paths=[],
            config=cfg,
            preflight=self._sample_preflight(passed=False),
        )
        assert batch_aborted.status == RunStatus.ABORTED_PREFLIGHT
        assert batch_aborted.exit_code == ExitCode.PREFLIGHT_FAILED
        assert batch_aborted.overall_pass_rate == 0.0

    def test_run_report_clamps_excess_flagged_cues_and_status_consistency(self) -> None:
        cfg = _make_config(target_lang=TargetLang.ZH_HANS)
        excess_flags = tuple(
            VerificationFlag(
                cue_id=cid,
                code=FlagCode.ERR_ID_MISMATCH.value,
                message=f"Unexpected cue_id {cid}",
            )
            for cid in (0, 1, 99, 100)
        )
        report = build_run_report(
            input_path="ep04.mkv",
            config=cfg,
            total_cues=2,
            flagged_cues=excess_flags,
        )
        assert report.flagged_cues_count == 2  # Clamped to total_cues
        assert report.passed_cues == 0
        assert report.pass_rate == 0.0
        assert len(report.flagged_cues) == 4  # All VerificationFlag records preserved
        assert report.status == RunStatus.FLAGGED
        assert report.exit_code == ExitCode.FLAGGED

        # Passing exit_code=ExitCode.FLAGGED without explicit status never produces SUCCESS
        flagged_by_code = build_run_report(
            input_path="ep04.mkv",
            config=cfg,
            total_cues=5,
            exit_code=ExitCode.FLAGGED,
        )
        assert flagged_by_code.status == RunStatus.FLAGGED
        assert flagged_by_code.exit_code == ExitCode.FLAGGED

    def test_batch_report_pass_rate_isolation_preflight_priority_and_duration(
        self, tmp_path: Path
    ) -> None:
        cfg = _make_config(mode=OperatingMode.ASMR, target_lang=TargetLang.ZH_HANS)
        t0 = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)
        t1 = t0 + timedelta(seconds=7)

        # Hand-constructed track with excess flagged_cues_count > total_cues
        excess_track = RunReport(
            status=RunStatus.FLAGGED,
            exit_code=ExitCode.FLAGGED,
            operating_mode=cfg.defaults.mode,
            target_lang=cfg.defaults.target_lang,
            input_path="album/01.flac",
            total_cues=2,
            passed_cues=0,
            flagged_cues_count=5,
            pass_rate=0.0,
            started_at=t0,
            finished_at=t0 + timedelta(seconds=2),
        )
        clean_track = build_run_report(
            input_path="album/02.flac",
            config=cfg,
            total_cues=10,
            flagged_cues=[],
            started_at=t0 + timedelta(seconds=2),
            finished_at=t1,
        )
        batch_isolated = aggregate_batch_report(
            input_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            tracks=[excess_track, clean_track],
            track_report_paths=["01.report.json", "02.report.json"],
            config=cfg,
        )
        # Excess flags on track 1 do NOT subtract from clean cues on track 2
        assert batch_isolated.overall_pass_rate == pytest.approx(10 / 12)
        # Default duration_ms=None computes elapsed time from resolved timestamps
        assert batch_isolated.duration_ms == 7_000

        # Preflight abort takes priority even if a track has FAILED status
        failed_track = build_run_report(
            input_path="album/03.flac",
            config=cfg,
            exit_code=ExitCode.LLM_ERROR,
            error_message="LLM unreachable",
        )
        batch_preflight_prio = aggregate_batch_report(
            input_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            tracks=[failed_track],
            track_report_paths=["03.report.json"],
            config=cfg,
            preflight=self._sample_preflight(passed=False),
        )
        assert batch_preflight_prio.status == RunStatus.ABORTED_PREFLIGHT
        assert batch_preflight_prio.exit_code == ExitCode.PREFLIGHT_FAILED

        # All failed tracks ABORTED_PREFLIGHT yields ABORTED_PREFLIGHT even when preflight=None
        aborted_track = build_run_report(
            input_path="album/04.flac",
            config=cfg,
            status=RunStatus.ABORTED_PREFLIGHT,
        )
        batch_all_aborted = aggregate_batch_report(
            input_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            tracks=[aborted_track],
            track_report_paths=["04.report.json"],
            config=cfg,
            preflight=None,
        )
        assert batch_all_aborted.status == RunStatus.ABORTED_PREFLIGHT
        assert batch_all_aborted.exit_code == ExitCode.PREFLIGHT_FAILED


def test_wrapper_japanese_small_kana_kinsoku_no_line_start() -> None:
    text = "後でちゃんと起きて、遅刻しないようにしましょうね。"
    wrapped = wrap_text(text, max_visual_width=42, newline="\n")
    lines = wrapped.split("\n")
    assert len(lines) == 2
    assert not lines[1].startswith(("ょ", "ゃ", "ゅ", "っ", "ぁ", "ぃ", "ぅ", "ぇ", "ぉ"))
