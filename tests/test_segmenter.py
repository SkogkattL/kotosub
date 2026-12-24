"""Offline deterministic tests for Stage 2.5 hallucination filtering & SOV resegmentation."""

from __future__ import annotations

import pytest

from kotosub.config import SegmentConfig
from kotosub.models import Cue, OperatingMode, StemKind, WordTimestamp
from kotosub.translate.segmenter import (
    filter_hallucination_cues,
    is_hallucination,
    process_stage2_5,
    resegment_sov_cues,
)

# ---------------------------------------------------------------------------
# 1. Hallucination filter tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "ご視聴ありがとうございました。",
        "ご視聴いただきありがとうございました",
        "最後までご視聴ありがとうございます！",
        "チャンネル登録よろしくお願いします。",
        "高評価お願いします！",
        "字幕制作：テスト班",
        "提供スポンサーでお送りしました。",
        "次回もお楽しみに！",
        "MBCニュース",
        "ああああああ",
        "んんんんん",
        "うううううう",
        "ふふふふふふ",
        "はははははは",
        "あはあはあはあは",
        "♪",
        "……",
        " 。、！？ ",
        "",
    ],
)
def test_video_hallucinations_detected(text: str) -> None:
    assert is_hallucination(text, operating_mode=OperatingMode.VIDEO) is True


@pytest.mark.parametrize(
    "text",
    [
        "ありがとう。",
        "お疲れ様でした。",
        "おやすみなさい。",
        "ううん、違うよ。",
        "ええと、あのね。",
        "大丈夫だよ、ここにいるから。",
        "ねぇ、聞こえる？",
        "大好きだよ。",
        "昨日は学校へ行かなかった。",
        "光",
    ],
)
def test_legitimate_japanese_dialogue_preserved_in_both_modes(text: str) -> None:
    assert is_hallucination(text, operating_mode=OperatingMode.VIDEO, confidence=0.85) is False
    assert is_hallucination(text, operating_mode=OperatingMode.ASMR, confidence=0.85) is False


@pytest.mark.parametrize(
    ("text", "confidence"),
    [
        ("ざーざーざー", 0.70),
        ("こつこつこつ", 0.65),
        ("ぱちぱちぱち", 0.80),
        ("しーしー", 0.75),
        ("はぁはぁはぁ", 0.60),
        ("ぺちゃぺちゃ", 0.70),
        ("ぱたぱたぱた", 0.60),
        ("しー", 0.30),
        ("ん", 0.25),
    ],
)
def test_asmr_stricter_trigger_hallucinations(text: str, confidence: float) -> None:
    assert (
        is_hallucination(text, operating_mode=OperatingMode.ASMR, confidence=confidence)
        is True
    )


def test_filter_hallucination_cues_reindexes_cleanly() -> None:
    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1000, raw_text="♪"),
        Cue(cue_id=2, start_ms=1200, end_ms=2600, raw_text="おはよう。"),
        Cue(cue_id=3, start_ms=3000, end_ms=4200, raw_text="ご視聴ありがとうございました。"),
        Cue(cue_id=4, start_ms=4500, end_ms=6000, raw_text="今日もよろしくね。"),
    )
    filtered = filter_hallucination_cues(cues, operating_mode=OperatingMode.VIDEO)
    assert len(filtered) == 2
    assert [c.cue_id for c in filtered] == [1, 2]
    assert [c.raw_text for c in filtered] == ["おはよう。", "今日もよろしくね。"]


# ---------------------------------------------------------------------------
# 2. SOV clause resegmentation tests
# ---------------------------------------------------------------------------


def test_resegment_fixes_split_verb_and_split_negation() -> None:
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=6000, max_cue_chars_ja=28)

    # Fixture 1: "昨日は学校へ" + "行かなかった" (pause 320ms > min_pause_ms, still split SOV!)
    cues = (
        Cue(
            cue_id=1,
            start_ms=1000,
            end_ms=2400,
            raw_text="昨日は学校へ",
            confidence=0.90,
            words=(
                WordTimestamp(word="昨日は", start_ms=1000, end_ms=1600, confidence=0.92),
                WordTimestamp(word="学校へ", start_ms=1600, end_ms=2400, confidence=0.88),
            ),
        ),
        Cue(
            cue_id=2,
            start_ms=2720,
            end_ms=3900,
            raw_text="行かなかった",
            confidence=0.85,
            words=(
                WordTimestamp(word="行か", start_ms=2720, end_ms=3200, confidence=0.84),
                WordTimestamp(word="なかった", start_ms=3200, end_ms=3900, confidence=0.86),
            ),
        ),
        # Fixture 2: "この本を" + "読んでいません"
        Cue(
            cue_id=3,
            start_ms=5000,
            end_ms=5800,
            raw_text="この本を",
            confidence=0.95,
            words=(
                WordTimestamp(word="この本を", start_ms=5000, end_ms=5800, confidence=0.95),
            ),
        ),
        Cue(
            cue_id=4,
            start_ms=5950,
            end_ms=7100,
            raw_text="読んでいません",
            confidence=0.90,
            words=(
                WordTimestamp(word="読んで", start_ms=5950, end_ms=6400, confidence=0.91),
                WordTimestamp(word="いません", start_ms=6400, end_ms=7100, confidence=0.89),
            ),
        ),
    )

    resegmented = resegment_sov_cues(cues, cfg)
    assert len(resegmented) == 2
    assert [c.cue_id for c in resegmented] == [1, 2]

    assert resegmented[0].raw_text == "昨日は学校へ行かなかった"
    assert resegmented[0].start_ms == 1000
    assert resegmented[0].end_ms == 3900
    assert len(resegmented[0].words) == 4

    assert resegmented[1].raw_text == "この本を読んでいません"
    assert resegmented[1].start_ms == 5000
    assert resegmented[1].end_ms == 7100
    assert len(resegmented[1].words) == 3


def test_resegment_merges_stranded_bare_negation_across_moderate_pause() -> None:
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=6000, max_cue_chars_ja=28)
    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1500, raw_text="明日の会議には行か"),
        Cue(cue_id=2, start_ms=1900, end_ms=2900, raw_text="なかったんです"),
    )
    resegmented = resegment_sov_cues(cues, cfg)
    assert len(resegmented) == 1
    assert resegmented[0].raw_text == "明日の会議には行かなかったんです"


def test_resegment_splits_long_cue_at_sentence_and_pause_without_stranding_negation() -> None:
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=5000, max_cue_chars_ja=22)

    long_cue = Cue(
        cue_id=1,
        start_ms=0,
        end_ms=6500,
        raw_text="昨日は友達と駅前のカフェに行った。でもすごく混んでいたから入れなかった。",
        confidence=0.90,
        words=(
            WordTimestamp(word="昨日は", start_ms=0, end_ms=600, confidence=0.92),
            WordTimestamp(word="友達と", start_ms=600, end_ms=1200, confidence=0.90),
            WordTimestamp(word="駅前の", start_ms=1200, end_ms=1800, confidence=0.91),
            WordTimestamp(word="カフェに", start_ms=1800, end_ms=2400, confidence=0.89),
            WordTimestamp(word="行った。", start_ms=2400, end_ms=3000, confidence=0.93),
            # 350ms natural sentence pause
            WordTimestamp(word="でも", start_ms=3350, end_ms=3700, confidence=0.88),
            WordTimestamp(word="すごく", start_ms=3700, end_ms=4200, confidence=0.89),
            WordTimestamp(word="混んでいた", start_ms=4200, end_ms=4900, confidence=0.90),
            WordTimestamp(word="から", start_ms=4900, end_ms=5300, confidence=0.91),
            WordTimestamp(word="入れ", start_ms=5300, end_ms=5800, confidence=0.87),
            WordTimestamp(word="なかった。", start_ms=5800, end_ms=6500, confidence=0.90),
        ),
    )

    resegmented = resegment_sov_cues((long_cue,), cfg)
    assert len(resegmented) == 2
    assert resegmented[0].raw_text == "昨日は友達と駅前のカフェに行った。"
    assert resegmented[0].start_ms == 0
    assert resegmented[0].end_ms == 3000
    assert resegmented[1].raw_text == "でもすごく混んでいたから入れなかった。"
    assert resegmented[1].start_ms == 3350
    assert resegmented[1].end_ms == 6500
    assert not resegmented[1].raw_text.startswith("なかった")


def test_resegment_splits_unpunctuated_long_cue_at_conjunction_and_pause() -> None:
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=4500, max_cue_chars_ja=18)

    long_cue = Cue(
        cue_id=1,
        start_ms=0,
        end_ms=5600,
        raw_text="昨日は雨が降っていたけど友達と駅まで歩いて行かなかった",
        words=(
            WordTimestamp(word="昨日は", start_ms=0, end_ms=600),
            WordTimestamp(word="雨が", start_ms=600, end_ms=1100),
            WordTimestamp(word="降っていた", start_ms=1100, end_ms=2000),
            WordTimestamp(word="けど", start_ms=2000, end_ms=2400),
            # 350ms clause pause
            WordTimestamp(word="友達と", start_ms=2750, end_ms=3300),
            WordTimestamp(word="駅まで", start_ms=3300, end_ms=3900),
            WordTimestamp(word="歩いて", start_ms=3900, end_ms=4500),
            WordTimestamp(word="行か", start_ms=4500, end_ms=5000),
            WordTimestamp(word="なかった", start_ms=5000, end_ms=5600),
        ),
    )

    resegmented = resegment_sov_cues((long_cue,), cfg)
    assert len(resegmented) == 2
    assert resegmented[0].raw_text == "昨日は雨が降っていたけど"
    assert resegmented[1].raw_text == "友達と駅まで歩いて行かなかった"


def test_resegment_wordless_fallback_splits_at_sentence_punctuation() -> None:
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=4000, max_cue_chars_ja=20)
    wordless = Cue(
        cue_id=1,
        start_ms=0,
        end_ms=5000,
        raw_text="今日はとてもいい天気だね。公園まで一緒に散歩しよう。",
    )
    resegmented = resegment_sov_cues((wordless,), cfg)
    assert len(resegmented) == 2
    assert resegmented[0].raw_text == "今日はとてもいい天気だね。"
    assert resegmented[1].raw_text == "公園まで一緒に散歩しよう。"
    assert resegmented[0].end_ms == resegmented[1].start_ms


def test_resegment_respects_stem_kind_speaker_and_sentence_boundaries() -> None:
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=6000, max_cue_chars_ja=28)

    cues = (
        # Different stem_kind -> NEVER merge even with 50ms gap and trailing particle
        Cue(
            cue_id=1,
            start_ms=0,
            end_ms=1000,
            raw_text="空を",
            stem_kind=StemKind.DIALOGUE,
        ),
        Cue(
            cue_id=2,
            start_ms=1050,
            end_ms=2000,
            raw_text="見上げた",
            stem_kind=StemKind.LYRICS,
        ),
        # Different speaker_id -> NEVER merge even with 50ms gap and trailing particle
        Cue(
            cue_id=3,
            start_ms=3000,
            end_ms=4000,
            raw_text="本を",
            speaker_id="Hikari",
            stem_kind=StemKind.DIALOGUE,
        ),
        Cue(
            cue_id=4,
            start_ms=4050,
            end_ms=5000,
            raw_text="読んでない",
            speaker_id="Ren",
            stem_kind=StemKind.DIALOGUE,
        ),
        # Completed sentence boundary -> NEVER merge even with 50ms gap
        Cue(
            cue_id=5,
            start_ms=6000,
            end_ms=7000,
            raw_text="おはよう。",
            speaker_id="Ren",
            stem_kind=StemKind.DIALOGUE,
        ),
        Cue(
            cue_id=6,
            start_ms=7050,
            end_ms=8000,
            raw_text="いい天気だね。",
            speaker_id="Ren",
            stem_kind=StemKind.DIALOGUE,
        ),
    )

    resegmented = resegment_sov_cues(cues, cfg)
    assert len(resegmented) == 6
    assert [c.raw_text for c in resegmented] == [
        "空を",
        "見上げた",
        "本を",
        "読んでない",
        "おはよう。",
        "いい天気だね。",
    ]


def test_process_stage2_5_chaining_and_disable_flags() -> None:
    raw_cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1000, raw_text="ご視聴ありがとうございました。"),
        Cue(cue_id=2, start_ms=1200, end_ms=2000, raw_text="昨日は学校へ"),
        Cue(cue_id=3, start_ms=2150, end_ms=3200, raw_text="行かなかった"),
    )

    # Both enabled
    full_out = process_stage2_5(
        raw_cues,
        SegmentConfig(filter_hallucinations=True, resegment_clauses=True),
    )
    assert len(full_out) == 1
    assert full_out[0].cue_id == 1
    assert full_out[0].raw_text == "昨日は学校へ行かなかった"

    # Only hallucination filtering enabled
    filter_only = process_stage2_5(
        raw_cues,
        SegmentConfig(filter_hallucinations=True, resegment_clauses=False),
    )
    assert [c.raw_text for c in filter_only] == ["昨日は学校へ", "行かなかった"]

    # Both disabled -> untouched
    passthrough = process_stage2_5(
        raw_cues,
        SegmentConfig(filter_hallucinations=False, resegment_clauses=False),
    )
    assert passthrough == raw_cues


# ---------------------------------------------------------------------------
# 3. Adversarial audit regression tests ([MEDIUM-11])
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "independent_word",
    [
        "そうだね",
        "たいへんだったよ",
        "ないしょだよ",
        "かもめが飛んでる",
        "てるてる坊主",
        "ますくを着けて",
        "ですくの上にあるよ",
    ],
)
def test_resegment_does_not_false_trigger_on_lexical_words(independent_word: str) -> None:
    """[MEDIUM-11] Independent lexical words must not trigger broken-SOV merges across pauses."""
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=6000, max_cue_chars_ja=28)
    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1000, raw_text="うん"),
        # 400ms pause (> min_pause_ms): should NOT merge because cue 2 is NOT a split auxiliary
        Cue(cue_id=2, start_ms=1400, end_ms=2600, raw_text=independent_word),
    )
    resegmented = resegment_sov_cues(cues, cfg)
    assert len(resegmented) == 2
    assert [c.raw_text for c in resegmented] == ["うん", independent_word]


@pytest.mark.parametrize(
    ("left_text", "right_text"),
    [
        ("学校に行か", "ないよ"),
        ("明日行き", "たいです"),
        ("まだ食べ", "てるよ"),
        ("これでいい", "ですか？"),
        ("そう思い", "ますよ"),
        ("雨になる", "かもね"),
        ("時間が", "なくて困った"),
    ],
)
def test_resegment_still_merges_true_short_auxiliaries(left_text: str, right_text: str) -> None:
    """True short auxiliary continuations must still merge across moderate pauses."""
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=6000, max_cue_chars_ja=28)
    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1200, raw_text=left_text),
        Cue(cue_id=2, start_ms=1550, end_ms=2600, raw_text=right_text),
    )
    resegmented = resegment_sov_cues(cues, cfg)
    assert len(resegmented) == 1
    assert resegmented[0].raw_text == f"{left_text}{right_text}"


def test_resegment_respects_quoted_sentence_ends() -> None:
    """[MEDIUM-11] Closing quotes/brackets after sentence-ending punctuation block merging."""
    cfg = SegmentConfig(min_pause_ms=250, max_cue_duration_ms=6000, max_cue_chars_ja=28)
    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1000, raw_text="「おはよう。」"),
        Cue(cue_id=2, start_ms=1050, end_ms=2000, raw_text="「元気？」"),
        Cue(cue_id=3, start_ms=2050, end_ms=3000, raw_text="『大丈夫！』"),
        Cue(cue_id=4, start_ms=3100, end_ms=4000, raw_text="『本当？』"),
    )
    resegmented = resegment_sov_cues(cues, cfg)
    assert len(resegmented) == 4
    assert [c.raw_text for c in resegmented] == [
        "「おはよう。」",
        "「元気？」",
        "『大丈夫！』",
        "『本当？』",
    ]


@pytest.mark.parametrize(
    ("text", "confidence"),
    [
        ("かた", 0.40),
        ("かさ", 0.40),
        ("さく", 0.40),
        ("ぽん", 0.40),
        ("ちゅ", 0.45),
        ("ぽんぽん", 0.85),
    ],
)
def test_asmr_preserves_whispered_real_words_and_ponpon(text: str, confidence: float) -> None:
    """[MEDIUM-11] Whispered real Japanese lexical words and ぽんぽん must not be deleted."""
    assert (
        is_hallucination(text, operating_mode=OperatingMode.ASMR, confidence=confidence)
        is False
    )


@pytest.mark.parametrize(
    "noise",
    [
        "しーしーしー",
        "ざーざーざー",
        "ぷつぷつぷつ",
        "ぱちぱちぱち",
        "こつこつこつ",
        "すーすーすー",
    ],
)
def test_asmr_still_filters_unambiguous_trigger_loops(noise: str) -> None:
    assert is_hallucination(noise, operating_mode=OperatingMode.ASMR, confidence=0.80) is True
