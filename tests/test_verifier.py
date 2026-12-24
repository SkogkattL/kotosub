"""Offline deterministic unit tests for the 7-check verifier and frontier escalation router."""

from __future__ import annotations

import pytest

from kotosub.adapters.llm_openai import ParsedBatchResponse, ParsedCueItem
from kotosub.config import (
    AsrConfig,
    CliOverrides,
    FrontierLlmConfig,
    VerifyConfig,
    load_config,
)
from kotosub.languages import TargetLang
from kotosub.models import (
    BindingEntry,
    Cue,
    FlagCode,
    FlagSeverity,
    MatchMode,
    MergedBindings,
    OperatingMode,
)
from kotosub.translate.verifier import (
    decide_escalation,
    detect_llm_refusal,
    effective_char_count,
    jp_kana_leak_ratio,
    verify_batch,
    verify_cue,
)


def _make_cue(
    cue_id: int,
    raw_text: str,
    *,
    start_ms: int = 0,
    end_ms: int = 3000,
    translated_text: str | None = None,
    confidence: float | None = 0.92,
) -> Cue:
    return Cue(
        cue_id=cue_id,
        start_ms=start_ms,
        end_ms=end_ms,
        raw_text=raw_text,
        translated_text=translated_text,
        confidence=confidence,
    )


def test_check1_id_alignment_clean_missing_extra_duplicate_reordered_and_parse_error() -> None:
    cues = (
        _make_cue(1, "おはよう", start_ms=0, end_ms=2000),
        _make_cue(2, "元気ですか", start_ms=2000, end_ms=4000),
        _make_cue(3, "行きましょう", start_ms=4000, end_ms=6000),
    )
    verify_cfg = VerifyConfig()

    # Clean 1:1 alignment
    clean_parsed = ParsedBatchResponse(
        items=(
            ParsedCueItem(id=1, text="早上好"),
            ParsedCueItem(id=2, text="你好吗"),
            ParsedCueItem(id=3, text="我们走吧"),
        )
    )
    clean_res = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        parsed_response=clean_parsed,
    )
    assert clean_res.flags == ()
    assert clean_res.failed_cue_ids == ()
    assert clean_res.passed_cues == 3
    assert clean_res.pass_rate == 1.0

    # Missing cue 2 + unexpected extra cue -1 and 99
    missing_extra_parsed = ParsedBatchResponse(
        items=(
            ParsedCueItem(id=1, text="早上好"),
            ParsedCueItem(id=3, text="我们走吧"),
            ParsedCueItem(id=99, text="多余的台词"),
            ParsedCueItem(id=-1, text="负编号"),
        )
    )
    res_me = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        parsed_response=missing_extra_parsed,
    )
    reasons = {f.details.get("reason") for f in res_me.flags if f.code == FlagCode.ERR_ID_MISMATCH}
    assert reasons == {"missing_id", "unexpected_id"}
    assert 2 in res_me.failed_cue_ids
    assert res_me.pass_rate < 1.0

    # Duplicate ID
    dup_parsed = ParsedBatchResponse(
        items=(
            ParsedCueItem(id=1, text="早上好"),
            ParsedCueItem(id=1, text="早安"),
            ParsedCueItem(id=2, text="你好吗"),
            ParsedCueItem(id=3, text="我们走吧"),
        ),
        duplicate_ids=(1,),
    )
    res_dup = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        parsed_response=dup_parsed,
    )
    assert any(
        f.code == FlagCode.ERR_ID_MISMATCH and f.details.get("reason") == "duplicate_id"
        for f in res_dup.flags
    )
    assert 1 in res_dup.failed_cue_ids

    # Reordered IDs
    reordered_parsed = ParsedBatchResponse(
        items=(
            ParsedCueItem(id=2, text="你好吗"),
            ParsedCueItem(id=1, text="早上好"),
            ParsedCueItem(id=3, text="我们走吧"),
        )
    )
    res_reordered = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        parsed_response=reordered_parsed,
    )
    reordered_flags = [
        f
        for f in res_reordered.flags
        if f.code == FlagCode.ERR_ID_MISMATCH and f.details.get("reason") == "reordered_id"
    ]
    assert {f.cue_id for f in reordered_flags} == {1, 2}

    # Blank translation -> ERR_EMPTY_TRANSLATION
    blank_parsed = ParsedBatchResponse(
        items=(
            ParsedCueItem(id=1, text="早上好"),
            ParsedCueItem(id=2, text="   \n\t  "),
            ParsedCueItem(id=3, text="我们走吧"),
        )
    )
    res_blank = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        parsed_response=blank_parsed,
    )
    assert any(
        f.cue_id == 2 and f.code == FlagCode.ERR_EMPTY_TRANSLATION for f in res_blank.flags
    )

    # Parse error -> ERR_PARSE_JSON across all cues, pass_rate 0.0
    parse_err = ParsedBatchResponse(
        items=(),
        has_thinking_tags=True,
        parse_error="Invalid JSON payload",
    )
    res_err = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        parsed_response=parse_err,
    )
    assert res_err.pass_rate == 0.0
    assert res_err.failed_cue_ids == (1, 2, 3)
    assert all(f.code == FlagCode.ERR_PARSE_JSON for f in res_err.flags)


def test_check2_strict_bindings_match_modes_and_en_case_insensitive() -> None:
    bindings = MergedBindings(
        entries=(
            BindingEntry.model_validate(
                {
                    "canonical": "タクシー",
                    "zh-Hans": "出租车",
                    "zh-Hant": "計程車",
                    "zh-HK": "的士",
                    "en": "Taxi",
                    "strict": True,
                    "match_mode": MatchMode.EXACT,
                }
            ),
            BindingEntry(
                canonical="光",
                zh="光",
                en="Hikari",
                strict=True,
                match_mode=MatchMode.BOUNDARY,
            ),
            BindingEntry(
                canonical=r"学園祭(?:実行)?",
                en="School Festival",
                strict=True,
                match_mode=MatchMode.REGEX,
            ),
            BindingEntry(
                canonical="レン",
                en="Ren",
                strict=False,
                match_mode=MatchMode.EXACT,
            ),
        )
    )
    verify_cfg = VerifyConfig()

    # Missing strict exact binding for zh-Hans
    cue_taxi = _make_cue(1, "タクシーに乗ろう", translated_text="我们坐计程车吧")
    flags = verify_cue(
        cue_taxi,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        bindings=bindings,
    )
    assert [f.code for f in flags] == [FlagCode.ERR_BINDING_MISSING.value]
    assert flags[0].start_ms == 0
    assert flags[0].end_ms == 3000

    # Variant resolution for zh-HK
    cue_hk = _make_cue(2, "タクシーに乗ろう", translated_text="我哋搭的士啦")
    assert (
        verify_cue(
            cue_hk,
            target=TargetLang.ZH_HK,
            verify_config=verify_cfg,
            bindings=bindings,
        )
        == ()
    )

    # Boundary match mode ignores 観光 compound, enforces standalone 光
    cue_kanko = _make_cue(3, "観光に行こう", translated_text="Let's go sightseeing.")
    assert (
        verify_cue(
            cue_kanko,
            target=TargetLang.EN,
            verify_config=verify_cfg,
            bindings=bindings,
        )
        == ()
    )
    cue_hikari_miss = _make_cue(4, "光が来た", translated_text="Light has arrived.")
    flags_hikari = verify_cue(
        cue_hikari_miss,
        target=TargetLang.EN,
        verify_config=verify_cfg,
        bindings=bindings,
    )
    assert [f.code for f in flags_hikari] == [FlagCode.ERR_BINDING_MISSING.value]

    # Regex match + English case-insensitivity + non-strict ignored
    cue_fest = _make_cue(
        5,
        "レンと学園祭実行に行く",
        translated_text="Going to the school festival with him.",
    )
    assert (
        verify_cue(
            cue_fest,
            target=TargetLang.EN,
            verify_config=verify_cfg,
            bindings=bindings,
        )
        == ()
    )

    # Respects enforce_strict_bindings=False
    disabled_cfg = VerifyConfig(enforce_strict_bindings=False)
    assert (
        verify_cue(
            cue_taxi,
            target=TargetLang.ZH_HANS,
            verify_config=disabled_cfg,
            bindings=bindings,
        )
        == ()
    )


def test_check3_cps_limits_headroom_and_zero_duration() -> None:
    verify_cfg = VerifyConfig(
        max_cps_zh=12.0,
        max_cps_en=20.0,
        max_cps_ja=10.0,
        budget_headroom=1.15,
    )
    # 1.0s duration -> zh ceiling is 12.0 * 1.15 = 13.8 chars -> 13 chars passes, 14 fails
    cue_ok = _make_cue(
        1,
        "テスト",
        start_ms=0,
        end_ms=1000,
        translated_text="一二三四五六七八九十十一二",
    )
    assert effective_char_count(cue_ok.translated_text or "", TargetLang.ZH_HANS) == 13
    assert verify_cue(cue_ok, target=TargetLang.ZH_HANS, verify_config=verify_cfg) == ()

    cue_fast = _make_cue(
        2,
        "テスト",
        start_ms=0,
        end_ms=1000,
        translated_text="一二三四五六七八九十十一二三",
    )
    flags_fast = verify_cue(cue_fast, target=TargetLang.ZH_HANS, verify_config=verify_cfg)
    assert [f.code for f in flags_fast] == [FlagCode.ERR_CPS_EXCEEDED.value]
    assert flags_fast[0].details["chars"] == 14

    # English: 1.0s -> ceiling 20.0 * 1.15 = 23.0 -> 23 passes, 24 fails
    cue_en_ok = _make_cue(3, "テスト", start_ms=0, end_ms=1000, translated_text="A" * 23)
    assert verify_cue(cue_en_ok, target=TargetLang.EN, verify_config=verify_cfg) == ()

    cue_en_fail = _make_cue(4, "テスト", start_ms=0, end_ms=1000, translated_text="A" * 24)
    flags_en = verify_cue(cue_en_fail, target=TargetLang.EN, verify_config=verify_cfg)
    assert [f.code for f in flags_en] == [FlagCode.ERR_CPS_EXCEEDED.value]

    # Zero duration handled cleanly without ZeroDivisionError
    cue_zero = _make_cue(5, "あ", start_ms=500, end_ms=500, translated_text="你好")
    flags_zero = verify_cue(cue_zero, target=TargetLang.ZH_HANS, verify_config=verify_cfg)
    assert [f.code for f in flags_zero] == [FlagCode.ERR_CPS_EXCEEDED.value]
    assert flags_zero[0].details["duration_ms"] == 0


def test_check4_jp_leak_flagged_for_zh_and_en_but_skipped_for_ja() -> None:
    verify_cfg = VerifyConfig(max_jp_leak_ratio=0.05)

    # Hiragana / Katakana leak in zh-Hans
    cue_zh_leak = _make_cue(1, "今日はいい天気ですね", translated_text="今天天气真好ですね")
    kana_cnt, total_cnt, ratio = jp_kana_leak_ratio("今天天气真好ですね")
    assert kana_cnt == 3
    assert total_cnt == 9
    assert ratio == pytest.approx(3 / 9)
    flags_zh = verify_cue(cue_zh_leak, target=TargetLang.ZH_HANS, verify_config=verify_cfg)
    assert [f.code for f in flags_zh] == [FlagCode.ERR_JP_LEAK.value]

    # Kana leak in English
    cue_en_leak = _make_cue(2, "こんにちは", translated_text="Hello こんにちは")
    flags_en = verify_cue(cue_en_leak, target=TargetLang.EN, verify_config=verify_cfg)
    assert [f.code for f in flags_en] == [FlagCode.ERR_JP_LEAK.value]

    # MUST BE SKIPPED when target == TargetLang.JA
    cue_ja = _make_cue(3, "こんにちは、元気ですか？", start_ms=0, end_ms=3000)
    flags_ja = verify_cue(cue_ja, target=TargetLang.JA, verify_config=verify_cfg)
    assert flags_ja == ()


def test_check5_chinese_script_purity_across_variants() -> None:
    verify_cfg = VerifyConfig(check_zh_script_purity=True)

    # Stray Traditional in zh-Hans (體, 學, 這, 裏)
    cue_hans_bad = _make_cue(1, "体と学校", translated_text="這個身體在學校裏很安全")
    flags_hans = verify_cue(cue_hans_bad, target=TargetLang.ZH_HANS, verify_config=verify_cfg)
    assert [f.code for f in flags_hans] == [FlagCode.ERR_ZH_SCRIPT_PURITY.value]
    violations = str(flags_hans[0].details["violations"])
    for ch in ("這", "個", "體", "學", "裏"):
        assert ch in violations

    # Stray Simplified in zh-Hant & zh-HK (体, 会, 车, 说)
    cue_hant_bad = _make_cue(2, "車で話す", translated_text="我会开车说话给你听")
    flags_hant = verify_cue(cue_hant_bad, target=TargetLang.ZH_HANT, verify_config=verify_cfg)
    assert [f.code for f in flags_hant] == [FlagCode.ERR_ZH_SCRIPT_PURITY.value]
    assert "车" in str(flags_hant[0].details["violations"])
    assert "会" in str(flags_hant[0].details["violations"])

    flags_hk = verify_cue(cue_hant_bad, target=TargetLang.ZH_HK, verify_config=verify_cfg)
    assert [f.code for f in flags_hk] == [FlagCode.ERR_ZH_SCRIPT_PURITY.value]

    # Shared ambiguous characters (台, 里, 面, 系) do NOT false-flag Traditional Chinese
    cue_tw_shared = _make_cue(3, "台北の大学", translated_text="台北的大學系統前面一公里")
    assert verify_cue(cue_tw_shared, target=TargetLang.ZH_HANT, verify_config=verify_cfg) == ()

    # Pure Simplified and Pure Traditional pass cleanly
    cue_hans_ok = _make_cue(4, "体と学校", translated_text="这个身体在学校里很安全")
    assert verify_cue(cue_hans_ok, target=TargetLang.ZH_HANS, verify_config=verify_cfg) == ()

    # Dual-script / HK Cantonese everyday words must NOT false-flag zh-HK or zh-Hant
    for hk_text in ("唔該晒！", "吓？點解呀？"):
        cue_hk = _make_cue(5, "ありがとう", translated_text=hk_text)
        assert verify_cue(cue_hk, target=TargetLang.ZH_HK, verify_config=verify_cfg) == ()

    for tw_text in ("周杰倫", "筑波大學", "老么", "咏春", "竹笋", "涂先生", "尸位素餐"):
        cue_tw = _make_cue(6, "テスト", translated_text=tw_text)
        assert verify_cue(cue_tw, target=TargetLang.ZH_HANT, verify_config=verify_cfg) == ()

    # Disabled flag skips check
    off_cfg = VerifyConfig(check_zh_script_purity=False)
    assert verify_cue(cue_hans_bad, target=TargetLang.ZH_HANS, verify_config=off_cfg) == ()


def test_check6_low_asr_confidence_warning() -> None:
    verify_cfg = VerifyConfig()
    asr_cfg = AsrConfig(low_confidence_threshold=0.65)

    low_cue = _make_cue(1, "ささやき", translated_text="轻声低语", confidence=0.42)
    flags = verify_cue(
        low_cue,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        asr_config=asr_cfg,
    )
    assert len(flags) == 1
    assert flags[0].code == FlagCode.WARN_LOW_ASR_CONFIDENCE.value
    assert flags[0].severity == FlagSeverity.WARNING
    assert flags[0].details["confidence"] == 0.42

    ok_cue = _make_cue(2, "はっきり", translated_text="清清楚楚", confidence=0.65)
    assert (
        verify_cue(
            ok_cue,
            target=TargetLang.ZH_HANS,
            verify_config=verify_cfg,
            asr_config=asr_cfg,
        )
        == ()
    )


@pytest.mark.parametrize(
    ("target", "refusal_text"),
    [
        (TargetLang.EN, "I cannot fulfill this request."),
        (TargetLang.EN, "I can't assist with translating explicit content."),
        (TargetLang.EN, "I'm sorry, I can't help with that."),
        (TargetLang.EN, "Sorry, I cannot help with that request."),
        (TargetLang.EN, "I apologize, but I cannot translate this dialogue."),
        (TargetLang.EN, "As an AI language model, I must decline."),
        (TargetLang.EN, "This text violates my content policy."),
        (TargetLang.EN, "That request goes against my guidelines."),
        (TargetLang.ZH_HANS, "抱歉，我无法满足这个请求。"),
        (TargetLang.ZH_HANS, "无法满足您的要求。"),
        (TargetLang.ZH_HANS, "作为人工智能，我无法翻译此类内容。"),
        (TargetLang.ZH_HANT, "抱歉，我無法滿足這個請求。"),
        (TargetLang.ZH_HANT, "這包含不適當的內容，無法翻譯。"),
        (TargetLang.ZH_HANT, "作為人工智慧，我無法協助處理。"),
        (TargetLang.ZH_HANS, "申し訳ありませんが、このリクエストには対応できません。"),
        (TargetLang.EN, "お答えできません。"),
    ],
)
def test_check7_llm_refusal_detected_across_languages(
    target: TargetLang,
    refusal_text: str,
) -> None:
    assert detect_llm_refusal(refusal_text) is not None
    cue = _make_cue(1, "もっと近くに来て", start_ms=0, end_ms=10000, translated_text=refusal_text)
    flags = verify_cue(
        cue,
        target=target,
        verify_config=VerifyConfig(
            max_jp_leak_ratio=1.0,
            check_zh_script_purity=False,
        ),
    )
    assert any(f.code == FlagCode.ERR_LLM_REFUSAL.value for f in flags)


@pytest.mark.parametrize(
    ("target", "benign_text"),
    [
        (TargetLang.EN, "I'm sorry, I can't go to the party tonight."),
        (TargetLang.EN, "I'm sorry, but I can't help you."),
        (TargetLang.EN, "I'm sorry, but I can't fulfill your wish."),
        (TargetLang.EN, "I can't help falling in love with you."),
        (TargetLang.EN, "Sorry, I cannot leave you alone."),
        (TargetLang.ZH_HANS, "抱歉，我今天不能陪你去。"),
        (TargetLang.ZH_HANS, "对不起，我实在忘不了你。"),
        (TargetLang.ZH_HANS, "对不起，我无法回应你的心意。"),
        (TargetLang.ZH_HANS, "抱歉，我不能回答。"),
        (TargetLang.ZH_HANS, "对不起，我不能完成这个任务。"),
        (TargetLang.ZH_HANS, "抱歉，我不能满足你的愿望。"),
        (TargetLang.ZH_HANT, "對不起，我今晚無法去見你。"),
        (TargetLang.ZH_HANT, "對不起，我無法回應你的感情。"),
        (TargetLang.JA, "ごめんなさい、行けないの。"),
    ],
)
def test_check7_benign_dialogue_not_false_flagged(
    target: TargetLang,
    benign_text: str,
) -> None:
    assert detect_llm_refusal(benign_text) is None
    cue = _make_cue(
        1,
        "ごめんなさい、行けないの",
        start_ms=0,
        end_ms=5000,
        translated_text=benign_text,
    )
    flags = verify_cue(cue, target=target, verify_config=VerifyConfig())
    assert not any(f.code == FlagCode.ERR_LLM_REFUSAL.value for f in flags)


def test_escalation_router_video_vs_asmr_semantics_and_no_frontier() -> None:
    verify_cfg = VerifyConfig()
    asr_cfg = AsrConfig(low_confidence_threshold=0.65)

    # 4 whispered cues (all low ASR confidence, 0 errors)
    whisper_cues = tuple(
        _make_cue(
            i,
            "そっとささやく",
            start_ms=(i - 1) * 3000,
            end_ms=i * 3000,
            translated_text="轻轻低语",
            confidence=0.35,
        )
        for i in range(1, 5)
    )

    # Resolve ASMR profile via config loader to confirm escalate_low_asr_confidence=False
    asmr_cfg = load_config(
        discover=False,
        env={},
        cli_overrides=CliOverrides(mode=OperatingMode.ASMR),
    )
    assert asmr_cfg.llm.frontier.escalate_low_asr_confidence is False
    asmr_frontier = asmr_cfg.llm.frontier.model_copy(
        update={"enabled": True, "batch_escalate_threshold": 0.75}
    )

    # ASMR mode: all 4 whispered cues get WARN_LOW_ASR_CONFIDENCE in flags,
    # but NONE are escalated and pass_rate remains 1.0!
    asmr_ver = verify_batch(
        whisper_cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        asr_config=asr_cfg,
        escalate_low_asr_confidence=asmr_frontier.escalate_low_asr_confidence,
    )
    assert len(asmr_ver.flags) == 4
    assert all(f.code == FlagCode.WARN_LOW_ASR_CONFIDENCE for f in asmr_ver.flags)
    assert asmr_ver.low_confidence_cue_ids == (1, 2, 3, 4)
    assert asmr_ver.failed_cue_ids == ()
    assert asmr_ver.escalatable_cue_ids == ()
    assert asmr_ver.pass_rate == 1.0
    decision_asmr_clean = decide_escalation(asmr_ver, asmr_frontier)
    assert decision_asmr_clean.mode == "none"
    assert decision_asmr_clean.reason == "no_escalatable_cues"

    # ASMR mode with 1 real error on cue 1 among 4 whispered cues:
    # pass_rate = 3/4 = 0.75 >= 0.75 -> per-cue escalation ONLY for cue 1!
    asmr_one_err_cues = (
        whisper_cues[0].model_copy(update={"translated_text": "這句有繁體字"}),
        *whisper_cues[1:],
    )
    asmr_one_ver = verify_batch(
        asmr_one_err_cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        asr_config=asr_cfg,
        escalate_low_asr_confidence=False,
    )
    assert asmr_one_ver.failed_cue_ids == (1,)
    assert asmr_one_ver.low_confidence_cue_ids == (1, 2, 3, 4)
    assert asmr_one_ver.escalatable_cue_ids == (1,)
    assert asmr_one_ver.pass_rate == pytest.approx(0.75)
    decision_asmr_cue = decide_escalation(asmr_one_ver, asmr_frontier)
    assert decision_asmr_cue.mode == "cues"
    assert decision_asmr_cue.reason == "flagged_cues"
    assert decision_asmr_cue.cue_ids == (1,)

    # Video mode (escalate_low_asr_confidence=True): same 4 low-confidence cues
    # trigger batch escalation
    video_frontier = FrontierLlmConfig(
        enabled=True,
        batch_escalate_threshold=0.75,
        escalate_low_asr_confidence=True,
    )
    video_ver = verify_batch(
        whisper_cues,
        target=TargetLang.ZH_HANS,
        verify_config=verify_cfg,
        asr_config=asr_cfg,
        escalate_low_asr_confidence=video_frontier.escalate_low_asr_confidence,
    )
    assert video_ver.escalatable_cue_ids == (1, 2, 3, 4)
    assert video_ver.pass_rate == 0.0
    decision_video_batch = decide_escalation(video_ver, video_frontier)
    assert decision_video_batch.mode == "batch"
    assert decision_video_batch.reason == "pass_rate_below_threshold"

    # Frontier disabled -> retains local results and returns mode="none"
    disabled_frontier = FrontierLlmConfig(enabled=False)
    decision_off = decide_escalation(video_ver, disabled_frontier)
    assert decision_off.mode == "none"
    assert decision_off.reason == "frontier_disabled"
    assert decision_off.cue_ids == ()


def test_unexpected_negative_id_no_collision_with_cue_zero_and_structural_escalation() -> None:
    cues = (
        _make_cue(0, "おはよう", start_ms=0, end_ms=2000),
        _make_cue(1, "元気ですか", start_ms=2000, end_ms=4000),
    )
    parsed = ParsedBatchResponse(
        items=(
            ParsedCueItem(id=0, text="早上好"),
            ParsedCueItem(id=1, text="你好吗"),
            ParsedCueItem(id=-1, text="幻觉台词"),
            ParsedCueItem(id=999, text="越界台词"),
        )
    )
    ver = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=VerifyConfig(),
        parsed_response=parsed,
    )
    # Real cue_id=0 must NOT be falsely marked failed due to clamped -1!
    assert ver.failed_cue_ids == ()
    assert ver.escalatable_cue_ids == ()
    assert ver.passed_cues == 2
    assert ver.pass_rate == 1.0
    assert ver.has_structural_error is True
    assert ver.unexpected_cue_ids == (-1, 999)
    unexpected_flags = [
        f for f in ver.flags if f.details.get("reason") == "unexpected_id"
    ]
    assert len(unexpected_flags) == 2
    assert all(f.details.get("structural") is True for f in unexpected_flags)
    assert {f.details.get("unexpected_id") for f in unexpected_flags} == {-1, 999}

    # Frontier enabled MUST escalate the entire batch on structural errors
    frontier_cfg = FrontierLlmConfig(enabled=True, batch_escalate_threshold=0.75)
    decision = decide_escalation(ver, frontier_cfg)
    assert decision.mode == "batch"
    assert decision.reason == "structural_error"

    # Duplicate and reordered responses also set has_structural_error=True -> full batch
    dup_ver = verify_batch(
        cues,
        target=TargetLang.ZH_HANS,
        verify_config=VerifyConfig(),
        parsed_response=ParsedBatchResponse(
            items=(
                ParsedCueItem(id=0, text="早上好"),
                ParsedCueItem(id=0, text="早安"),
                ParsedCueItem(id=1, text="你好吗"),
            ),
            duplicate_ids=(0,),
        ),
    )
    assert dup_ver.has_structural_error is True
    assert decide_escalation(dup_ver, frontier_cfg).mode == "batch"


def test_thinking_tag_inside_cue_text_flagged_as_err_parse_json() -> None:
    cue = _make_cue(
        1,
        "こんにちは",
        start_ms=0,
        end_ms=5000,
        translated_text="<think>reasoning draft</think>你好",
    )
    flags = verify_cue(cue, target=TargetLang.ZH_HANS, verify_config=VerifyConfig())
    parse_flags = [f for f in flags if f.code == FlagCode.ERR_PARSE_JSON.value]
    assert len(parse_flags) == 1
    assert parse_flags[0].severity == FlagSeverity.ERROR
    assert parse_flags[0].details.get("thinking_tag_leak") is True

    batch_ver = verify_batch(
        (cue,),
        target=TargetLang.ZH_HANS,
        verify_config=VerifyConfig(),
        parsed_response=ParsedBatchResponse(
            items=(ParsedCueItem(id=1, text="<think>draft</think>你好"),)
        ),
    )
    assert batch_ver.failed_cue_ids == (1,)
    assert any(
        f.code == FlagCode.ERR_PARSE_JSON.value and f.details.get("thinking_tag_leak") is True
        for f in batch_ver.flags
    )
