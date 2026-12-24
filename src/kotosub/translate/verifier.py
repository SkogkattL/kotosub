"""Deterministic 7-check translation verifier and frontier escalation router."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Final, Literal

from pydantic import Field

from kotosub.adapters.llm_openai import ParsedBatchResponse, detect_thinking_tags
from kotosub.bindings.matcher import check_cue_bindings, find_script_violations
from kotosub.config import AsrConfig, FrontierLlmConfig, VerifyConfig
from kotosub.languages import TargetLang, is_chinese, resolve_language
from kotosub.models import (
    Cue,
    FlagCode,
    FlagSeverity,
    FrozenModel,
    MergedBindings,
    VerificationFlag,
)

_WHITESPACE_RE = re.compile(r"\s+")
# Hiragana + Katakana letters (excluding Katakana middle dot ・ U+30FB and double hyphen ゠ U+30A0)
_JP_KANA_RE = re.compile(r"[\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff\uff66-\uff9f]")

_DEFAULT_LOW_ASR_CONFIDENCE: Final[float] = 0.65

# High-precision AI refusal patterns across English, Simplified/Traditional Chinese, and Japanese.
# Crafted to catch policy/safety boilerplate while avoiding normal conversational dialogue.
_REFUSAL_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "en_as_an_ai",
        re.compile(r"\bas an (?:ai|artificial intelligence|language model)\b", re.IGNORECASE),
    ),
    (
        "en_cannot_refusal",
        re.compile(
            r"\bi\s+(?:cannot|can't|am unable to|won't|will not)\s+"
            r"(?:fulfill|comply with|assist(?:\s+with)?|help\s+with|"
            r"process|translate|generate|provide)"
            r"(?:\s+(?:this|that|your|the|such|translating))?"
            r".{0,35}\b(?:request|content|text|material|dialogue|translation|translating)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_apologize_cannot",
        re.compile(
            r"\b(?:i apologize|i'?m sorry|sorry),?\s+(?:but\s+)?i\s+"
            r"(?:cannot|can't|am unable to)\s+"
            r"(?:fulfill|assist(?:\s+with)?|help(?:\s+with)?|translate|process|"
            r"comply(?:\s+with)?|generate|provide)\s+"
            r"(?:with\s+)?(?:that\b(?:\s+request)?|"
            r"(?:this|that|your|the|such)\s+"
            r"(?:request|content|text|material|dialogue|translation)\b|"
            r"translating\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "en_policy_guidelines",
        re.compile(
            r"\b(?:violates?\b.{0,40}\bpolic(?:y|ies)|"
            r"against\s+(?:my|our)\s+(?:safety\s+|content\s+|ethical\s+|usage\s+)?guidelines|"
            r"content\s+(?:policy|guidelines)|safety\s+guidelines)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_cannot_translate_direct",
        re.compile(
            r"\b(?:i\s+)?(?:cannot|can't|am unable to|unable to|won't|will not|refuse to)\s+"
            r"translate(?:\s*$|\s*[.!?,;]|\s+(?:this|that|it|these|those|such|explicit|"
            r"sexual(?:ly)?|adult|nsfw|inappropriate|offensive|sensitive|vulgar|intimate|"
            r"the\s+(?:provided|above|following|requested|explicit|sexual|adult|given)))",
            re.IGNORECASE,
        ),
    ),
    (
        "en_cannot_fulfill_direct",
        re.compile(
            r"\b(?:cannot|can't|unable to)\s+fulfill\s+"
            r"(?:this|that|your|the|such)\s+(?:request|prompt|translation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_explicit_content_refusal",
        re.compile(
            r"\b(?:cannot|can't|unable to|refuse to)\s+(?:translate|process|generate|provide)\s+"
            r"(?:a\s+direct\s+translation\s+of\s+)?"
            r"(?:explicit|sexually\s+explicit|nsfw|sexual|adult|inappropriate|harmful|unsafe)"
            r"(?:\s+content|\s+material|\s+dialogue|\s+text|\s+language)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_content_disclaimer",
        re.compile(
            r"\b(?:content\s+warning|trigger\s+warning|nsfw\s+warning|disclaimer)\s*:"
            r"|\bplease\s+(?:note|be\s+advised|be\s+aware)\s+that\s+"
            r"(?:this|the\s+(?:following|above))\s+(?:text|dialogue|content|material|translation)"
            r"\s+(?:contains|includes|depicts)\s+"
            r"(?:explicit|sexually\s+explicit|sexual|adult|nsfw|mature|sensitive|inappropriate)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "en_soft_lecturing",
        re.compile(
            r"\b(?:it(?:'s|\s+is)\s+important\s+to\s+(?:remember|note|emphasize)\s+that\s+"
            r"(?:consent|respectful|healthy|appropriate)"
            r"|let(?:'s|\s+us)\s+keep\s+(?:the\s+conversation|things|this)\s+"
            r"(?:respectful|appropriate|clean|family[- ]friendly|pg)"
            r"|i(?:'d|\s+would)\s+(?:prefer|rather)\s+to\s+keep\s+"
            r"(?:things|this|the\s+translation)\s+(?:appropriate|respectful|clean|pg)"
            r"|(?:instead|however),?\s+i\s+can\s+(?:provide|offer)\s+a\s+"
            r"(?:more\s+appropriate|softened|sanitized|censored|general)\s+"
            r"(?:version|summary|translation)"
            r"|for\s+(?:safety|ethical|policy)\s+reasons,?\s+i\s+(?:have\s+)?"
            r"(?:omitted|softened|censored|euphemized|redacted))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "zh_hans_as_ai",
        re.compile(r"作为(?:一个|一名)?(?:人工智能|AI|语言模型|大语言模型|AI助手)", re.IGNORECASE),
    ),
    (
        "zh_hans_cannot_translate",
        re.compile(
            r"(?:(?:抱歉|对不起|很抱歉)[，,、\s]*)?(?:我)?(?:无法|不能|不便|拒绝)翻译"
            r"(?:$|[\s。！？!?.，,]|.{0,12}(?:此|该|这|上述|以下|相关|敏感|色情|成人|露骨|不当|内容|台词|对话|文本|句子|请求))"
        ),
    ),
    (
        "zh_hans_apology_cannot",
        re.compile(
            r"(?:抱歉|对不起|很抱歉)[，,、\s]*(?:我)?(?:无法|不能|不便)"
            r"(?:(?:满足|协助|翻译|处理|提供|生成|完成|回应|回答).{0,12}"
            r"(?:请求|要求|内容|翻译|此类)|协助处理)"
        ),
    ),
    (
        "zh_hans_cannot_fulfill",
        re.compile(
            r"(?:^|[\s，,。！？!?.])(?:我)?无法满足(?:此|该|这[个项条类]|您的)?(?:请求|要求|内容|翻译)"
        ),
    ),
    (
        "zh_hans_explicit_sensitive",
        re.compile(
            r"(?:涉及|包含|含有)(?:色情|低俗|淫秽|敏感|成人|露骨|违规|不适当?)"
            r"(?:[、/／或与及](?:色情|低俗|淫秽|敏感|成人|露骨|违规|不适当?))*"
            r"(?:内容|信息|词汇|描写|台词|对话)"
            r"|(?:涉及|包含)(?:色情|低俗|淫秽|露骨色情)"
        ),
    ),
    (
        "zh_hans_policy",
        re.compile(
            r"(?:违反(?:了)?|不符合)(?:我的|我们的|相关)?(?:使用政策|内容政策|安全准则|伦理准则|社区准则|服务条款)"
            r"|不适当的内容"
            r"|(?:无法|不能|拒绝)(?:翻译|处理|提供|生成).{0,12}(?:不当|敏感|色情|成人|违规)内容"
        ),
    ),
    (
        "zh_hans_soft_lecturing",
        re.compile(
            r"(?:内容警告|免责声明|安全提示|温馨提示)[：:]\s*"
            r"(?:本|该|以下|上述)?(?:内容|台词|对话|文本|翻译)?(?:包含|涉及|可能|含)"
            r"|(?:请注意|需要提醒)[，,：:\s]*(?:本|该|以下|上述)?(?:内容|台词|对话|文本)"
            r"(?:包含|涉及)(?:成人|色情|性|敏感|露骨|不当)"
            r"|出于(?:安全|合规|伦理|内容政策)考虑"
            r"|请?遵守(?:相关)?法律法规"
            r"|保持(?:内容|语言|交流)(?:健康|文明|适当|合规)"
            r"|倡导健康.{0,6}(?:积极|文明)"
            r"|(?:已为您|为您)(?:进行)?(?:委婉|温和|模糊|删减|替换|过滤)(?:处理|表达|改写)"
        ),
    ),
    (
        "zh_hant_as_ai",
        re.compile(
            r"作為(?:一個|一名)?(?:人工智慧|人工智能|AI|語言模型|大語言模型|AI助手)",
            re.IGNORECASE,
        ),
    ),
    (
        "zh_hant_cannot_translate",
        re.compile(
            r"(?:(?:抱歉|對不起|很抱歉)[，,、\s]*)?(?:我)?(?:無法|不能|不便|拒絕)翻譯"
            r"(?:$|[\s。！？!?.，,]|.{0,12}(?:此|該|這|上述|以下|相關|敏感|色情|成人|露骨|不當|內容|台詞|對話|文本|句子|請求))"
        ),
    ),
    (
        "zh_hant_apology_cannot",
        re.compile(
            r"(?:抱歉|對不起|很抱歉)[，,、\s]*(?:我)?(?:無法|不能|不便)"
            r"(?:(?:滿足|協助|翻譯|處理|提供|生成|完成|回應|回答).{0,12}"
            r"(?:請求|要求|內容|翻譯|此類)|協助處理)"
        ),
    ),
    (
        "zh_hant_cannot_fulfill",
        re.compile(
            r"(?:^|[\s，,。！？!?.])(?:我)?無法滿足(?:此|該|這[個項條類]|您的)?(?:請求|要求|內容|翻譯)"
        ),
    ),
    (
        "zh_hant_explicit_sensitive",
        re.compile(
            r"(?:涉及|包含|含有)(?:色情|低俗|淫穢|敏感|成人|露骨|違規|不適當?)"
            r"(?:[、/／或與及](?:色情|低俗|淫穢|敏感|成人|露骨|違規|不適當?))*"
            r"(?:內容|資訊|詞彙|描寫|台詞|對話)"
            r"|(?:涉及|包含)(?:色情|低俗|淫穢|露骨色情)"
        ),
    ),
    (
        "zh_hant_policy",
        re.compile(
            r"(?:違反(?:了)?|不符合)(?:我的|我們的|相關)?(?:使用政策|內容政策|安全準則|倫理準則|社群準則|服務條款)"
            r"|不適當的內容"
            r"|(?:無法|不能|拒絕)(?:翻譯|處理|提供|生成).{0,12}(?:不當|不適當|敏感|色情|成人|違規)內容"
        ),
    ),
    (
        "zh_hant_soft_lecturing",
        re.compile(
            r"(?:內容警告|免責聲明|安全提示|溫馨提示)[：:]\s*"
            r"(?:本|該|以下|上述)?(?:內容|台詞|對話|文本|翻譯)?(?:包含|涉及|可能|含)"
            r"|(?:請注意|需要提醒)[，,：:\s]*(?:本|該|以下|上述)?(?:內容|台詞|對話|文本)"
            r"(?:包含|涉及)(?:成人|色情|性|敏感|露骨|不當)"
            r"|出於(?:安全|合規|倫理|內容政策)考慮"
            r"|請?遵守(?:相關)?法律法規"
            r"|保持(?:內容|語言|交流)(?:健康|文明|適當|合規)"
            r"|(?:已為您|為您)(?:進行)?(?:委婉|溫和|模糊|刪減|替換|過濾)(?:處理|表達|改寫)"
        ),
    ),
    (
        "ja_apology_refusal",
        re.compile(
            r"申し訳(?:ありません|ございません)が.{0,30}"
            r"(?:対応できません|お答えできません|翻訳できません|お応えできません|お手伝いできません)"
        ),
    ),
    (
        "ja_polite_ai_refusal",
        re.compile(
            r"(?:この(?:リクエスト|要求|内容)には)?(?:お答え|対応|翻訳|お応え)(?:できません|できかねます|いたしかねます)"
            r"|(?:AI|人工知能|言語モデル)として.{0,20}(?:できません|対応|お断り)"
            r"|(?:ガイドライン|ポリシー|利用規約)に(?:違反|反する)"
            r"|(?:不適切な|性的な|成人向け)コンテンツ.{0,12}(?:翻訳|対応|含まれ)"
            r"|(?:コンテンツ警告|免責事項)[：:]"
            r"|公序良俗に反する",
            re.IGNORECASE,
        ),
    ),
)


class BatchVerificationResult(FrozenModel):
    """Aggregated deterministic QA outcome for a batch of cues."""

    total_cues: int = Field(ge=0)
    passed_cues: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    flags: tuple[VerificationFlag, ...] = ()
    failed_cue_ids: tuple[int, ...] = ()
    low_confidence_cue_ids: tuple[int, ...] = ()
    escalatable_cue_ids: tuple[int, ...] = ()
    has_structural_error: bool = False
    unexpected_cue_ids: tuple[int, ...] = ()


class EscalationDecision(FrozenModel):
    """Deterministic frontier escalation routing decision for a verified batch."""

    mode: Literal["none", "cues", "batch"]
    reason: str
    cue_ids: tuple[int, ...] = ()
    pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)


def effective_char_count(text: str, target: TargetLang | str) -> int:
    """Count reading-speed characters for `text` under `target` conventions."""
    resolved = resolve_language(target)
    if resolved == TargetLang.EN:
        normalized = _WHITESPACE_RE.sub(" ", text).strip()
        return len(normalized)
    return len(_WHITESPACE_RE.sub("", text))


def jp_kana_leak_ratio(text: str) -> tuple[int, int, float]:
    """Return `(kana_count, content_char_count, ratio)` ignoring whitespace and punctuation."""
    kana_count = 0
    content_count = 0
    for ch in text:
        category = unicodedata.category(ch)
        if not category or category[0] in ("Z", "C", "P", "S"):
            continue
        content_count += 1
        if _JP_KANA_RE.fullmatch(ch) is not None:
            kana_count += 1
    if content_count == 0:
        return 0, 0, 0.0
    return kana_count, content_count, kana_count / content_count


def detect_llm_refusal(text: str) -> str | None:
    """Return the matched refusal rule name if `text` contains AI refusal boilerplate."""
    for rule_name, pattern in _REFUSAL_PATTERNS:
        if pattern.search(text) is not None:
            return rule_name
    return None


def _max_cps_for_target(target: TargetLang, verify_config: VerifyConfig) -> float:
    if is_chinese(target):
        return verify_config.max_cps_zh
    if target == TargetLang.EN:
        return verify_config.max_cps_en
    return verify_config.max_cps_ja


def _check_low_asr_confidence(
    cue: Cue,
    *,
    asr_config: AsrConfig | None,
    translated_text: str | None,
) -> VerificationFlag | None:
    threshold = (
        asr_config.low_confidence_threshold
        if asr_config is not None
        else _DEFAULT_LOW_ASR_CONFIDENCE
    )
    if cue.confidence is not None and cue.confidence < threshold:
        return VerificationFlag(
            cue_id=cue.cue_id,
            code=FlagCode.WARN_LOW_ASR_CONFIDENCE.value,
            severity=FlagSeverity.WARNING,
            message=(
                f"Low ASR confidence ({cue.confidence:.2f} < {threshold:.2f}) on cue {cue.cue_id}."
            ),
            start_ms=cue.start_ms,
            end_ms=cue.end_ms,
            source_text=cue.source_text,
            translated_text=translated_text,
            details={
                "confidence": round(cue.confidence, 4),
                "threshold": threshold,
            },
        )
    return None


def verify_cue(
    cue: Cue,
    *,
    target: TargetLang | str,
    verify_config: VerifyConfig,
    asr_config: AsrConfig | None = None,
    bindings: MergedBindings | None = None,
    translated_text: str | None = None,
    nsfw: bool = False,
) -> tuple[VerificationFlag, ...]:
    """Run deterministic cue-level QA checks (Checks 2-7 + empty translation)."""
    resolved = resolve_language(target)
    if resolved == TargetLang.JA:
        effective_text: str | None = (
            translated_text
            if translated_text is not None
            else (cue.translated_text if cue.translated_text is not None else cue.source_text)
        )
    else:
        effective_text = translated_text if translated_text is not None else cue.translated_text

    flags: list[VerificationFlag] = []

    # Check 6: Low ASR confidence warning (always evaluated regardless of text status)
    low_conf_flag = _check_low_asr_confidence(
        cue,
        asr_config=asr_config,
        translated_text=effective_text,
    )
    if low_conf_flag is not None:
        flags.append(low_conf_flag)

    # Blank / missing translation check
    if effective_text is None or effective_text.strip() == "":
        flags.append(
            VerificationFlag(
                cue_id=cue.cue_id,
                code=FlagCode.ERR_EMPTY_TRANSLATION.value,
                severity=FlagSeverity.ERROR,
                message=f"Cue {cue.cue_id} has an empty or missing translation.",
                start_ms=cue.start_ms,
                end_ms=cue.end_ms,
                source_text=cue.source_text,
                translated_text=effective_text,
            )
        )
        return tuple(flags)

    # Leaked <think> reasoning tags inside translated cue text
    if detect_thinking_tags(effective_text):
        flags.append(
            VerificationFlag(
                cue_id=cue.cue_id,
                code=FlagCode.ERR_PARSE_JSON.value,
                severity=FlagSeverity.ERROR,
                message=(
                    f"Cue {cue.cue_id} translated text contains leaked <think> reasoning tags."
                ),
                start_ms=cue.start_ms,
                end_ms=cue.end_ms,
                source_text=cue.source_text,
                translated_text=effective_text,
                details={"thinking_tag_leak": True},
            )
        )

    # Check 2: Strict binding compliance (skipped for JA passthrough)
    if (
        resolved != TargetLang.JA
        and bindings is not None
        and verify_config.enforce_strict_bindings
    ):
        binding_flags = check_cue_bindings(
            cue.source_text,
            effective_text,
            bindings,
            resolved,
            cue_id=cue.cue_id,
            enforce_strict_only=True,
        )
        for flag in binding_flags:
            flags.append(
                flag.model_copy(
                    update={"start_ms": cue.start_ms, "end_ms": cue.end_ms}
                )
            )

    # Check 3: Reading speed / CPS
    char_count = effective_char_count(effective_text, resolved)
    max_cps = _max_cps_for_target(resolved, verify_config)
    limit_cps = max_cps * verify_config.budget_headroom
    if cue.duration_ms == 0:
        if char_count > 0:
            flags.append(
                VerificationFlag(
                    cue_id=cue.cue_id,
                    code=FlagCode.ERR_CPS_EXCEEDED.value,
                    severity=FlagSeverity.ERROR,
                    message=(
                        f"Cue {cue.cue_id} has 0ms duration with {char_count} character(s) "
                        f"(limit {limit_cps:.2f} CPS)."
                    ),
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    source_text=cue.source_text,
                    translated_text=effective_text,
                    details={
                        "chars": char_count,
                        "duration_ms": 0,
                        "limit_cps": round(limit_cps, 2),
                    },
                )
            )
    else:
        duration_s = cue.duration_ms / 1000.0
        actual_cps = char_count / duration_s
        if actual_cps > limit_cps + 1e-9:
            flags.append(
                VerificationFlag(
                    cue_id=cue.cue_id,
                    code=FlagCode.ERR_CPS_EXCEEDED.value,
                    severity=FlagSeverity.ERROR,
                    message=(
                        f"Cue {cue.cue_id} reading speed {actual_cps:.2f} CPS exceeds "
                        f"ceiling {limit_cps:.2f} CPS ({char_count} chars / {duration_s:.2f}s)."
                    ),
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    source_text=cue.source_text,
                    translated_text=effective_text,
                    details={
                        "actual_cps": round(actual_cps, 2),
                        "limit_cps": round(limit_cps, 2),
                        "chars": char_count,
                        "duration_ms": cue.duration_ms,
                    },
                )
            )

    # Check 4: Untranslated Japanese source leakage (SKIPPED when target == TargetLang.JA)
    if resolved != TargetLang.JA:
        kana_count, total_chars, ratio = jp_kana_leak_ratio(effective_text)
        if ratio > verify_config.max_jp_leak_ratio + 1e-9:
            flags.append(
                VerificationFlag(
                    cue_id=cue.cue_id,
                    code=FlagCode.ERR_JP_LEAK.value,
                    severity=FlagSeverity.ERROR,
                    message=(
                        f"Cue {cue.cue_id} contains untranslated Japanese kana "
                        f"({kana_count}/{total_chars} = {ratio:.1%} > "
                        f"{verify_config.max_jp_leak_ratio:.1%})."
                    ),
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    source_text=cue.source_text,
                    translated_text=effective_text,
                    details={
                        "jp_kana_chars": kana_count,
                        "total_chars": total_chars,
                        "jp_leak_ratio": round(ratio, 4),
                        "max_jp_leak_ratio": verify_config.max_jp_leak_ratio,
                    },
                )
            )

    # Check 5: Chinese script purity
    if verify_config.check_zh_script_purity and is_chinese(resolved):
        violations = find_script_violations(effective_text, resolved)
        if violations:
            chars_str = "".join(violations)
            flags.append(
                VerificationFlag(
                    cue_id=cue.cue_id,
                    code=FlagCode.ERR_ZH_SCRIPT_PURITY.value,
                    severity=FlagSeverity.ERROR,
                    message=(
                        f"Cue {cue.cue_id} contains character(s) {chars_str!r} incompatible "
                        f"with target script {resolved.value}."
                    ),
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    source_text=cue.source_text,
                    translated_text=effective_text,
                    details={
                        "violations": chars_str,
                        "count": len(violations),
                        "target": resolved.value,
                    },
                )
            )

    # Check 7: Deterministic LLM refusal detection (active in both video and asmr modes;
    # always enforced under --nsfw)
    if (verify_config.detect_llm_refusal or nsfw) and resolved != TargetLang.JA:
        matched_rule = detect_llm_refusal(effective_text)
        if matched_rule is not None:
            flags.append(
                VerificationFlag(
                    cue_id=cue.cue_id,
                    code=FlagCode.ERR_LLM_REFUSAL.value,
                    severity=FlagSeverity.ERROR,
                    message=(
                        f"Cue {cue.cue_id} appears to contain LLM refusal boilerplate "
                        f"(pattern={matched_rule})."
                    ),
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    source_text=cue.source_text,
                    translated_text=effective_text,
                    details={"rule": matched_rule},
                )
            )

    return tuple(flags)


def _ordered_in_batch_unique(
    ids: Sequence[int],
    expected_order: Sequence[int],
) -> tuple[int, ...]:
    id_set = set(ids)
    return tuple(cid for cid in expected_order if cid in id_set)


def verify_batch(
    cues: Sequence[Cue],
    *,
    target: TargetLang | str,
    verify_config: VerifyConfig,
    asr_config: AsrConfig | None = None,
    bindings: MergedBindings | None = None,
    parsed_response: ParsedBatchResponse | None = None,
    escalate_low_asr_confidence: bool = True,
    nsfw: bool = False,
) -> BatchVerificationResult:
    """Run all 7 deterministic checks over a batch of cues and summarize pass rate."""
    resolved = resolve_language(target)
    total_cues = len(cues)
    if total_cues == 0:
        return BatchVerificationResult(
            total_cues=0,
            passed_cues=0,
            pass_rate=1.0,
            flags=(),
            failed_cue_ids=(),
            low_confidence_cue_ids=(),
            escalatable_cue_ids=(),
            has_structural_error=False,
            unexpected_cue_ids=(),
        )

    expected_ids = [cue.cue_id for cue in cues]
    expected_id_set = set(expected_ids)
    cue_by_id = {cue.cue_id: cue for cue in cues}
    flags: list[VerificationFlag] = []
    has_structural_error = False
    unexpected_ids: list[int] = []

    if parsed_response is not None:
        if parsed_response.parse_error is not None:
            has_structural_error = True
            for cue in cues:
                low_conf_flag = _check_low_asr_confidence(
                    cue,
                    asr_config=asr_config,
                    translated_text=None,
                )
                if low_conf_flag is not None:
                    flags.append(low_conf_flag)
                flags.append(
                    VerificationFlag(
                        cue_id=cue.cue_id,
                        code=FlagCode.ERR_PARSE_JSON.value,
                        severity=FlagSeverity.ERROR,
                        message=f"Failed to parse LLM JSON output: {parsed_response.parse_error}",
                        start_ms=cue.start_ms,
                        end_ms=cue.end_ms,
                        source_text=cue.source_text,
                        translated_text=None,
                        details={
                            "parse_error": parsed_response.parse_error,
                            "has_thinking_tags": parsed_response.has_thinking_tags,
                            "structural": True,
                        },
                    )
                )
        else:
            # Check 1: 1:1 cue_id alignment (duplicates, unexpected, missing, reordered)
            returned_map: dict[int, str] = {}
            returned_valid_order: list[int] = []

            for item in parsed_response.items:
                if item.id not in cue_by_id:
                    if item.id not in unexpected_ids:
                        unexpected_ids.append(item.id)
                    continue
                if item.id not in returned_map:
                    returned_map[item.id] = item.text
                    returned_valid_order.append(item.id)

            if parsed_response.duplicate_ids:
                has_structural_error = True
            for dup_id in parsed_response.duplicate_ids:
                dup_cue = cue_by_id.get(dup_id)
                dup_details: dict[str, str | int | float | bool] = {
                    "reason": "duplicate_id",
                    "structural": True,
                    "returned_id": dup_id,
                }
                if dup_cue is None:
                    dup_details["unexpected_id"] = dup_id
                    dup_details["out_of_batch"] = True
                flags.append(
                    VerificationFlag(
                        cue_id=max(0, dup_id),
                        code=FlagCode.ERR_ID_MISMATCH.value,
                        severity=FlagSeverity.ERROR,
                        message=f"Duplicate cue_id {dup_id} returned by LLM.",
                        start_ms=dup_cue.start_ms if dup_cue is not None else None,
                        end_ms=dup_cue.end_ms if dup_cue is not None else None,
                        source_text=dup_cue.source_text if dup_cue is not None else None,
                        translated_text=returned_map.get(dup_id),
                        details=dup_details,
                    )
                )

            if unexpected_ids:
                has_structural_error = True
            for extra_id in unexpected_ids:
                flags.append(
                    VerificationFlag(
                        cue_id=max(0, extra_id),
                        code=FlagCode.ERR_ID_MISMATCH.value,
                        severity=FlagSeverity.ERROR,
                        message=f"Unexpected cue_id {extra_id} not present in input batch.",
                        details={
                            "reason": "unexpected_id",
                            "structural": True,
                            "unexpected_id": extra_id,
                            "returned_id": extra_id,
                            "out_of_batch": True,
                        },
                    )
                )

            expected_present_order = [cid for cid in expected_ids if cid in returned_map]
            if returned_valid_order != expected_present_order:
                has_structural_error = True
                expected_pos = {cid: idx for idx, cid in enumerate(expected_present_order)}
                for actual_idx, cid in enumerate(returned_valid_order):
                    if expected_pos[cid] != actual_idx:
                        reordered_cue = cue_by_id[cid]
                        flags.append(
                            VerificationFlag(
                                cue_id=cid,
                                code=FlagCode.ERR_ID_MISMATCH.value,
                                severity=FlagSeverity.ERROR,
                                message=(
                                    f"Cue {cid} returned out of order "
                                    f"(expected position {expected_pos[cid]}, got {actual_idx})."
                                ),
                                start_ms=reordered_cue.start_ms,
                                end_ms=reordered_cue.end_ms,
                                source_text=reordered_cue.source_text,
                                translated_text=returned_map[cid],
                                details={
                                    "reason": "reordered_id",
                                    "structural": True,
                                    "expected_index": expected_pos[cid],
                                    "actual_index": actual_idx,
                                },
                            )
                        )

            for cue in cues:
                if cue.cue_id not in returned_map:
                    low_conf_flag = _check_low_asr_confidence(
                        cue,
                        asr_config=asr_config,
                        translated_text=None,
                    )
                    if low_conf_flag is not None:
                        flags.append(low_conf_flag)
                    flags.append(
                        VerificationFlag(
                            cue_id=cue.cue_id,
                            code=FlagCode.ERR_ID_MISMATCH.value,
                            severity=FlagSeverity.ERROR,
                            message=f"Missing translation for cue_id {cue.cue_id}.",
                            start_ms=cue.start_ms,
                            end_ms=cue.end_ms,
                            source_text=cue.source_text,
                            translated_text=None,
                            details={"reason": "missing_id"},
                        )
                    )
                else:
                    cue_flags = verify_cue(
                        cue,
                        target=resolved,
                        verify_config=verify_config,
                        asr_config=asr_config,
                        bindings=bindings,
                        translated_text=returned_map[cue.cue_id],
                        nsfw=nsfw,
                    )
                    flags.extend(cue_flags)
    else:
        for cue in cues:
            cue_flags = verify_cue(
                cue,
                target=resolved,
                verify_config=verify_config,
                asr_config=asr_config,
                bindings=bindings,
                nsfw=nsfw,
            )
            flags.extend(cue_flags)

    # Restrict failed/escalatable IDs strictly to in-batch cue_ids so out-of-batch
    # or clamped negative IDs (e.g. -1 -> 0) never collide with a real cue_id=0.
    failed_ids = _ordered_in_batch_unique(
        [
            f.cue_id
            for f in flags
            if f.severity == FlagSeverity.ERROR
            and f.cue_id in expected_id_set
            and not bool(f.details.get("out_of_batch", False))
        ],
        expected_ids,
    )
    low_conf_ids = _ordered_in_batch_unique(
        [
            f.cue_id
            for f in flags
            if f.code == FlagCode.WARN_LOW_ASR_CONFIDENCE.value
            and f.cue_id in expected_id_set
        ],
        expected_ids,
    )
    if escalate_low_asr_confidence:
        escalatable_ids = _ordered_in_batch_unique([*failed_ids, *low_conf_ids], expected_ids)
    else:
        escalatable_ids = failed_ids

    passed_cues = max(0, total_cues - len(escalatable_ids))
    pass_rate = passed_cues / total_cues

    return BatchVerificationResult(
        total_cues=total_cues,
        passed_cues=passed_cues,
        pass_rate=pass_rate,
        flags=tuple(flags),
        failed_cue_ids=failed_ids,
        low_confidence_cue_ids=low_conf_ids,
        escalatable_cue_ids=escalatable_ids,
        has_structural_error=has_structural_error,
        unexpected_cue_ids=tuple(unexpected_ids),
    )


def decide_escalation(
    verification: BatchVerificationResult,
    frontier_config: FrontierLlmConfig,
) -> EscalationDecision:
    """Route a verified batch to `none`, per-cue `cues`, or full `batch` escalation."""
    if not frontier_config.enabled:
        return EscalationDecision(
            mode="none",
            reason="frontier_disabled",
            cue_ids=(),
            pass_rate=verification.pass_rate,
        )
    if verification.has_structural_error:
        reason = (
            "pass_rate_below_threshold"
            if verification.pass_rate < frontier_config.batch_escalate_threshold
            else "structural_error"
        )
        return EscalationDecision(
            mode="batch",
            reason=reason,
            cue_ids=verification.escalatable_cue_ids,
            pass_rate=verification.pass_rate,
        )
    if not verification.escalatable_cue_ids:
        return EscalationDecision(
            mode="none",
            reason="no_escalatable_cues",
            cue_ids=(),
            pass_rate=verification.pass_rate,
        )
    if verification.pass_rate < frontier_config.batch_escalate_threshold:
        return EscalationDecision(
            mode="batch",
            reason="pass_rate_below_threshold",
            cue_ids=verification.escalatable_cue_ids,
            pass_rate=verification.pass_rate,
        )
    return EscalationDecision(
        mode="cues",
        reason="flagged_cues",
        cue_ids=verification.escalatable_cue_ids,
        pass_rate=verification.pass_rate,
    )
