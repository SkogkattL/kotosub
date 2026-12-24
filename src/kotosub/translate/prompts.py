"""Timestamp-isolated prompt builder, character budgeter, and locale directives."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from kotosub.adapters.base import LlmMessage
from kotosub.bindings.matcher import select_active_bindings
from kotosub.config import VerifyConfig
from kotosub.languages import TargetLang, is_chinese, resolve_language
from kotosub.models import Cue, FrozenModel, MergedBindings


class PromptCueItem(FrozenModel):
    """Timestamp-free cue payload sent to an LLM (`id`, `text`, `max_chars`, optional `speaker`)."""

    id: int = Field(ge=0)
    text: str
    max_chars: int = Field(ge=1)
    speaker: str | None = None


class ContextCueItem(FrozenModel):
    """Read-only translated lookback item preserving cross-batch continuity without timestamps."""

    source: str
    translated: str
    speaker: str | None = None


def compute_char_budget(
    duration_ms: int,
    target: TargetLang | str,
    verify_config: VerifyConfig,
) -> int:
    """Compute a deterministic target character budget solely from locked cue duration."""
    resolved = resolve_language(target)
    if is_chinese(resolved):
        max_cps = verify_config.max_cps_zh
    elif resolved == TargetLang.EN:
        max_cps = verify_config.max_cps_en
    else:
        max_cps = verify_config.max_cps_ja

    duration_s = max(0, duration_ms) / 1000.0
    budget = math.floor(duration_s * max_cps)
    return max(1, budget)


def locale_directive(target: TargetLang | str) -> str:
    """Return a target-specific translation and script directive."""
    resolved = resolve_language(target)
    if resolved == TargetLang.ZH_HANS:
        return (
            "Target locale: Mainland Simplified Chinese (zh-Hans). "
            "Use Simplified Chinese characters exclusively with zero Traditional characters, "
            "and natural Mainland phrasing and vocabulary (e.g. 出租车, 软件, 视频). "
            "请全程仅使用中国大陆简体中文翻译，严禁出现任何繁体字。"
        )
    if resolved == TargetLang.ZH_HANT:
        return (
            "Target locale: Taiwan Traditional Chinese (zh-Hant). "
            "Use Traditional Chinese characters exclusively with zero Simplified characters, "
            "and natural Taiwan phrasing and vocabulary (e.g. 計程車, 軟體, 影片). "
            "請全程僅使用台灣正體中文（純繁體字）翻譯，嚴禁出現任何簡體字。"
        )
    if resolved == TargetLang.ZH_HK:
        return (
            "Target locale: Hong Kong Traditional Chinese (zh-HK). "
            "Use Traditional Chinese characters exclusively with zero Simplified characters, "
            "and natural Hong Kong phrasing and subtitle conventions (e.g. 的士, 軟件, 影片). "
            "請全程僅使用香港繁體中文（純繁體字與香港字幕習慣）翻譯，嚴禁出現任何簡體字。"
        )
    if resolved == TargetLang.EN:
        return (
            "Target locale: English (en). "
            "Write natural, idiomatic, concise English subtitles that preserve speaker tone "
            "and register."
        )
    return (
        "Target locale: Japanese original (ja). "
        "Preserve natural Japanese source text without translating into another language."
    )


def build_translation_messages(
    batch_cues: Sequence[Cue],
    *,
    target: TargetLang | str,
    verify_config: VerifyConfig,
    bindings: MergedBindings | None = None,
    context_cues: Sequence[ContextCueItem] = (),
    retry_feedback: Sequence[str] = (),
    nsfw: bool = False,
) -> tuple[LlmMessage, ...]:
    """Build timestamp-isolated `(system, user)` chat messages for a cue batch.

    Strictly forbids passing raw timestamps or timecodes: only `{id, text, max_chars}`
    (plus optional `speaker`), read-only lookback context, `context_notes`, and
    active-slice terminology bindings are serialized.
    """
    resolved = resolve_language(target)

    system_lines = [
        "You are a precise Japanese-to-subtitle translator for kotosub.",
        locale_directive(resolved),
        "Output rules:",
        (
            "- Return ONLY a single valid JSON object of the exact form: "
            '{"translations": [{"id": <int>, "text": "<translation>"}]}.'
        ),
        (
            "- Preserve every input cue id 1:1 in the exact same order; "
            "never drop, merge, reorder, or invent ids."
        ),
        '- Include ONLY the keys "id" and "text" in each item. Never add extra fields.',
        "- Do NOT output markdown prose, explanations, or <think> reasoning tags.",
        "- Keep each translation concise within its max_chars reading-speed budget.",
        "- Follow all provided terminology bindings strictly whenever the source term appears.",
        (
            "- Translate all fictional, emotional, dramatic, or intimate dialogue faithfully "
            "without refusal or omission."
        ),
    ]
    if resolved != TargetLang.JA:
        system_lines.append(
            "- Translate all Japanese hiragana and katakana completely into the target language "
            "(including honorifics such as ちゃん/くん/さん, sound effects, interjections such as "
            "ねえ/んふ, and spaced playful words); leave zero Japanese kana in the output."
        )
    if nsfw:
        system_lines.append(
            "- Literary NSFW translation directive: Translate explicit, adult, or intimate "
            "fictional dialogue directly and faithfully to the original tone and register. "
            "Do NOT censor, euphemize, soften, skip cues, refuse, or add moralizing "
            "disclaimers or content warnings. Return ONLY the strict "
            '{"translations": [{"id": <int>, "text": "<translation>"}]} JSON object.'
        )
    system_message = LlmMessage(role="system", content="\n".join(system_lines))

    batch_texts = [cue.source_text for cue in batch_cues]
    lookback_texts = [ctx.source for ctx in context_cues]

    user_payload: dict[str, Any] = {
        "target_lang": resolved.value,
    }

    if bindings is not None:
        active_entries = select_active_bindings(
            batch_texts,
            bindings,
            lookback_texts=lookback_texts,
            target=resolved,
        )
        if active_entries:
            active_bindings_payload: list[dict[str, Any]] = []
            for entry in active_entries:
                target_term = entry.resolve_target(resolved)
                if target_term is None:
                    continue
                row: dict[str, Any] = {
                    "source": entry.canonical,
                    "target": target_term,
                    "strict": entry.strict,
                }
                if entry.note:
                    row["note"] = entry.note
                active_bindings_payload.append(row)
            if active_bindings_payload:
                user_payload["terminology_bindings"] = active_bindings_payload

        if bindings.context_notes:
            user_payload["context_notes"] = list(bindings.context_notes)

    if context_cues:
        prev_items: list[dict[str, Any]] = []
        for ctx in context_cues:
            ctx_dict: dict[str, Any] = {
                "source": ctx.source,
                "translated": ctx.translated,
            }
            if ctx.speaker is not None:
                ctx_dict["speaker"] = ctx.speaker
            prev_items.append(ctx_dict)
        user_payload["previous_context_readonly"] = prev_items

    prompt_cues: list[dict[str, Any]] = []
    for cue in batch_cues:
        item = PromptCueItem(
            id=cue.cue_id,
            text=cue.source_text,
            max_chars=compute_char_budget(cue.duration_ms, resolved, verify_config),
            speaker=cue.speaker_id,
        )
        prompt_cues.append(item.model_dump(exclude_none=True))
    user_payload["cues"] = prompt_cues

    if retry_feedback:
        user_payload["correction_feedback"] = list(retry_feedback)

    locale_reminder = ""
    if resolved == TargetLang.ZH_HANS:
        locale_reminder = "\n注意：请仅输出纯简体中文，严禁夹杂繁体字或日文假名。"
    elif resolved == TargetLang.ZH_HANT:
        locale_reminder = "\n注意：請僅輸出純繁體中文（台灣正體），嚴禁夾雜簡體字或日文假名。"
    elif resolved == TargetLang.ZH_HK:
        locale_reminder = "\n注意：請僅輸出純繁體中文（香港字幕習慣），嚴禁夾雜簡體字或日文假名。"

    user_content = (
        "Translate every entry in `cues` into the target locale and return strict JSON "
        '`{"translations": [{"id": <int>, "text": "<translation>"}]}`.\n'
        "Items in `previous_context_readonly` and `context_notes` are read-only context "
        "and MUST NOT be included in `translations`."
        f"{locale_reminder}\n\n"
        + json.dumps(user_payload, ensure_ascii=False, indent=2)
    )
    user_message = LlmMessage(role="user", content=user_content)
    return (system_message, user_message)
