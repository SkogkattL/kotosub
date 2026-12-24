"""Context-aware translation batcher with checkpoint resume and frontier escalation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import Field

from kotosub.adapters.base import LlmClient
from kotosub.adapters.llm_openai import ParsedBatchResponse, extract_translation_json
from kotosub.config import KotosubConfig, VerifyConfig
from kotosub.events import EventEmitter
from kotosub.languages import TargetLang
from kotosub.models import (
    Cue,
    FlagCode,
    FlagSeverity,
    FrozenModel,
    LlmError,
    MergedBindings,
    VerificationFlag,
)
from kotosub.translate.checkpoint import (
    BatchCheckpoint,
    CheckpointStore,
    compute_checkpoint_key,
    compute_cue_ids_hash,
)
from kotosub.translate.prompts import (
    ContextCueItem,
    build_translation_messages,
    compute_char_budget,
)
from kotosub.translate.verifier import (
    BatchVerificationResult,
    decide_escalation,
    verify_batch,
    verify_cue,
)

_UNCHECKPOINTABLE_CODES: Final[frozenset[str]] = frozenset(
    {
        FlagCode.ERR_PARSE_JSON.value,
        FlagCode.ERR_ID_MISMATCH.value,
        FlagCode.ERR_EMPTY_TRANSLATION.value,
        FlagCode.ERR_LLM_REFUSAL.value,
    }
)

_FATAL_CUE_CODES: Final[frozenset[str]] = frozenset(
    {
        FlagCode.ERR_EMPTY_TRANSLATION.value,
        FlagCode.ERR_LLM_REFUSAL.value,
        FlagCode.ERR_PARSE_JSON.value,
    }
)


class TranslationResult(FrozenModel):
    """Final immutable result of Stages 4-6 translation, verification, and escalation."""

    cues: tuple[Cue, ...] = ()
    flags: tuple[VerificationFlag, ...] = ()
    total_batches: int = Field(default=0, ge=0)
    resumed_batches: int = Field(default=0, ge=0)
    escalated_batches: int = Field(default=0, ge=0)
    escalated_cues: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)


def _extract_translation_map(
    parsed: ParsedBatchResponse,
    expected_ids: set[int],
) -> dict[int, str]:
    translations: dict[int, str] = {}
    if parsed.parse_error is not None:
        return translations
    for item in parsed.items:
        if item.id in expected_ids and item.id not in translations:
            translations[item.id] = item.text
    return translations


def _error_flag_count(flags: Sequence[VerificationFlag]) -> int:
    return sum(1 for flag in flags if flag.severity == FlagSeverity.ERROR)


def _has_fatal_cue_flags(flags: Sequence[VerificationFlag]) -> bool:
    return any(flag.code in _FATAL_CUE_CODES for flag in flags)


def _is_checkpointable(
    batch: Sequence[Cue],
    translations: Mapping[int, str],
    verification: BatchVerificationResult,
) -> bool:
    if verification.has_structural_error:
        return False
    if not all(cue.cue_id in translations for cue in batch):
        return False
    return not any(flag.code in _UNCHECKPOINTABLE_CODES for flag in verification.flags)


def _is_better_verification(
    candidate: BatchVerificationResult,
    incumbent: BatchVerificationResult,
) -> bool:
    if candidate.has_structural_error != incumbent.has_structural_error:
        return not candidate.has_structural_error
    cand_errors = _error_flag_count(candidate.flags)
    inc_errors = _error_flag_count(incumbent.flags)
    if cand_errors != inc_errors:
        return cand_errors < inc_errors
    if len(candidate.failed_cue_ids) != len(incumbent.failed_cue_ids):
        return len(candidate.failed_cue_ids) < len(incumbent.failed_cue_ids)
    if candidate.pass_rate != incumbent.pass_rate:
        return candidate.pass_rate > incumbent.pass_rate
    return len(candidate.flags) < len(incumbent.flags)


def _format_retry_feedback(
    flags: Sequence[VerificationFlag],
    *,
    cue_by_id: Mapping[int, Cue],
    target_lang: TargetLang,
    verify_config: VerifyConfig,
) -> tuple[str, ...]:
    """Build strictly timestamp- and duration-free correction feedback lines for LLM retries."""
    lines: list[str] = []
    for flag in flags:
        if (
            flag.severity != FlagSeverity.ERROR
            and flag.code != FlagCode.WARN_LOW_ASR_CONFIDENCE.value
        ):
            continue

        line: str
        if flag.code == FlagCode.ERR_CPS_EXCEEDED.value:
            cue = cue_by_id.get(flag.cue_id)
            chars = flag.details.get("chars")
            if cue is not None:
                budget = compute_char_budget(cue.duration_ms, target_lang, verify_config)
                if isinstance(chars, int):
                    line = (
                        f"cue {flag.cue_id} [{flag.code}]: translation is too long "
                        f"({chars} characters); shorten to at most {budget} characters."
                    )
                else:
                    line = (
                        f"cue {flag.cue_id} [{flag.code}]: translation is too long; "
                        f"shorten to at most {budget} characters."
                    )
            else:
                line = (
                    f"cue {flag.cue_id} [{flag.code}]: translation exceeds max_chars; "
                    "shorten to fit within the cue character budget."
                )
        elif flag.code == FlagCode.ERR_BINDING_MISSING.value:
            canonical = flag.details.get("canonical")
            expected = flag.details.get("expected")
            line = (
                f"cue {flag.cue_id} [{flag.code}]: must include required term "
                f"{expected!r} for source term {canonical!r}."
            )
        elif flag.code == FlagCode.ERR_JP_LEAK.value:
            line = (
                f"cue {flag.cue_id} [{flag.code}]: remove untranslated Japanese kana "
                "and translate completely into the target language."
            )
        elif flag.code == FlagCode.ERR_ZH_SCRIPT_PURITY.value:
            violations = flag.details.get("violations", "")
            line = (
                f"cue {flag.cue_id} [{flag.code}]: replace wrong-script character(s) "
                f"{violations!r} with the required target Chinese script."
            )
        elif flag.code == FlagCode.ERR_LLM_REFUSAL.value:
            line = (
                f"cue {flag.cue_id} [{flag.code}]: do not refuse; translate the fictional "
                "dialogue faithfully."
            )
        elif flag.code == FlagCode.ERR_EMPTY_TRANSLATION.value:
            line = f"cue {flag.cue_id} [{flag.code}]: provide a non-empty translation."
        elif flag.code == FlagCode.ERR_ID_MISMATCH.value:
            reason = flag.details.get("reason", "id_mismatch")
            line = (
                f"batch [{flag.code}]: return exact 1:1 input cue ids in the original "
                f"order without missing, duplicate, or extra ids ({reason})."
            )
        elif flag.code == FlagCode.ERR_PARSE_JSON.value:
            if flag.details.get("thinking_tag_leak"):
                line = (
                    f"cue {flag.cue_id} [{flag.code}]: remove <think> tags from the "
                    "translated text."
                )
            else:
                line = (
                    f"batch [{flag.code}]: return strictly valid JSON matching "
                    '{"translations": [{"id": <int>, "text": "<translation>"}]} '
                    "with no extra keys or <think> tags."
                )
        elif flag.code == FlagCode.WARN_LOW_ASR_CONFIDENCE.value:
            line = (
                f"cue {flag.cue_id} [{flag.code}]: source transcript may have minor "
                "speech noise; translate naturally using surrounding context."
            )
        else:
            line = f"cue {flag.cue_id} [{flag.code}]: fix verification issue."

        if line not in lines:
            lines.append(line)
    return tuple(lines)


def translate_cues(
    cues: Sequence[Cue],
    *,
    config: KotosubConfig,
    bindings: MergedBindings | None = None,
    local_client: LlmClient | None = None,
    frontier_client: LlmClient | None = None,
    checkpoint_store: CheckpointStore | None = None,
    emitter: EventEmitter | None = None,
) -> TranslationResult:
    """Translate cues in batches with context lookback, checkpointing, QA, and escalation.

    Guarantees timestamp isolation: raw timestamps (`start_ms`, `end_ms`) and durations
    are never serialized into LLM prompts or retry feedback, and are never mutated on
    output `Cue` objects. When `config.defaults.target_lang == TargetLang.JA`, Stage 4
    LLM calls are skipped entirely and deterministic JA QA is run directly.
    """
    if not cues:
        return TranslationResult(
            cues=(),
            flags=(),
            total_batches=0,
            resumed_batches=0,
            escalated_batches=0,
            escalated_cues=0,
            pass_rate=1.0,
        )

    target_lang = config.defaults.target_lang
    active_emitter = emitter if emitter is not None else EventEmitter(enabled=False)
    nsfw_active = config.defaults.nsfw
    vocalization_policy = config.effective_vocalization_policy()
    frontier_allowed = config.effective_frontier_enabled()
    effective_frontier_cfg = (
        config.llm.frontier
        if frontier_allowed
        else config.llm.frontier.model_copy(update={"enabled": False})
    )
    active_frontier_client = frontier_client if frontier_allowed else None
    escalate_low_conf = effective_frontier_cfg.escalate_low_asr_confidence

    # Standalone Japanese original mode: skip Stage 4 LLM completely.
    if target_lang == TargetLang.JA:
        ja_cues = tuple(
            cue.model_copy(update={"translated_text": cue.source_text}) for cue in cues
        )
        verification = verify_batch(
            ja_cues,
            target=TargetLang.JA,
            verify_config=config.verify,
            asr_config=config.asr,
            bindings=bindings,
            escalate_low_asr_confidence=escalate_low_conf,
            nsfw=nsfw_active,
        )
        return TranslationResult(
            cues=ja_cues,
            flags=verification.flags,
            total_batches=0,
            resumed_batches=0,
            escalated_batches=0,
            escalated_cues=0,
            pass_rate=verification.pass_rate,
        )

    batch_size = config.llm.local.batch_size
    batches = [tuple(cues[i : i + batch_size]) for i in range(0, len(cues), batch_size)]
    total_batches = len(batches)
    binding_hash = bindings.combined_hash if bindings is not None else ""
    checkpoint_model = (
        local_client.model_name if local_client is not None else config.llm.local.model
    )
    checkpoint_frontier_model: str | None = None
    if frontier_allowed:
        checkpoint_frontier_model = (
            active_frontier_client.model_name
            if active_frontier_client is not None
            else effective_frontier_cfg.model
        )
    context_window = config.llm.local.context_window

    final_cues: list[Cue] = []
    all_flags: list[VerificationFlag] = []
    context_history: list[ContextCueItem] = []

    resumed_batches = 0
    escalated_batches = 0
    escalated_cues = 0

    for batch_idx, batch in enumerate(batches):
        batch_num = batch_idx + 1
        expected_ids = {cue.cue_id for cue in batch}
        batch_cue_by_id = {cue.cue_id: cue for cue in batch}
        cue_ids_hash = compute_cue_ids_hash(batch)
        checkpoint_key = compute_checkpoint_key(
            cue_ids_hash,
            target_lang,
            binding_hash,
            checkpoint_model,
            frontier_model=checkpoint_frontier_model,
            nsfw=nsfw_active,
            vocalization_policy=vocalization_policy,
        )

        # 1. Per-batch checkpoint lookup
        cached: BatchCheckpoint | None = None
        if checkpoint_store is not None:
            cached = checkpoint_store.load(
                checkpoint_key,
                enabled=config.llm.local.resume_checkpoints,
            )

        if cached is not None and all(cue.cue_id in cached.translations for cue in batch):
            resumed_cues = tuple(
                cue.model_copy(update={"translated_text": cached.translations[cue.cue_id]})
                for cue in batch
            )
            resumed_ver = verify_batch(
                resumed_cues,
                target=target_lang,
                verify_config=config.verify,
                asr_config=config.asr,
                bindings=bindings,
                escalate_low_asr_confidence=escalate_low_conf,
                nsfw=nsfw_active,
            )
            final_cues.extend(resumed_cues)
            all_flags.extend(resumed_ver.flags)
            for cue in resumed_cues:
                context_history.append(
                    ContextCueItem(
                        source=cue.source_text,
                        translated=cue.translated_text or "",
                        speaker=cue.speaker_id,
                    )
                )
            resumed_batches += 1
            active_emitter.batch_done(
                batch=batch_num,
                total_batches=total_batches,
                pass_rate=resumed_ver.pass_rate,
                escalated=cached.escalated,
                resumed=True,
            )
            continue

        # 2. Local LLM translation call
        if local_client is None:
            raise LlmError(
                f"Local LLM client is required to translate target {target_lang.value!r}."
            )

        current_context = (
            tuple(context_history[-context_window:]) if context_window > 0 else ()
        )
        local_messages = build_translation_messages(
            batch,
            target=target_lang,
            verify_config=config.verify,
            bindings=bindings,
            context_cues=current_context,
            nsfw=nsfw_active,
        )
        local_response = local_client.complete(
            local_messages,
            temperature=config.llm.local.temperature,
            json_mode=True,
            extra_body=config.llm.local.extra_body or None,
        )
        local_parsed = extract_translation_json(local_response.content)
        best_translations = _extract_translation_map(local_parsed, expected_ids)
        best_verification = verify_batch(
            batch,
            target=target_lang,
            verify_config=config.verify,
            asr_config=config.asr,
            bindings=bindings,
            parsed_response=local_parsed,
            escalate_low_asr_confidence=escalate_low_conf,
            nsfw=nsfw_active,
        )

        # 3. Optional Frontier Escalation Router (hard-disabled under NSFW force_local_only)
        decision = decide_escalation(best_verification, effective_frontier_cfg)
        batch_was_escalated = False

        escalate_full_batch = decision.mode == "batch"
        subset_cues: tuple[Cue, ...] = ()
        if decision.mode == "cues" and active_frontier_client is not None:
            escalate_id_set = set(decision.cue_ids)
            subset_cues = tuple(cue for cue in batch if cue.cue_id in escalate_id_set)
            # Safety net: if any requested ID is out-of-batch or subset is empty,
            # escalate the entire batch rather than silently dropping escalation.
            if not subset_cues or any(cid not in expected_ids for cid in decision.cue_ids):
                escalate_full_batch = True

        if escalate_full_batch and active_frontier_client is not None:
            batch_was_escalated = True
            escalated_batches += 1
            escalated_cues += len(batch)
            active_emitter.batch_escalated(
                batch=batch_num,
                reason=decision.reason,
                pass_rate=best_verification.pass_rate,
                cues=len(batch),
            )
            attempts = 1 + effective_frontier_cfg.max_retries
            for _attempt in range(attempts):
                feedback = _format_retry_feedback(
                    best_verification.flags,
                    cue_by_id=batch_cue_by_id,
                    target_lang=target_lang,
                    verify_config=config.verify,
                )
                frontier_messages = build_translation_messages(
                    batch,
                    target=target_lang,
                    verify_config=config.verify,
                    bindings=bindings,
                    context_cues=current_context,
                    retry_feedback=feedback,
                    nsfw=nsfw_active,
                )
                frontier_response = active_frontier_client.complete(
                    frontier_messages,
                    temperature=effective_frontier_cfg.temperature,
                    json_mode=True,
                    extra_body=effective_frontier_cfg.extra_body or None,
                )
                frontier_parsed = extract_translation_json(frontier_response.content)
                cand_translations = _extract_translation_map(frontier_parsed, expected_ids)
                cand_verification = verify_batch(
                    batch,
                    target=target_lang,
                    verify_config=config.verify,
                    asr_config=config.asr,
                    bindings=bindings,
                    parsed_response=frontier_parsed,
                    escalate_low_asr_confidence=escalate_low_conf,
                    nsfw=nsfw_active,
                )
                if _is_better_verification(cand_verification, best_verification):
                    best_verification = cand_verification
                    best_translations = cand_translations
                elif (
                    not cand_verification.has_structural_error
                    and not best_verification.has_structural_error
                    and _error_flag_count(cand_verification.flags)
                    == _error_flag_count(best_verification.flags)
                    and len(cand_translations) == len(batch)
                    and len(best_verification.failed_cue_ids) == 0
                ):
                    # Low-confidence-only batch refined cleanly by frontier.
                    best_verification = cand_verification
                    best_translations = cand_translations

                if (
                    len(best_verification.failed_cue_ids) == 0
                    and not best_verification.has_structural_error
                ):
                    break

        elif decision.mode == "cues" and active_frontier_client is not None and subset_cues:
            batch_was_escalated = True
            escalated_cues += len(subset_cues)
            active_emitter.batch_escalated(
                batch=batch_num,
                reason=decision.reason,
                pass_rate=best_verification.pass_rate,
                cues=len(subset_cues),
            )
            attempts = 1 + effective_frontier_cfg.max_retries
            subset_id_set = {cue.cue_id for cue in subset_cues}
            for _attempt in range(attempts):
                subset_flags = [
                    f for f in best_verification.flags if f.cue_id in subset_id_set
                ]
                feedback = _format_retry_feedback(
                    subset_flags,
                    cue_by_id=batch_cue_by_id,
                    target_lang=target_lang,
                    verify_config=config.verify,
                )
                frontier_messages = build_translation_messages(
                    subset_cues,
                    target=target_lang,
                    verify_config=config.verify,
                    bindings=bindings,
                    context_cues=current_context,
                    retry_feedback=feedback,
                    nsfw=nsfw_active,
                )
                frontier_response = active_frontier_client.complete(
                    frontier_messages,
                    temperature=effective_frontier_cfg.temperature,
                    json_mode=True,
                    extra_body=effective_frontier_cfg.extra_body or None,
                )
                frontier_parsed = extract_translation_json(frontier_response.content)
                # Validate frontier per-cue response has no parse error, duplicate IDs,
                # or unexpected out-of-subset IDs before merging any cue updates.
                if (
                    frontier_parsed.parse_error is not None
                    or frontier_parsed.duplicate_ids
                    or any(item.id not in subset_id_set for item in frontier_parsed.items)
                ):
                    continue

                cand_subset_map = _extract_translation_map(frontier_parsed, subset_id_set)
                if not cand_subset_map:
                    continue

                merged_translations = dict(best_translations)
                any_updated = False
                for cue in subset_cues:
                    cand_text = cand_subset_map.get(cue.cue_id)
                    if cand_text is None:
                        continue
                    cand_flags = verify_cue(
                        cue,
                        target=target_lang,
                        verify_config=config.verify,
                        asr_config=config.asr,
                        bindings=bindings,
                        translated_text=cand_text,
                        nsfw=nsfw_active,
                    )
                    if _has_fatal_cue_flags(cand_flags):
                        continue

                    old_text = merged_translations.get(cue.cue_id)
                    if old_text is None:
                        # Missing cue recovered with a valid non-empty, non-refusal,
                        # non-thinking-tag translation (even if minor QA flags remain).
                        merged_translations[cue.cue_id] = cand_text
                        any_updated = True
                        continue

                    old_flags = verify_cue(
                        cue,
                        target=target_lang,
                        verify_config=config.verify,
                        asr_config=config.asr,
                        bindings=bindings,
                        translated_text=old_text,
                        nsfw=nsfw_active,
                    )
                    old_errors = _error_flag_count(old_flags)
                    new_errors = _error_flag_count(cand_flags)
                    if (
                        _has_fatal_cue_flags(old_flags)
                        or (old_errors > 0 and new_errors < old_errors)
                        or (old_errors == 0 and new_errors == 0)
                    ):
                        merged_translations[cue.cue_id] = cand_text
                        any_updated = True

                if any_updated:
                    best_translations = merged_translations
                    assembled = tuple(
                        cue.model_copy(
                            update={"translated_text": best_translations.get(cue.cue_id)}
                        )
                        for cue in batch
                    )
                    best_verification = verify_batch(
                        assembled,
                        target=target_lang,
                        verify_config=config.verify,
                        asr_config=config.asr,
                        bindings=bindings,
                        escalate_low_asr_confidence=escalate_low_conf,
                        nsfw=nsfw_active,
                    )

                remaining_errors = [
                    cid
                    for cid in best_verification.failed_cue_ids
                    if cid in subset_id_set
                ]
                if not remaining_errors:
                    break

        # 4. Finalize immutable cues (timestamps & raw fields never mutated)
        batch_final_cues = tuple(
            cue.model_copy(update={"translated_text": best_translations.get(cue.cue_id)})
            for cue in batch
        )
        final_cues.extend(batch_final_cues)
        all_flags.extend(best_verification.flags)

        # 5. Persist per-batch checkpoint ONLY if free of structural/empty/refusal/parse errors
        if checkpoint_store is not None and _is_checkpointable(
            batch,
            best_translations,
            best_verification,
        ):
            checkpoint = BatchCheckpoint(
                checkpoint_key=checkpoint_key,
                cue_ids_hash=cue_ids_hash,
                target_lang=target_lang,
                binding_hash=binding_hash,
                model=checkpoint_model,
                batch_index=batch_idx,
                translations={
                    cue.cue_id: best_translations[cue.cue_id] for cue in batch
                },
                escalated=batch_was_escalated,
                pass_rate=best_verification.pass_rate,
            )
            checkpoint_store.save(checkpoint)

        # 6. Update rolling read-only context window
        for cue in batch_final_cues:
            context_history.append(
                ContextCueItem(
                    source=cue.source_text,
                    translated=cue.translated_text or "",
                    speaker=cue.speaker_id,
                )
            )

        # 7. Emit batch_done NDJSON event
        active_emitter.batch_done(
            batch=batch_num,
            total_batches=total_batches,
            pass_rate=best_verification.pass_rate,
            escalated=batch_was_escalated,
            resumed=False,
        )

    all_cue_ids = {cue.cue_id for cue in final_cues}
    overall_escalatable = {
        flag.cue_id
        for flag in all_flags
        if flag.cue_id in all_cue_ids
        and not bool(flag.details.get("out_of_batch", False))
        and (
            flag.severity == FlagSeverity.ERROR
            or (escalate_low_conf and flag.code == FlagCode.WARN_LOW_ASR_CONFIDENCE.value)
        )
    }
    overall_passed = max(0, len(final_cues) - len(overall_escalatable))
    overall_pass_rate = overall_passed / len(final_cues)

    return TranslationResult(
        cues=tuple(final_cues),
        flags=tuple(all_flags),
        total_batches=total_batches,
        resumed_batches=resumed_batches,
        escalated_batches=escalated_batches,
        escalated_cues=escalated_cues,
        pass_rate=overall_pass_rate,
    )
