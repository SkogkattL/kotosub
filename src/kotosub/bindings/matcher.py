"""ASR alias normalization, `match_mode` evaluation, active-slice selection, and diagnostics."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from functools import lru_cache
from importlib import resources

from kotosub.languages import (
    TargetLang,
    is_chinese,
    is_simplified_chinese,
    is_traditional_chinese,
    resolve_language,
)
from kotosub.models import (
    BindingDiagnostic,
    BindingEntry,
    Cue,
    FlagCode,
    FlagSeverity,
    MatchMode,
    MergedBindings,
    VerificationFlag,
)

_KANJI_CLASS = r"\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff々"
_KATAKANA_CLASS = r"\u30a0-\u30ffー"
_ASCII_WORD_CLASS = r"A-Za-z0-9_"

_KANJI_CHAR_RE = re.compile(f"[{_KANJI_CLASS}]")
_KATAKANA_CHAR_RE = re.compile(f"[{_KATAKANA_CLASS}]")
_ASCII_WORD_CHAR_RE = re.compile(f"[{_ASCII_WORD_CLASS}]")


@lru_cache(maxsize=1)
def load_zh_script_table() -> tuple[frozenset[str], frozenset[str]]:
    """Load bundled `(simplified_only, traditional_only)` Han character sets."""
    raw_text = (
        resources.files("kotosub.data")
        .joinpath("zh_script_table.json")
        .read_text(encoding="utf-8")
    )
    payload = json.loads(raw_text)
    simplified_only = frozenset(str(payload["simplified_only"]))
    traditional_only = frozenset(str(payload["traditional_only"]))
    return simplified_only, traditional_only


def find_script_violations(text: str, target: TargetLang | str) -> tuple[str, ...]:
    """Return sorted unique characters violating the target Chinese script purity."""
    resolved = resolve_language(target)
    simplified_only, traditional_only = load_zh_script_table()
    if is_simplified_chinese(resolved):
        return tuple(sorted({ch for ch in text if ch in traditional_only}))
    if is_traditional_chinese(resolved):
        return tuple(sorted({ch for ch in text if ch in simplified_only}))
    return ()


def is_single_kanji(term: str) -> bool:
    """Return True if `term` is a single CJK ideograph (1-character kanji)."""
    return len(term) == 1 and _KANJI_CHAR_RE.fullmatch(term) is not None


def _boundary_guard_for_char(ch: str, *, leading: bool) -> str:
    if _KANJI_CHAR_RE.fullmatch(ch):
        return f"(?<![{_KANJI_CLASS}])" if leading else f"(?![{_KANJI_CLASS}])"
    if _KATAKANA_CHAR_RE.fullmatch(ch):
        return f"(?<![{_KATAKANA_CLASS}])" if leading else f"(?![{_KATAKANA_CLASS}])"
    if _ASCII_WORD_CHAR_RE.fullmatch(ch):
        return f"(?<![{_ASCII_WORD_CLASS}])" if leading else f"(?![{_ASCII_WORD_CLASS}])"
    return ""


def _build_boundary_pattern(term: str) -> str:
    if not term:
        return ""
    prefix = _boundary_guard_for_char(term[0], leading=True)
    suffix = _boundary_guard_for_char(term[-1], leading=False)
    return f"{prefix}{re.escape(term)}{suffix}"


def normalize_aliases(text: str, bindings: MergedBindings) -> str:
    """Apply longest-match-first `asr_aliases -> canonical` replacement (Stage 3a)."""
    alias_map: dict[str, str] = {}
    for entry in bindings.entries:
        if entry.disabled:
            continue
        for alias in entry.asr_aliases:
            if alias and alias != entry.canonical:
                alias_map[alias] = entry.canonical

    if not alias_map:
        return text

    sorted_aliases = sorted(alias_map.keys(), key=lambda s: (-len(s), s))
    pattern = re.compile("|".join(re.escape(alias) for alias in sorted_aliases))
    return pattern.sub(lambda match: alias_map[match.group(0)], text)


def normalize_cues(cues: Sequence[Cue], bindings: MergedBindings) -> tuple[Cue, ...]:
    """Populate `normalized_text` on immutable `Cue` objects without mutating `raw_text`."""
    return tuple(
        cue.model_copy(update={"normalized_text": normalize_aliases(cue.raw_text, bindings)})
        for cue in cues
    )


def source_matches_entry(text: str, entry: BindingEntry) -> bool:
    """Evaluate whether a Japanese source cue triggers `entry` under `entry.match_mode`."""
    if entry.disabled:
        return False
    if entry.match_mode == MatchMode.EXACT:
        return entry.canonical in text
    if entry.match_mode == MatchMode.BOUNDARY:
        pattern = _build_boundary_pattern(entry.canonical)
        return re.search(pattern, text) is not None
    if entry.match_mode == MatchMode.REGEX:
        return re.search(entry.canonical, text) is not None
    return False


def target_matches_entry(
    translated_text: str,
    entry: BindingEntry,
    target: TargetLang | str,
) -> bool:
    """Evaluate whether `translated_text` satisfies `entry`'s expected term for `target`."""
    resolved = resolve_language(target)
    expected = entry.resolve_target(resolved)
    if expected is None or not expected:
        return True

    if resolved == TargetLang.EN:
        if entry.match_mode == MatchMode.BOUNDARY:
            prefix = (
                f"(?<![{_ASCII_WORD_CLASS}])"
                if _ASCII_WORD_CHAR_RE.fullmatch(expected[0])
                else ""
            )
            suffix = (
                f"(?![{_ASCII_WORD_CLASS}])"
                if _ASCII_WORD_CHAR_RE.fullmatch(expected[-1])
                else ""
            )
            return (
                re.search(
                    f"{prefix}{re.escape(expected)}{suffix}",
                    translated_text,
                    flags=re.IGNORECASE,
                )
                is not None
            )
        return expected.lower() in translated_text.lower()

    # Chinese and Japanese target translations are checked as exact substrings
    # because Chinese text does not delimit words with spaces.
    return expected in translated_text


def select_active_bindings(
    batch_texts: Sequence[str],
    bindings: MergedBindings,
    *,
    lookback_texts: Sequence[str] = (),
    target: TargetLang | str | None = None,
) -> tuple[BindingEntry, ...]:
    """Select only active bindings triggered by the current batch or lookback context (Stage 3b)."""
    resolved_target = resolve_language(target) if target is not None else None
    corpus = (*lookback_texts, *batch_texts)
    if not corpus:
        return ()

    selected: list[BindingEntry] = []
    for entry in bindings.entries:
        if entry.disabled:
            continue
        if resolved_target is not None and entry.resolve_target(resolved_target) is None:
            continue
        if any(source_matches_entry(text, entry) for text in corpus):
            selected.append(entry)
    return tuple(selected)


def check_cue_bindings(
    source_text: str,
    translated_text: str,
    bindings: MergedBindings,
    target: TargetLang | str,
    *,
    cue_id: int = 0,
    enforce_strict_only: bool = True,
) -> tuple[VerificationFlag, ...]:
    """Verify that a translated cue respects all matching bindings."""
    resolved = resolve_language(target)
    flags: list[VerificationFlag] = []
    for entry in bindings.entries:
        if entry.disabled:
            continue
        if enforce_strict_only and not entry.strict:
            continue
        if not source_matches_entry(source_text, entry):
            continue
        expected = entry.resolve_target(resolved)
        if expected is None:
            continue
        if not target_matches_entry(translated_text, entry, resolved):
            flags.append(
                VerificationFlag(
                    cue_id=cue_id,
                    code=FlagCode.ERR_BINDING_MISSING.value,
                    severity=FlagSeverity.ERROR,
                    message=(
                        f"Missing binding for {entry.canonical!r}: expected {expected!r} "
                        f"({resolved.value}, match_mode={entry.match_mode.value})."
                    ),
                    source_text=source_text,
                    translated_text=translated_text,
                    details={
                        "canonical": entry.canonical,
                        "expected": expected,
                        "target": resolved.value,
                        "match_mode": entry.match_mode.value,
                    },
                )
            )
    return tuple(flags)


def diagnose_bindings(
    bindings: MergedBindings,
    *,
    target: TargetLang | str | None = None,
) -> tuple[BindingDiagnostic, ...]:
    """Produce deterministic diagnostic warnings for merged bindings.

    Flags:
    - `WARN_SINGLE_KANJI_STRICT`: 1-character kanji canonical with `strict: true`.
    - `WARN_ZH_SCRIPT_MISMATCH`: stray Traditional chars in `zh-Hans` or stray
      Simplified chars in `zh-Hant`/`zh-HK` (including shared `zh` fallback when
      `target` is a Chinese variant).
    - `WARN_MISSING_TARGET_VARIANT`: active entry has no mapping for `target`.
    """
    resolved_target = resolve_language(target) if target is not None else None
    diagnostics: list[BindingDiagnostic] = []

    for entry in bindings.entries:
        if entry.disabled:
            continue

        # 1. Single-character strict kanji risk
        if entry.strict and is_single_kanji(entry.canonical):
            if entry.match_mode == MatchMode.EXACT:
                suggestion = (
                    f"Set `strict: false` and `match_mode: boundary` (or `regex`) for "
                    f"{entry.canonical!r} to avoid false matches inside compounds "
                    "(e.g. 観光, 光景)."
                )
            else:
                suggestion = (
                    f"Consider setting `strict: false` for 1-character kanji {entry.canonical!r} "
                    "to reduce strict verification false positives."
                )
            diagnostics.append(
                BindingDiagnostic(
                    code=FlagCode.WARN_SINGLE_KANJI_STRICT.value,
                    severity=FlagSeverity.WARNING,
                    canonical=entry.canonical,
                    message=(
                        f"Single-character kanji binding {entry.canonical!r} has `strict: true` "
                        f"(match_mode={entry.match_mode.value})."
                    ),
                    suggestion=suggestion,
                )
            )

        # 2. Explicit Simplified/Traditional script mismatch checks on variant fields
        explicit_zh_checks: tuple[tuple[str, str | None, TargetLang], ...] = (
            ("zh-Hans", entry.zh_hans, TargetLang.ZH_HANS),
            ("zh-Hant", entry.zh_hant, TargetLang.ZH_HANT),
            ("zh-HK", entry.zh_hk, TargetLang.ZH_HK),
        )
        checked_targets: set[TargetLang] = set()
        for field_label, field_value, field_lang in explicit_zh_checks:
            if field_value is None:
                continue
            checked_targets.add(field_lang)
            violations = find_script_violations(field_value, field_lang)
            if violations:
                chars_str = "".join(violations)
                expected_script = (
                    "Simplified Chinese"
                    if is_simplified_chinese(field_lang)
                    else "Traditional Chinese"
                )
                found_script = (
                    "Traditional" if is_simplified_chinese(field_lang) else "Simplified"
                )
                diagnostics.append(
                    BindingDiagnostic(
                        code=FlagCode.WARN_ZH_SCRIPT_MISMATCH.value,
                        severity=FlagSeverity.WARNING,
                        canonical=entry.canonical,
                        message=(
                            f"Binding {entry.canonical!r} field `{field_label}` ({field_value!r}) "
                            f"contains {found_script} character(s) {chars_str!r} incompatible "
                            f"with {expected_script}."
                        ),
                        suggestion=(
                            f"Replace {chars_str!r} in `{field_label}` with {expected_script} "
                            "characters."
                        ),
                    )
                )

        # 2b. Check fallback `zh` (or `zh-Hant` -> `zh-HK`) against requested Chinese target
        if (
            resolved_target is not None
            and is_chinese(resolved_target)
            and resolved_target not in checked_targets
        ):
            resolved_value = entry.resolve_target(resolved_target)
            if resolved_value is not None:
                violations = find_script_violations(resolved_value, resolved_target)
                if violations:
                    chars_str = "".join(violations)
                    expected_script = (
                        "Simplified Chinese"
                        if is_simplified_chinese(resolved_target)
                        else "Traditional Chinese"
                    )
                    found_script = (
                        "Traditional"
                        if is_simplified_chinese(resolved_target)
                        else "Simplified"
                    )
                    diagnostics.append(
                        BindingDiagnostic(
                            code=FlagCode.WARN_ZH_SCRIPT_MISMATCH.value,
                            severity=FlagSeverity.WARNING,
                            canonical=entry.canonical,
                            message=(
                                f"Binding {entry.canonical!r} resolved value {resolved_value!r} "
                                f"for target `{resolved_target.value}` contains {found_script} "
                                f"character(s) {chars_str!r}."
                            ),
                            suggestion=(
                                f"Add an explicit `{resolved_target.value}` field with "
                                f"{expected_script} characters."
                            ),
                        )
                    )

        # 3. Missing target variant coverage
        if (
            resolved_target is not None
            and resolved_target != TargetLang.JA
            and entry.resolve_target(resolved_target) is None
        ):
            diagnostics.append(
                BindingDiagnostic(
                    code=FlagCode.WARN_MISSING_TARGET_VARIANT.value,
                    severity=FlagSeverity.WARNING,
                    canonical=entry.canonical,
                    message=(
                        f"Binding {entry.canonical!r} has no mapping for target "
                        f"`{resolved_target.value}`."
                    ),
                    suggestion=(
                        f"Add `{resolved_target.value}` (or shared `zh` for Chinese targets) "
                        f"to {entry.canonical!r}."
                    ),
                )
            )

    return tuple(diagnostics)
