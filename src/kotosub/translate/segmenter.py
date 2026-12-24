"""Stage 2.5: Deterministic Japanese ASR hallucination filter & SOV clause resegmentation."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Final

from kotosub.config import SegmentConfig
from kotosub.models import Cue, OperatingMode, VocalizationPolicy, WordTimestamp

# Punctuation/symbol strip for core content inspection (preserves U+30FC kana ー)
_STRIP_PUNCT_RE: Final[re.Pattern[str]] = re.compile(
    r"[\s\u3000。、，．,.！？!?…‥・･〜～—\-_♪♫♬♩★☆●○◎◇◆■□▲△▼▽"
    r"「」『』【】（）()\[\]{}<>〈〉《》\"'`~*+#=/:;|\\]+"
)

# Known Japanese Whisper/ASR phantom outro and broadcast credit hallucinations
_HALLUCINATION_PHRASE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"ご視聴(いただき|頂き)?ありがとう(ございました|ございます)?"),
    re.compile(r"最後まで(ご視聴|ご覧)(いただき|頂き)?ありがとう"),
    re.compile(r"チャンネル登録.{0,14}(お願い|よろしく)"),
    re.compile(r"(高評価|グッドボタン|いいね).{0,14}(お願い|よろしく)"),
    re.compile(r"^(字幕|翻訳)(制作|協力|提供|担当)"),
    re.compile(r"提供.{0,18}でお送り(しました|します)"),
    re.compile(r"次回もお楽しみに"),
    re.compile(r"^(MBC|KBS|SBS)ニュース", re.IGNORECASE),
    re.compile(r"^(Amara\.org|Subtitles\s+by|Translated\s+by)", re.IGNORECASE),
    re.compile(r"(また)?次回の動画でお会いしましょう"),
)

# ASMR non-vocal foley sound trigger artifact units (rain, tapping, ear-cleaning)
# Breath/moan vocalization units (`はぁ`, `はあ`, `ふー`, `ふう`, `すぅ`, `すう`) are split out
# so `vocalization_policy` can explicitly drop, compact, or keep human vocalizations.
_ASMR_FOLEY_TRIGGER_UNITS: Final[tuple[str, ...]] = (
    "しー",
    "すー",
    "ざー",
    "ざあ",
    "さー",
    "ぷつ",
    "ぽつ",
    "ぱち",
    "こつ",
    "かち",
    "ぺちゃ",
    "じょり",
    "がり",
    "ごり",
    "ぴちゃ",
    "ぽた",
    "しゅ",
    "ずず",
    "ぷしゅ",
    "シー",
    "スー",
    "ザー",
    "ザア",
    "サー",
    "プツ",
    "ポツ",
    "パチ",
    "コツ",
    "カチ",
    "ペチャ",
    "ジョリ",
    "ガリ",
    "ゴリ",
    "ピチャ",
    "ポタ",
    "シュ",
    "ズズ",
    "プシュ",
)

# ASMR unambiguous non-speech sound trigger artifact units (rain, tapping, ear-cleaning, breaths)
# Real Japanese lexical words (かた, かさ, さく, ぽん, ちゅ) are deliberately excluded.
_ASMR_TRIGGER_UNITS: Final[tuple[str, ...]] = (
    *_ASMR_FOLEY_TRIGGER_UNITS,
    "はぁ",
    "はあ",
    "ふー",
    "ふう",
    "すぅ",
    "すう",
    "ハァ",
    "ハア",
    "フー",
    "フウ",
    "スゥ",
    "スウ",
)

# Vocalization / breathing / gasp / moan atoms (normalized to Hiragana, sorted longest-first).
_VOCALIZATION_ATOMS: Final[tuple[str, ...]] = tuple(
    sorted(
        (
            "あぁっ",
            "んぁっ",
            "はぁっ",
            "ふぁっ",
            "ふぅっ",
            "あんっ",
            "やんっ",
            "あはっ",
            "あふっ",
            "んふっ",
            "ちゅっ",
            "ちゅー",
            "あはぁ",
            "はあぁ",
            "やぁっ",
            "ひゃっ",
            "んっあ",
            "じゅる",
            "じゅぽ",
            "ああ",
            "あぁ",
            "あっ",
            "あん",
            "あは",
            "あふ",
            "いい",
            "いっ",
            "いぁ",
            "いん",
            "うう",
            "うぅ",
            "うっ",
            "うぁ",
            "うあ",
            "ええ",
            "えっ",
            "おお",
            "おっ",
            "んん",
            "んっ",
            "んー",
            "んぁ",
            "んあ",
            "んふ",
            "んぅ",
            "んう",
            "はぁ",
            "はあ",
            "はっ",
            "はふ",
            "はー",
            "ふぅ",
            "ふう",
            "ふっ",
            "ふぁ",
            "ふあ",
            "ふー",
            "ひっ",
            "ひぁ",
            "ひあ",
            "ひぃ",
            "ひゃ",
            "くっ",
            "くぅ",
            "くう",
            "くぁ",
            "すぅ",
            "すう",
            "すー",
            "ぜぇ",
            "ぜえ",
            "ぜー",
            "やぁ",
            "やあ",
            "やっ",
            "やん",
            "ちゅ",
            "れろ",
            "ぺろ",
            "ずぽ",
            "あ",
            "ぁ",
            "い",
            "ぃ",
            "う",
            "ぅ",
            "え",
            "ぇ",
            "お",
            "ぉ",
            "ん",
            "は",
            "ふ",
            "ひ",
            "く",
        ),
        key=len,
        reverse=True,
    )
)
_VOCALIZATION_ATOMS_SET: Final[frozenset[str]] = frozenset(_VOCALIZATION_ATOMS)

# Unambiguous breath/moan/gasp units where even 2 consecutive repeats form a vocalization loop
_EXPLICIT_TWO_REPEAT_VOCAL_UNITS: Final[frozenset[str]] = frozenset(
    {
        "はぁ",
        "はあ",
        "はぁっ",
        "ふぅ",
        "ふう",
        "ふぅっ",
        "ぜぇ",
        "ぜえ",
        "あん",
        "あんっ",
        "んぁ",
        "んぁっ",
        "あっ",
        "あぁ",
        "あぁっ",
        "んっ",
        "んー",
        "ふぁ",
        "ふぁっ",
    }
)

# Explicit moan/gasp/breath roots used when validating mixed multi-token vocalization sequences
_EXPLICIT_VOCAL_ROOTS: Final[frozenset[str]] = frozenset(
    {
        "あ",
        "い",
        "う",
        "え",
        "お",
        "ん",
        "は",
        "ふ",
        "ひ",
        "く",
        "はぁ",
        "ふぅ",
        "あん",
        "んぁ",
        "ふぁ",
        "ぜぇ",
        "やぁ",
        "ちゅ",
    }
)

_SINGLE_VOCAL_RUN_BASES: Final[frozenset[str]] = frozenset(
    {"あ", "い", "う", "え", "お", "ん", "は", "ふ"}
)

_SMALL_TO_FULL_VOWEL: Final[dict[str, str]] = {
    "ぁ": "あ",
    "ぃ": "い",
    "ぅ": "う",
    "ぇ": "え",
    "ぉ": "お",
}

_VOCAL_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"[\s\u3000、。，．,.！？!?…‥・･〜～—\-「」『』()（）\[\]]+"
)

_INLINE_KANA_RUN_RE: Final[re.Pattern[str]] = re.compile(
    r"([あぁいぃうぅえぇおぉんアァイィウゥエェオォン])\1{3,}"
)

_INLINE_BREATH_LOOP_RE: Final[re.Pattern[str]] = re.compile(
    r"((?:はぁっ?|はあっ?|ふぅっ?|ふうっ?|あっ|あぁっ?|んっ|んぁっ?|あんっ?|ハァッ?|ハアッ?|フゥッ?|アッ|ンッ))"
    r"(?:[\s\u3000、,…‥・〜～\-]*\1){2,}"
)

# Isolated pure-noise tokens filtered only at very low confidence (< 0.40) in ASMR mode
_ASMR_ISOLATED_NOISE_UNITS: Final[frozenset[str]] = frozenset(
    {
        "しー",
        "すー",
        "ざー",
        "さー",
        "ぷつ",
        "ぽつ",
        "じょり",
        "ずず",
        "ぷしゅ",
        "シー",
        "スー",
        "ザー",
        "サー",
        "プツ",
        "ポツ",
        "ジョリ",
        "ズズ",
        "プシュ",
    }
)

# Sentence-ending punctuation where a clause is complete
_SENTENCE_END_CHARS: Final[frozenset[str]] = frozenset({"。", "！", "？", "!", "?"})
_CLOSING_QUOTE_BRACKETS: Final[str] = "」』）)\"'”’】》〉]"

# Clause conjunction / comma endings that make natural split points
_CLAUSE_BREAK_SUFFIXES: Final[tuple[str, ...]] = (
    "けれども",
    "けれど",
    "けど",
    "から",
    "のに",
    "ので",
    "たら",
    "なら",
    "ても",
    "でも",
    "、",
    ",",
)

# Left-cue endings that strongly indicate an incomplete SOV clause demanding continuation
_INCOMPLETE_LEFT_SUFFIXES: Final[tuple[str, ...]] = (
    "を",
    "が",
    "は",
    "に",
    "へ",
    "と",
    "も",
    "の",
    "で",
    "て",
)

# Unambiguous multi-character auxiliary/negation prefixes that must not be stranded
_DEPENDENT_RIGHT_PREFIXES: Final[tuple[str, ...]] = (
    "ませんでした",
    "いませんでした",
    "かもしれない",
    "かもしれません",
    "てしまった",
    "てしまう",
    "なかった",
    "ません",
    "いません",
    "いました",
    "でした",
    "ました",
    "ましょう",
    "だった",
    "だろう",
    "でしょう",
    "ちゃった",
    "ちゃう",
    "じゃった",
    "じゃう",
    "しまった",
    "しまう",
    "ていた",
    "ている",
    "てた",
    "たかった",
    "なきゃ",
    "らしい",
    "みたい",
    "ようだ",
    "けれど",
    "けど",
    "のに",
    "ので",
)

# Short auxiliaries (`ない`, `です`, `ます`, `たい`, `かも`, `てる`, `なく`) matched strictly as
# auxiliary continuations so lexical words (`たいへん`, `ないしょ`, `かもめ`, `てるてる`, `ますく`,
# `ですく`, `そうだね`) are never falsely treated as broken SOV predicates.
_SHORT_AUXILIARY_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:"
    r"(?:ない|です|ます|たい|かも|てる)"
    r"(?:$|[。！？!?、,]|(?:よ|ね|な|わ|か|の|ぞ|さ|ぜ|じゃん|んだ|んです|です|けど|けれど|から|のに|ので|って|で))"
    r"|なく(?:て|な|ちゃ)"
    r")"
)

# Single-character trailing particles/copulas: only dependent when standing alone as a token
_SINGLE_CHAR_DEPENDENT_TOKENS: Final[frozenset[str]] = frozenset(
    {"だ", "よ", "ね", "か", "て", "で", "を", "が", "は", "に", "へ", "と", "も", "の"}
)

_TRAILING_CASE_PARTICLES: Final[frozenset[str]] = frozenset(
    {"を", "が", "は", "に", "へ", "と", "も", "の", "で"}
)

_KANA_SINGLE_RE: Final[re.Pattern[str]] = re.compile(r"^[\u3040-\u309F\u30A0-\u30FF]$")
_ASCII_ALNUM_END_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9]$")
_ASCII_ALNUM_START_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9]")


def _strip_to_core(text: str) -> str:
    return _STRIP_PUNCT_RE.sub("", text.strip())


def _kata_to_hira(text: str) -> str:
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            chars.append(chr(code - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def _is_all_kana(text: str) -> bool:
    if not text:
        return False
    return all(
        ("\u3040" <= ch <= "\u309f") or ("\u30a0" <= ch <= "\u30ff") or ch == "ー"
        for ch in text
    )


def _is_single_vocal_run(hira_core: str) -> bool:
    """Return True if `hira_core` is an elongated (>=4) run of one vocalization kana."""
    stripped = hira_core.rstrip("っー")
    if len(stripped) < 4:
        return False
    normalized = "".join(_SMALL_TO_FULL_VOWEL.get(ch, ch) for ch in stripped)
    first = normalized[0]
    return first in _SINGLE_VOCAL_RUN_BASES and all(ch == first for ch in normalized)


def _find_repeated_vocal_unit(hira_core: str) -> str | None:
    """Return the repeated vocalization unit if `hira_core` is a concatenated vocal loop."""
    n = len(hira_core)
    if n < 4:
        return None
    for unit in _VOCALIZATION_ATOMS:
        ulen = len(unit)
        if ulen > n // 2:
            continue
        repeats = 0
        pos = 0
        while hira_core.startswith(unit, pos):
            repeats += 1
            pos += ulen
        if pos != n:
            continue
        if repeats >= 3:
            return unit
        if repeats >= 2 and unit in _EXPLICIT_TWO_REPEAT_VOCAL_UNITS:
            return unit
    return None


def _is_vocalization_token(hira_tok: str) -> bool:
    """Return True if a single punctuation-free Hiragana token is a vocalization syllable."""
    if not hira_tok or not _is_all_kana(hira_tok):
        return False
    if hira_tok in _VOCALIZATION_ATOMS_SET:
        return True
    stripped = hira_tok.rstrip("っー")
    if not stripped:
        return False
    if stripped in _VOCALIZATION_ATOMS_SET:
        return True
    if _is_single_vocal_run(hira_tok):
        return True
    if _find_repeated_vocal_unit(hira_tok) is not None:
        return True
    # Handle 2-3x elongated vowel/nasal token like "あああ" or "はぁぁ"
    collapsed = re.sub(r"(.)\1+", r"\1", stripped)
    if collapsed in _VOCALIZATION_ATOMS_SET:
        return True
    norm_collapsed = "".join(_SMALL_TO_FULL_VOWEL.get(ch, ch) for ch in collapsed)
    return norm_collapsed in _SINGLE_VOCAL_RUN_BASES


def _canonical_vocal_root(hira_tok: str) -> str:
    stripped = hira_tok.rstrip("っー")
    if not stripped:
        return hira_tok
    norm = "".join(_SMALL_TO_FULL_VOWEL.get(ch, ch) for ch in stripped)
    if len(set(norm)) == 1 and norm[0] in _SINGLE_VOCAL_RUN_BASES:
        return norm[0]
    vocal_prefixes = (
        "はぁ",
        "はあ",
        "ふぅ",
        "ふう",
        "あん",
        "んぁ",
        "んあ",
        "ふぁ",
        "ぜぇ",
        "やぁ",
        "ちゅ",
    )
    for prefix in vocal_prefixes:
        if stripped.startswith(prefix):
            return {
                "はあ": "はぁ",
                "ふう": "ふぅ",
                "んあ": "んぁ",
            }.get(prefix, prefix)
    return norm[:2] if len(norm) >= 2 else norm


def is_vocalization_loop(text: str) -> bool:
    """Return True iff `text` is a pure repetitive non-speech vocalization/breathing/moan loop.

    Strictly returns False for any cue containing Kanji, ASCII letters/digits, or
    real spoken Japanese words.
    """
    if _is_pure_symbol_or_empty(text):
        return False
    core = _strip_to_core(text)
    if not core or not _is_all_kana(core):
        return False

    hira_core = _kata_to_hira(core)
    if _is_single_vocal_run(hira_core):
        return True
    if _find_repeated_vocal_unit(hira_core) is not None:
        return True

    raw_tokens = [tok for tok in _VOCAL_TOKEN_SPLIT_RE.split(text.strip()) if tok]
    if len(raw_tokens) < 2:
        return False

    hira_tokens = [_kata_to_hira(_strip_to_core(tok)) for tok in raw_tokens]
    hira_tokens = [tok for tok in hira_tokens if tok]
    if len(hira_tokens) < 2:
        return False
    if not all(_is_vocalization_token(tok) for tok in hira_tokens):
        return False

    # Any token itself being an elongated run or loop makes a 2+ token sequence a vocal loop
    if any(
        _is_single_vocal_run(tok) or _find_repeated_vocal_unit(tok) is not None
        for tok in hira_tokens
    ):
        return True

    if len(hira_tokens) >= 3:
        roots = [_canonical_vocal_root(tok) for tok in hira_tokens]
        # Must either repeat a root or consist exclusively of explicit moan/breath roots
        if len(set(roots)) < len(roots):
            return True
        if all(root in _EXPLICIT_VOCAL_ROOTS for root in roots):
            return True

    return False


def _is_compacted_vocalization_cue(text: str) -> bool:
    """Return True if `text` is a concise compacted vocalization marker (e.g. 'ああ…', 'はぁ…')."""
    stripped = text.strip()
    if not stripped.endswith("…"):
        return False
    parts = [part for part in stripped.split("…") if part]
    if not parts or len(parts) > 2:
        return False
    return all(_is_vocalization_token(_kata_to_hira(_strip_to_core(part))) for part in parts)


def _compact_single_vocal_token(raw_tok: str) -> str:
    core = _strip_to_core(raw_tok)
    if not core:
        return raw_tok.strip()
    hira = _kata_to_hira(core)
    if _is_single_vocal_run(hira):
        c0 = core[0]
        trailing_sokuon = core[-1] if core[-1] in ("っ", "ッ") else ""
        return f"{c0}{c0}{trailing_sokuon}"
    rep_unit = _find_repeated_vocal_unit(hira)
    if rep_unit is not None:
        return core[: len(rep_unit)]
    # Collapse 3+ identical consecutive kana within a single vocalization token
    return re.sub(r"(.)\1{2,}", r"\1\1", core)


def compact_vocalization_text(text: str) -> str:
    """Collapse excessive repetitive kana/breathing loops into a concise normalized cue.

    Preserves all real spoken dialogue verbatim while collapsing pure vocalization loops
    (e.g. 'あああああああああ' -> 'ああ…', 'んんんんんん' -> 'んん…',
    'はぁ、はぁ、はぁ、はぁ' -> 'はぁ…') and inline excessive kana runs.
    """
    stripped = text.strip()
    if not stripped:
        return stripped

    if is_vocalization_loop(stripped):
        core = _strip_to_core(stripped)
        hira_core = _kata_to_hira(core)
        if _is_single_vocal_run(hira_core):
            c0 = core[0]
            trailing_sokuon = core[-1] if core[-1] in ("っ", "ッ") else ""
            return f"{c0}{c0}{trailing_sokuon}…"
        rep_unit = _find_repeated_vocal_unit(hira_core)
        if rep_unit is not None:
            return f"{core[: len(rep_unit)]}…"

        raw_tokens = [tok for tok in _VOCAL_TOKEN_SPLIT_RE.split(stripped) if _strip_to_core(tok)]
        chosen_units: list[str] = []
        seen_roots: set[str] = set()
        for raw_tok in raw_tokens:
            compacted_tok = _compact_single_vocal_token(raw_tok)
            root = _canonical_vocal_root(_kata_to_hira(compacted_tok))
            if root not in seen_roots:
                seen_roots.add(root)
                chosen_units.append(compacted_tok)
            if len(chosen_units) >= 2:
                break
        if chosen_units:
            return "…".join(chosen_units) + "…"
        return f"{core[:2]}…"

    # Mixed spoken dialogue: collapse excessive inline kana/breath loops, keep all spoken words
    compacted = _INLINE_KANA_RUN_RE.sub(lambda m: f"{m.group(1) * 2}…", stripped)
    compacted = _INLINE_BREATH_LOOP_RE.sub(lambda m: f"{m.group(1)}…", compacted)
    return compacted


def _is_pure_symbol_or_empty(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    core = _strip_to_core(stripped)
    if not core:
        return True
    if all(ch == "ー" for ch in core):
        return True
    return all(unicodedata.category(ch)[0] in ("P", "S", "Z", "C") for ch in core)


def _has_repeated_loop(core: str, *, max_unit_len: int, min_repeats: int) -> bool:
    n = len(core)
    if n < min_repeats:
        return False

    for unit_len in range(1, max_unit_len + 1):
        if unit_len * min_repeats > n:
            continue
        unit = core[:unit_len]
        repeats = n // unit_len
        if repeats < min_repeats:
            continue
        matched_len = 0
        idx = 0
        while idx + unit_len <= n and core[idx : idx + unit_len] == unit:
            matched_len += unit_len
            idx += unit_len
        if matched_len >= unit_len * min_repeats and matched_len / n >= 0.85:
            return True
    return False


def _is_asmr_trigger_loop(
    core: str,
    *,
    confidence: float | None,
    foley_only: bool = False,
) -> bool:
    # Isolated unambiguous non-speech noise tokens only at very low confidence (< 0.40)
    if (
        core in _ASMR_ISOLATED_NOISE_UNITS
        and confidence is not None
        and confidence < 0.40
    ):
        return True

    units = _ASMR_FOLEY_TRIGGER_UNITS if foley_only else _ASMR_TRIGGER_UNITS
    # Check explicit ASMR sound-artifact repetitions (e.g. しーしー, ざーざーざー, ぱちぱちぱち)
    for unit in units:
        if len(core) >= len(unit) * 2:
            repeats = 0
            pos = 0
            while core.startswith(unit, pos):
                repeats += 1
                pos += len(unit)
            if repeats >= 2 and pos == len(core):
                return True

    # Generic repetitive 1-2 mora kana loops (>= 3 repeats, e.g. ぱたぱたぱた, とんとんとん)
    if not foley_only and _is_all_kana(core) and _has_repeated_loop(
        core, max_unit_len=2, min_repeats=3
    ):
        return True

    # Very low-confidence single-kana mic bump / breath artifact
    return bool(
        not foley_only
        and len(core) == 1
        and _KANA_SINGLE_RE.match(core) is not None
        and confidence is not None
        and confidence < 0.35
    )


def _is_non_vocalization_hallucination(
    text: str,
    *,
    operating_mode: OperatingMode = OperatingMode.VIDEO,
    confidence: float | None = None,
) -> bool:
    """Detect broadcast outros, pure symbols/empty cues, and ASMR non-vocal foley loops."""
    if _is_pure_symbol_or_empty(text):
        return True

    normalized = text.strip()
    core = _strip_to_core(normalized)

    for pattern in _HALLUCINATION_PHRASE_PATTERNS:
        if pattern.search(normalized) or pattern.search(core):
            return True

    return operating_mode == OperatingMode.ASMR and _is_asmr_trigger_loop(
        core, confidence=confidence, foley_only=True
    )


def is_hallucination(
    text: str,
    *,
    operating_mode: OperatingMode = OperatingMode.VIDEO,
    confidence: float | None = None,
) -> bool:
    """Return `True` if `text` matches known Japanese ASR silence/BGM/ASMR hallucinations."""
    if _is_pure_symbol_or_empty(text):
        return True

    normalized = text.strip()
    core = _strip_to_core(normalized)

    for pattern in _HALLUCINATION_PHRASE_PATTERNS:
        if pattern.search(normalized) or pattern.search(core):
            return True

    # Repeated single char (>= 5x) or 1-3 char loop (>= 4x) covering >= 85% of cue
    if _has_repeated_loop(core, max_unit_len=1, min_repeats=5):
        return True
    if _has_repeated_loop(core, max_unit_len=3, min_repeats=4):
        return True

    return operating_mode == OperatingMode.ASMR and _is_asmr_trigger_loop(
        core, confidence=confidence
    )


def apply_vocalization_policy(
    cues: Sequence[Cue],
    policy: VocalizationPolicy,
    *,
    operating_mode: OperatingMode = OperatingMode.VIDEO,
    filter_hallucinations: bool = True,
) -> tuple[Cue, ...]:
    """Deterministically apply `drop`, `compact`, or `keep` to vocalization loop cues."""
    kept: list[Cue] = []
    for cue in cues:
        text = cue.source_text
        if filter_hallucinations and _is_non_vocalization_hallucination(
            text,
            operating_mode=operating_mode,
            confidence=cue.confidence,
        ):
            continue

        is_vocal = is_vocalization_loop(text)
        if is_vocal:
            if policy == VocalizationPolicy.DROP:
                continue
            if policy == VocalizationPolicy.KEEP:
                kept.append(cue.model_copy(update={"cue_id": len(kept) + 1}))
                continue
            # VocalizationPolicy.COMPACT
            compacted = compact_vocalization_text(text)
            updates: dict[str, object] = {
                "cue_id": len(kept) + 1,
                "raw_text": compacted,
                "words": (),
            }
            if cue.normalized_text is not None:
                updates["normalized_text"] = compacted
            kept.append(cue.model_copy(update=updates))
            continue

        # Non-vocalization cue: still drop generic non-vocal repetition hallucinations if enabled
        if filter_hallucinations and is_hallucination(
            text,
            operating_mode=operating_mode,
            confidence=cue.confidence,
        ):
            continue

        if policy == VocalizationPolicy.COMPACT:
            compacted_spoken = compact_vocalization_text(text)
            if compacted_spoken != text.strip():
                spoken_updates: dict[str, object] = {
                    "cue_id": len(kept) + 1,
                    "raw_text": compacted_spoken,
                    "words": (),
                }
                if cue.normalized_text is not None:
                    spoken_updates["normalized_text"] = compacted_spoken
                kept.append(cue.model_copy(update=spoken_updates))
                continue

        kept.append(cue.model_copy(update={"cue_id": len(kept) + 1}))

    return tuple(kept)


def filter_hallucination_cues(
    cues: Sequence[Cue],
    *,
    operating_mode: OperatingMode = OperatingMode.VIDEO,
    nsfw: bool = False,
    vocalization_policy: VocalizationPolicy | None = None,
) -> tuple[Cue, ...]:
    """Filter hallucinated ASR cues and deterministically re-index surviving cues from 1."""
    effective_policy = vocalization_policy
    if effective_policy is None and nsfw:
        effective_policy = VocalizationPolicy.COMPACT

    if effective_policy is not None:
        return apply_vocalization_policy(
            cues,
            effective_policy,
            operating_mode=operating_mode,
            filter_hallucinations=True,
        )

    kept: list[Cue] = []
    for cue in cues:
        if is_hallucination(
            cue.source_text,
            operating_mode=operating_mode,
            confidence=cue.confidence,
        ):
            continue
        kept.append(cue.model_copy(update={"cue_id": len(kept) + 1}))
    return tuple(kept)


def _join_ja_text(left: str, right: str) -> str:
    l_clean = left.strip()
    r_clean = right.strip()
    if not l_clean:
        return r_clean
    if not r_clean:
        return l_clean
    if _ASCII_ALNUM_END_RE.search(l_clean) and _ASCII_ALNUM_START_RE.search(r_clean):
        return f"{l_clean} {r_clean}"
    return f"{l_clean}{r_clean}"


def _ends_with_sentence_end(text: str) -> bool:
    stripped = text.strip().rstrip(_CLOSING_QUOTE_BRACKETS).strip()
    return bool(stripped) and stripped[-1] in _SENTENCE_END_CHARS


def _ends_with_incomplete_clause(text: str) -> bool:
    stripped = text.strip()
    if not stripped or _ends_with_sentence_end(stripped) or _ends_with_clause_break(stripped):
        return False
    return any(stripped.endswith(suffix) for suffix in _INCOMPLETE_LEFT_SUFFIXES)


def _starts_with_dependent_fragment(
    text: str,
    *,
    first_word: str | None = None,
) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if any(stripped.startswith(prefix) for prefix in _DEPENDENT_RIGHT_PREFIXES):
        return True
    token_to_check = first_word.strip() if first_word is not None else stripped
    if _SHORT_AUXILIARY_RE.match(token_to_check) is not None:
        return True
    # Check standalone single-character particle/copula token
    token_core = _strip_to_core(token_to_check)
    return token_core in _SINGLE_CHAR_DEPENDENT_TOKENS


def _starts_with_case_particle(
    text: str,
    *,
    first_word: str | None = None,
) -> bool:
    token_to_check = first_word.strip() if first_word is not None else text.strip()
    token_core = _strip_to_core(token_to_check)
    return token_core in _TRAILING_CASE_PARTICLES


def _ends_with_clause_break(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return any(stripped.endswith(suffix) for suffix in _CLAUSE_BREAK_SUFFIXES)


def _weighted_confidence(cues: Sequence[Cue]) -> float | None:
    weighted_sum = 0.0
    total_weight = 0.0
    plain_values: list[float] = []
    for cue in cues:
        if cue.confidence is None:
            continue
        plain_values.append(cue.confidence)
        weight = max(1, cue.duration_ms)
        weighted_sum += cue.confidence * weight
        total_weight += weight
    if not plain_values:
        return None
    if total_weight > 0.0:
        return min(1.0, max(0.0, weighted_sum / total_weight))
    return min(1.0, max(0.0, sum(plain_values) / len(plain_values)))


def _words_confidence(words: Sequence[WordTimestamp], fallback: float | None) -> float | None:
    values = [w.confidence for w in words if w.confidence is not None]
    if values:
        return min(1.0, max(0.0, sum(values) / len(values)))
    return fallback


def _merge_two_cues(left: Cue, right: Cue) -> Cue:
    merged_raw = _join_ja_text(left.raw_text, right.raw_text)
    merged_norm: str | None = None
    if left.normalized_text is not None and right.normalized_text is not None:
        merged_norm = _join_ja_text(left.normalized_text, right.normalized_text)

    merged_words: tuple[WordTimestamp, ...]
    if left.words and right.words:
        merged_words = left.words + right.words
    elif left.words and not right.words:
        merged_words = (
            *left.words,
            WordTimestamp(
                word=right.raw_text,
                start_ms=right.start_ms,
                end_ms=right.end_ms,
                confidence=right.confidence,
            ),
        )
    elif not left.words and right.words:
        merged_words = (
            WordTimestamp(
                word=left.raw_text,
                start_ms=left.start_ms,
                end_ms=left.end_ms,
                confidence=left.confidence,
            ),
            *right.words,
        )
    else:
        merged_words = ()

    start_ms = min(left.start_ms, right.start_ms)
    end_ms = max(left.end_ms, right.end_ms)
    return Cue(
        cue_id=left.cue_id,
        start_ms=start_ms,
        end_ms=max(start_ms, end_ms),
        raw_text=merged_raw,
        normalized_text=merged_norm,
        translated_text=None,
        words=merged_words,
        confidence=_weighted_confidence((left, right)),
        speaker_id=left.speaker_id,
        stem_kind=left.stem_kind,
    )


def _should_merge_adjacent(left: Cue, right: Cue, config: SegmentConfig) -> bool:
    # Hard boundaries: never merge across different stems or speaker IDs.
    if left.stem_kind != right.stem_kind:
        return False
    if left.speaker_id != right.speaker_id:
        return False

    # Never merge pure or compacted vocalization cues with adjacent dialogue.
    if (
        is_vocalization_loop(left.raw_text)
        or is_vocalization_loop(right.raw_text)
        or _is_compacted_vocalization_cue(left.raw_text)
        or _is_compacted_vocalization_cue(right.raw_text)
    ):
        return False

    # Do not merge across a completed sentence boundary.
    if _ends_with_sentence_end(left.raw_text):
        return False

    pause_ms = max(0, right.start_ms - left.end_ms)
    merged_duration = max(left.end_ms, right.end_ms) - min(left.start_ms, right.start_ms)
    merged_text = _join_ja_text(left.raw_text, right.raw_text)
    merged_len = len(merged_text)

    if merged_duration > config.max_cue_duration_ms:
        return False

    right_first_word = right.words[0].word if right.words else None
    broken_sov = _ends_with_incomplete_clause(left.raw_text) or _starts_with_dependent_fragment(
        right.raw_text, first_word=right_first_word
    )

    if broken_sov:
        sov_pause_budget = max(config.min_pause_ms * 2, 600)
        sov_char_budget = max(config.max_cue_chars_ja + 6, int(config.max_cue_chars_ja * 1.25))
        return pause_ms <= sov_pause_budget and merged_len <= sov_char_budget

    return pause_ms < config.min_pause_ms and merged_len <= config.max_cue_chars_ja


def _score_word_split(
    words: tuple[WordTimestamp, ...],
    split_idx: int,
    config: SegmentConfig,
) -> float:
    left_words = words[:split_idx]
    right_words = words[split_idx:]
    left_text = "".join(w.word for w in left_words).strip()
    right_text = "".join(w.word for w in right_words).strip()

    if not left_text or not right_text:
        return -1000.0

    score = 0.0
    gap_ms = max(0, right_words[0].start_ms - left_words[-1].end_ms)

    # Strong preference for sentence-ending punctuation
    if _ends_with_sentence_end(left_text):
        score += 110.0

    # Preference for genuine silence pauses >= min_pause_ms
    if gap_ms >= config.min_pause_ms:
        score += 65.0 + min(35.0, (gap_ms - config.min_pause_ms) / 25.0)
    elif gap_ms > 0:
        score += min(20.0, gap_ms / 15.0)

    # Preference for clause-break conjunctions / commas
    if _ends_with_clause_break(left_text):
        score += 45.0

    # SOV clause protection: heavily penalize stranding predicates/negations/particles
    first_right_word = right_words[0].word
    if _starts_with_dependent_fragment(right_text, first_word=first_right_word):
        score -= 130.0
    if _starts_with_case_particle(right_text, first_word=first_right_word):
        score -= 110.0
    if _ends_with_incomplete_clause(left_text):
        score -= 95.0

    # Discourage tiny 1-char or sub-200ms fragments
    left_dur = max(0, left_words[-1].end_ms - left_words[0].start_ms)
    right_dur = max(0, right_words[-1].end_ms - right_words[0].start_ms)
    if len(left_text) < 2 or len(right_text) < 2:
        score -= 55.0
    if left_dur < 200 or right_dur < 200:
        score -= 30.0

    # Reward splits that bring both halves within target char & duration limits
    if (
        len(left_text) <= config.max_cue_chars_ja
        and len(right_text) <= config.max_cue_chars_ja
        and left_dur <= config.max_cue_duration_ms
        and right_dur <= config.max_cue_duration_ms
    ):
        score += 30.0

    # Gentle preference toward balanced halves
    total_chars = len(left_text) + len(right_text)
    ratio = len(left_text) / total_chars if total_chars > 0 else 0.5
    score -= abs(ratio - 0.5) * 20.0

    return score


def _build_cue_from_words(
    parent: Cue,
    words: tuple[WordTimestamp, ...],
) -> Cue:
    text = "".join(w.word for w in words).strip()
    start_ms = words[0].start_ms
    end_ms = max(start_ms, words[-1].end_ms)
    return Cue(
        cue_id=parent.cue_id,
        start_ms=start_ms,
        end_ms=end_ms,
        raw_text=text,
        normalized_text=None,
        translated_text=None,
        words=words,
        confidence=_words_confidence(words, parent.confidence),
        speaker_id=parent.speaker_id,
        stem_kind=parent.stem_kind,
    )


def _split_wordless_cue(cue: Cue, config: SegmentConfig) -> list[Cue]:
    """Fallback splitter for overly long cues that lack word-level timestamps."""
    text = cue.raw_text.strip()
    if len(text) <= config.max_cue_chars_ja and cue.duration_ms <= config.max_cue_duration_ms:
        return [cue]

    best_pos: int | None = None
    best_score = -1e9
    for idx in range(2, len(text) - 1):
        left_part = text[:idx].strip()
        right_part = text[idx:].strip()
        if not left_part or not right_part:
            continue

        score = 0.0
        if _ends_with_sentence_end(left_part):
            score += 100.0
        elif _ends_with_clause_break(left_part):
            score += 50.0
        else:
            continue

        if _starts_with_dependent_fragment(right_part):
            score -= 130.0
        if _ends_with_incomplete_clause(left_part):
            score -= 95.0

        ratio = len(left_part) / len(text)
        score -= abs(ratio - 0.5) * 20.0
        if score > best_score:
            best_score = score
            best_pos = idx

    if best_pos is None or best_score < 0.0:
        return [cue]

    left_text = text[:best_pos].strip()
    right_text = text[best_pos:].strip()
    ratio = len(left_text) / len(text)
    split_ms = cue.start_ms + round(cue.duration_ms * ratio)
    split_ms = min(cue.end_ms, max(cue.start_ms, split_ms))

    left_cue = cue.model_copy(
        update={
            "end_ms": split_ms,
            "raw_text": left_text,
            "normalized_text": None,
            "words": (),
        }
    )
    right_cue = cue.model_copy(
        update={
            "start_ms": split_ms,
            "raw_text": right_text,
            "normalized_text": None,
            "words": (),
        }
    )
    return _split_wordless_cue(left_cue, config) + _split_wordless_cue(right_cue, config)


def _split_long_cue(cue: Cue, config: SegmentConfig) -> list[Cue]:
    if is_vocalization_loop(cue.raw_text) or _is_compacted_vocalization_cue(cue.raw_text):
        return [cue]
    too_long_dur = cue.duration_ms > config.max_cue_duration_ms
    too_long_chars = len(cue.raw_text.strip()) > config.max_cue_chars_ja
    if not too_long_dur and not too_long_chars:
        return [cue]

    if len(cue.words) < 2:
        return _split_wordless_cue(cue, config)

    best_idx = 1
    best_score = -1e9
    for idx in range(1, len(cue.words)):
        candidate_score = _score_word_split(cue.words, idx, config)
        if candidate_score > best_score:
            best_score = candidate_score
            best_idx = idx

    # Avoid tearing apart a protected SOV fragment when only mildly over character count
    severely_long = too_long_dur or len(cue.raw_text.strip()) > int(config.max_cue_chars_ja * 1.35)
    if best_score < -60.0 and not severely_long:
        return [cue]

    left_cue = _build_cue_from_words(cue, cue.words[:best_idx])
    right_cue = _build_cue_from_words(cue, cue.words[best_idx:])

    # Guard against degenerate zero-progress splits
    if not left_cue.raw_text or not right_cue.raw_text:
        return [cue]

    return _split_long_cue(left_cue, config) + _split_long_cue(right_cue, config)


def resegment_sov_cues(
    cues: Sequence[Cue],
    config: SegmentConfig,
) -> tuple[Cue, ...]:
    """Deterministically resegment Japanese cues to repair split SOV predicates & long cues."""
    if not cues:
        return ()

    # Pass 1: Merge split-predicate / short-pause fragments across compatible adjacent cues.
    merged: list[Cue] = [cues[0]]
    for nxt in cues[1:]:
        prev = merged[-1]
        if _should_merge_adjacent(prev, nxt, config):
            merged[-1] = _merge_two_cues(prev, nxt)
        else:
            merged.append(nxt)

    # Pass 2: Split overly long cues at optimal sentence/pause/clause word boundaries.
    final_cues: list[Cue] = []
    for cue in merged:
        final_cues.extend(_split_long_cue(cue, config))

    # Re-index sequentially starting from 1.
    return tuple(
        cue.model_copy(update={"cue_id": idx}) for idx, cue in enumerate(final_cues, start=1)
    )


def process_stage2_5(
    cues: Sequence[Cue],
    config: SegmentConfig,
    *,
    operating_mode: OperatingMode = OperatingMode.VIDEO,
    nsfw: bool = False,
    vocalization_policy: VocalizationPolicy | None = None,
) -> tuple[Cue, ...]:
    """Run Stage 2.5 deterministic hallucination/vocalization filtering & SOV resegmentation."""
    result: tuple[Cue, ...] = tuple(cues)
    effective_policy = (
        vocalization_policy
        if vocalization_policy is not None
        else (
            config.vocalization_policy
            if config.vocalization_policy is not None
            else (VocalizationPolicy.COMPACT if nsfw else None)
        )
    )
    if effective_policy is not None:
        result = apply_vocalization_policy(
            result,
            effective_policy,
            operating_mode=operating_mode,
            filter_hallucinations=config.filter_hallucinations,
        )
    elif config.filter_hallucinations:
        result = filter_hallucination_cues(result, operating_mode=operating_mode)
    if config.resegment_clauses:
        result = resegment_sov_cues(result, config)
    return result
