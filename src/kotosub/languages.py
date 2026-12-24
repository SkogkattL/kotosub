"""Canonical BCP-47 language resolution and binding fallback chains.

FROZEN CONTRACT (Milestone 1). Do not modify without lead approval.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final


class TargetLang(StrEnum):
    """Canonical BCP-47 target language tags supported by kotosub v0.1."""

    ZH_HANS = "zh-Hans"
    ZH_HANT = "zh-Hant"
    ZH_HK = "zh-HK"
    EN = "en"
    JA = "ja"


ALL_CANONICAL_LANGS: Final[tuple[TargetLang, ...]] = (
    TargetLang.ZH_HANS,
    TargetLang.ZH_HANT,
    TargetLang.ZH_HK,
    TargetLang.EN,
    TargetLang.JA,
)

LANGUAGE_ALIASES: Final[dict[str, TargetLang]] = {
    # Simplified Chinese (Mainland)
    "zh-hans": TargetLang.ZH_HANS,
    "zh": TargetLang.ZH_HANS,
    "cn": TargetLang.ZH_HANS,
    "zh-cn": TargetLang.ZH_HANS,
    "sc": TargetLang.ZH_HANS,
    # Traditional Chinese (Taiwan)
    "zh-hant": TargetLang.ZH_HANT,
    "zh-tw": TargetLang.ZH_HANT,
    "tw": TargetLang.ZH_HANT,
    "tc": TargetLang.ZH_HANT,
    # Traditional Chinese (Hong Kong)
    "zh-hk": TargetLang.ZH_HK,
    "hk": TargetLang.ZH_HK,
    "zh-hant-hk": TargetLang.ZH_HK,
    # English
    "en": TargetLang.EN,
    "en-us": TargetLang.EN,
    "en-gb": TargetLang.EN,
    # Japanese original
    "ja": TargetLang.JA,
    "jp": TargetLang.JA,
    "ja-jp": TargetLang.JA,
}

_FALLBACK_CHAINS: Final[dict[TargetLang, tuple[str, ...]]] = {
    TargetLang.ZH_HANS: ("zh-Hans", "zh"),
    TargetLang.ZH_HANT: ("zh-Hant", "zh"),
    TargetLang.ZH_HK: ("zh-HK", "zh-Hant", "zh"),
    TargetLang.EN: ("en",),
    TargetLang.JA: ("canonical",),
}

_DISPLAY_NAMES: Final[dict[TargetLang, str]] = {
    TargetLang.ZH_HANS: "Simplified Chinese (Mainland)",
    TargetLang.ZH_HANT: "Traditional Chinese (Taiwan)",
    TargetLang.ZH_HK: "Traditional Chinese (Hong Kong)",
    TargetLang.EN: "English",
    TargetLang.JA: "Japanese (Original)",
}


def resolve_language(tag: str | TargetLang) -> TargetLang:
    """Resolve a canonical BCP-47 tag or accepted alias to a `TargetLang`.

    Matching is case-insensitive and normalizes underscores (`_`) to hyphens (`-`).
    Raises `ValueError` if the tag is unrecognized.
    """
    if isinstance(tag, TargetLang):
        return tag
    normalized = tag.strip().lower().replace("_", "-")
    resolved = LANGUAGE_ALIASES.get(normalized)
    if resolved is None:
        canonical = ", ".join(lang.value for lang in ALL_CANONICAL_LANGS)
        raise ValueError(
            f"Unsupported target language {tag!r}. "
            f"Supported canonical tags: {canonical} "
            f"(aliases: zh, cn, zh-cn, sc, tw, zh-tw, tc, hk, zh-hant-hk, en-us, en-gb, jp, ja-jp)."
        )
    return resolved


def binding_fallback_chain(target: TargetLang | str) -> tuple[str, ...]:
    """Return the deterministic binding field lookup chain for a target language."""
    resolved = resolve_language(target)
    return _FALLBACK_CHAINS[resolved]


def is_chinese(target: TargetLang | str) -> bool:
    """Return True if the target language is any Chinese variant."""
    resolved = resolve_language(target)
    return resolved in (TargetLang.ZH_HANS, TargetLang.ZH_HANT, TargetLang.ZH_HK)


def is_simplified_chinese(target: TargetLang | str) -> bool:
    """Return True if the target language uses Simplified Chinese script."""
    return resolve_language(target) == TargetLang.ZH_HANS


def is_traditional_chinese(target: TargetLang | str) -> bool:
    """Return True if the target language uses Traditional Chinese script."""
    return resolve_language(target) in (TargetLang.ZH_HANT, TargetLang.ZH_HK)


def language_display_name(target: TargetLang | str) -> str:
    """Return a human-readable display name for a canonical language."""
    return _DISPLAY_NAMES[resolve_language(target)]
