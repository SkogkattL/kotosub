"""Stackable YAML/TOML terminology bindings loader, normalizer, and matcher."""

from kotosub.bindings.loader import load_bindings
from kotosub.bindings.matcher import (
    check_cue_bindings,
    diagnose_bindings,
    find_script_violations,
    is_single_kanji,
    load_zh_script_table,
    normalize_aliases,
    normalize_cues,
    select_active_bindings,
    source_matches_entry,
    target_matches_entry,
)

__all__ = [
    "check_cue_bindings",
    "diagnose_bindings",
    "find_script_violations",
    "is_single_kanji",
    "load_bindings",
    "load_zh_script_table",
    "normalize_aliases",
    "normalize_cues",
    "select_active_bindings",
    "source_matches_entry",
    "target_matches_entry",
]
