"""Tests for stackable YAML/TOML bindings, alias normalization, match_mode, and diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest

from kotosub.bindings import (
    check_cue_bindings,
    diagnose_bindings,
    find_script_violations,
    load_bindings,
    load_zh_script_table,
    normalize_aliases,
    normalize_cues,
    select_active_bindings,
    source_matches_entry,
    target_matches_entry,
)
from kotosub.languages import TargetLang
from kotosub.models import BindingEntry, BindingError, Cue, FlagCode, MatchMode


def test_stacked_yaml_and_toml_left_to_right_overrides(tmp_path: Path) -> None:
    series_yaml = tmp_path / "series.yaml"
    series_yaml.write_text(
        """
version: 1
meta:
  name: "series-base"
defaults:
  strict: true
  match_mode: "exact"
context_notes:
  - "Hikari uses 'あたし' and speaks casually."
simple:
  学園祭:
    zh-Hans: 学园祭
    zh-Hant: 學園祭
    en: School Festival
  レン: Ren
entries:
  - canonical: "星野光"
    asr_aliases: ["星野ひかり", "ほしのひかり"]
    zh: "星野光"
    en: "Hikari Hoshino"
    note: "Protagonist"
  - canonical: "タクシー"
    zh-Hans: "出租车"
    zh-Hant: "計程車"
    en: "taxi"
  - canonical: "旧称"
    zh: "旧称"
    en: "Old Name"
""",
        encoding="utf-8",
    )

    ep04_toml = tmp_path / "ep04.toml"
    ep04_toml.write_text(
        """
version = 1
context_notes = [
  "Hikari uses 'あたし' and speaks casually.",
  "Ren speaks politely to teachers.",
]

[simple]
"生徒会" = "学生会"

[[entries]]
canonical = "タクシー"
zh-HK = "的士"

[[entries]]
canonical = "星野光"
en = "Hoshino Hikari"

[[entries]]
canonical = "旧称"
disabled = true
""",
        encoding="utf-8",
    )

    merged = load_bindings([series_yaml, ep04_toml])
    by_canon = merged.by_canonical()

    # Stacked override preserves prior fields on partial update
    assert by_canon["タクシー"].resolve_target("zh-Hans") == "出租车"
    assert by_canon["タクシー"].resolve_target("zh-Hant") == "計程車"
    assert by_canon["タクシー"].resolve_target("zh-HK") == "的士"
    assert by_canon["星野光"].en == "Hoshino Hikari"
    assert by_canon["星野光"].asr_aliases == ("星野ひかり", "ほしのひかり")
    assert by_canon["星野光"].zh == "星野光"

    # Simple shorthand: Latin -> en, CJK -> zh
    assert by_canon["レン"].en == "Ren"
    assert by_canon["生徒会"].zh == "学生会"
    assert by_canon["学園祭"].zh_hans == "学园祭"

    # Disabled entry removed from active entries & recorded
    assert "旧称" not in by_canon
    assert "旧称" in merged.disabled_canonicals

    # Context notes concatenated and deduplicated preserving order
    assert merged.context_notes == (
        "Hikari uses 'あたし' and speaks casually.",
        "Ren speaks politely to teachers.",
    )

    # Override trace records overridden & disabled actions
    actions = {(rec.canonical, rec.action) for rec in merged.override_trace}
    assert ("タクシー", "overridden") in actions
    assert ("星野光", "overridden") in actions
    assert ("旧称", "disabled") in actions
    assert len(merged.source_hashes) == 2
    assert len(merged.combined_hash) == 64

    # Re-enabling a previously disabled binding in a 3rd stacked file
    ep05_yaml = tmp_path / "ep05.yaml"
    ep05_yaml.write_text(
        """
version: 1
entries:
  - canonical: "旧称"
    zh: "回归旧称"
    en: "Restored Name"
""",
        encoding="utf-8",
    )
    restored = load_bindings([series_yaml, ep04_toml, ep05_yaml])
    assert "旧称" in restored.by_canonical()
    assert "旧称" not in restored.disabled_canonicals
    assert restored.by_canonical()["旧称"].en == "Restored Name"
    assert any(
        rec.canonical == "旧称" and rec.action == "reenabled"
        for rec in restored.override_trace
    )


def test_binding_loader_rejects_invalid_schema_and_files(tmp_path: Path) -> None:
    bad_ext = tmp_path / "glossary.json"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(BindingError, match="Unsupported binding file extension"):
        load_bindings([bad_ext])

    bad_schema = tmp_path / "bad.yaml"
    bad_schema.write_text(
        "version: 1\nentries:\n  - canonical: 光\n    bogus: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(BindingError, match="Schema validation error"):
        load_bindings([bad_schema])

    bad_ver = tmp_path / "v2.yaml"
    bad_ver.write_text("version: 2\n", encoding="utf-8")
    with pytest.raises(BindingError):
        load_bindings([bad_ver])

    with pytest.raises(BindingError, match="not found"):
        load_bindings([tmp_path / "does_not_exist.yaml"])


def test_longest_match_first_alias_normalization_and_immutable_cues(tmp_path: Path) -> None:
    bfile = tmp_path / "aliases.yaml"
    bfile.write_text(
        """
version: 1
entries:
  - canonical: "光"
    asr_aliases: ["ひかり"]
    zh: "光"
    strict: false
    match_mode: "boundary"
  - canonical: "星野光"
    asr_aliases: ["ほしのひかり", "星野ひかり"]
    zh: "星野光"
""",
        encoding="utf-8",
    )
    merged = load_bindings([bfile])

    # "ほしのひかり" (6 chars) must win over "ひかり" (3 chars)
    normalized = normalize_aliases("ほしのひかりとひかりは親友だ", merged)
    assert normalized == "星野光と光は親友だ"

    raw_cue = Cue(cue_id=1, start_ms=0, end_ms=2000, raw_text="星野ひかりが来た")
    norm_cues = normalize_cues((raw_cue,), merged)
    assert norm_cues[0].raw_text == "星野ひかりが来た"
    assert norm_cues[0].normalized_text == "星野光が来た"
    assert raw_cue.normalized_text is None


def test_match_mode_edge_cases_hikari_vs_kanko_kokei() -> None:
    exact_hikari = BindingEntry(
        canonical="光", zh="光", en="Hikari", strict=True, match_mode=MatchMode.EXACT
    )
    boundary_hikari = BindingEntry(
        canonical="光", zh="光", en="Hikari", strict=False, match_mode=MatchMode.BOUNDARY
    )
    regex_hikari = BindingEntry(
        canonical=r"(?<![観日])光(?![景線])",
        zh="光",
        en="Hikari",
        strict=True,
        match_mode=MatchMode.REGEX,
    )

    # Exact matches inside compounds (why 1-kanji strict exact is risky)
    assert source_matches_entry("観光に行く", exact_hikari)
    assert source_matches_entry("美しい光景だ", exact_hikari)
    assert source_matches_entry("光が来た", exact_hikari)

    # Boundary avoids kanji compounds (観光, 光景, 日光) while matching standalone uses
    assert not source_matches_entry("観光に行く", boundary_hikari)
    assert not source_matches_entry("美しい光景だ", boundary_hikari)
    assert not source_matches_entry("日光がまぶしい", boundary_hikari)
    assert source_matches_entry("光が来た", boundary_hikari)
    assert source_matches_entry("「光」と呼んだ", boundary_hikari)
    assert source_matches_entry("ねえ、光、聞いて", boundary_hikari)
    assert source_matches_entry("光ちゃんおはよう", boundary_hikari)
    assert source_matches_entry("おはよう光", boundary_hikari)

    # Regex mode
    assert not source_matches_entry("観光に行く", regex_hikari)
    assert not source_matches_entry("光景を見る", regex_hikari)
    assert source_matches_entry("光が来た", regex_hikari)

    # Katakana boundary mode
    katakana_ren = BindingEntry(canonical="レン", en="Ren", match_mode=MatchMode.BOUNDARY)
    assert source_matches_entry("レンが笑った", katakana_ren)
    assert not source_matches_entry("カレンダーを見る", katakana_ren)
    assert not source_matches_entry("オレンジジュース", katakana_ren)


def test_english_case_insensitive_and_boundary_target_matching() -> None:
    exact_entry = BindingEntry(canonical="学園祭", en="School Festival", match_mode=MatchMode.EXACT)
    assert target_matches_entry("Welcome to the school festival!", exact_entry, TargetLang.EN)
    assert target_matches_entry("SCHOOL FESTIVAL starts now.", exact_entry, TargetLang.EN)
    assert not target_matches_entry("Welcome to the festival!", exact_entry, TargetLang.EN)

    boundary_ren = BindingEntry(canonical="レン", en="Ren", match_mode=MatchMode.BOUNDARY)
    assert target_matches_entry("ren's notebook is here.", boundary_ren, TargetLang.EN)
    assert target_matches_entry("Hello, REN!", boundary_ren, TargetLang.EN)
    assert not target_matches_entry("This is a different parent.", boundary_ren, TargetLang.EN)

    # Chinese target matching allows adjacent Han characters even when source uses boundary
    boundary_hikari = BindingEntry(canonical="光", zh="光", match_mode=MatchMode.BOUNDARY)
    assert target_matches_entry("光来了", boundary_hikari, TargetLang.ZH_HANS)


def test_active_slice_selection_and_cue_verification(tmp_path: Path) -> None:
    bfile = tmp_path / "slice.yaml"
    bfile.write_text(
        """
version: 1
entries:
  - canonical: "星野光"
    zh: "星野光"
    en: "Hikari Hoshino"
    strict: true
  - canonical: "光"
    zh: "光"
    en: "Hikari"
    strict: false
    match_mode: "boundary"
  - canonical: "タクシー"
    zh-Hans: "出租车"
    strict: true
""",
        encoding="utf-8",
    )
    merged = load_bindings([bfile])

    # Batch has 観光 (must NOT trigger boundary 光) and lookback has 星野光
    selected = select_active_bindings(
        ["観光に行こう"],
        merged,
        lookback_texts=["星野光が言った"],
        target=TargetLang.ZH_HANS,
    )
    assert [e.canonical for e in selected] == ["星野光"]

    # Target filtering skips entries without English translation (タクシー has zh-Hans only)
    selected_en = select_active_bindings(
        ["タクシーに乗ろう"], merged, target=TargetLang.EN
    )
    assert selected_en == ()

    # Verification flags missing strict binding, ignores non-strict
    flags = check_cue_bindings(
        "星野光がタクシーに乗った",
        "星野光坐上了计程车",
        merged,
        TargetLang.ZH_HANS,
        cue_id=7,
    )
    assert len(flags) == 1
    assert flags[0].cue_id == 7
    assert flags[0].code == FlagCode.ERR_BINDING_MISSING.value


def test_diagnostics_single_kanji_and_zh_script_mismatch(tmp_path: Path) -> None:
    bfile = tmp_path / "diag.yaml"
    bfile.write_text(
        """
version: 1
entries:
  - canonical: "光"
    zh-Hans: "光"
    strict: true
    match_mode: "exact"
  - canonical: "学園祭"
    zh-Hans: "學園祭"
    zh-Hant: "学园祭"
    zh-HK: "出租车"
  - canonical: "神社"
    zh: "神社"
""",
        encoding="utf-8",
    )
    merged = load_bindings([bfile])

    diags_hans = diagnose_bindings(merged, target=TargetLang.ZH_HANS)
    codes = [d.code for d in diags_hans]
    assert FlagCode.WARN_SINGLE_KANJI_STRICT.value in codes
    assert codes.count(FlagCode.WARN_ZH_SCRIPT_MISMATCH.value) == 3

    # Check missing target variant warning for English
    diags_en = diagnose_bindings(merged, target=TargetLang.EN)
    assert any(d.code == FlagCode.WARN_MISSING_TARGET_VARIANT.value for d in diags_en)


def test_zh_script_table_disjoint_and_accurate() -> None:
    simp_only, trad_only = load_zh_script_table()
    assert len(simp_only) > 200
    assert len(trad_only) > 200
    assert simp_only.isdisjoint(trad_only)

    assert find_script_violations("欢迎来到学园祭，坐出租车去吧", TargetLang.ZH_HANS) == ()
    assert find_script_violations("歡迎來到學園祭，坐計程車去吧", TargetLang.ZH_HANT) == ()
    assert find_script_violations("歡迎來到學園祭，搭的士去啦", TargetLang.ZH_HK) == ()

    assert "學" in find_script_violations("欢迎来到學園祭", TargetLang.ZH_HANS)
    assert "学" in find_script_violations("歡迎來到学园祭", TargetLang.ZH_HANT)
    assert "车" in find_script_violations("搭出租车", TargetLang.ZH_HK)
