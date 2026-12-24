"""Tests for model catalog filtering, hardware presets, and configuration quirk guardrails."""

from __future__ import annotations

from pathlib import Path

import pytest

from kotosub.bindings import diagnose_bindings, load_bindings
from kotosub.catalog import (
    VALID_PRESETS,
    check_config_quirks,
    filter_models,
    get_preset,
    load_catalog,
    render_init_binding_yaml,
    render_init_config_toml,
)
from kotosub.config import KotosubConfig, load_config
from kotosub.languages import TargetLang
from kotosub.models import ConfigError, OperatingMode, SeparatorMode


def test_catalog_loads_and_filters() -> None:
    catalog = load_catalog()
    assert len(catalog.models) >= 15
    assert set(catalog.presets.keys()) == set(VALID_PRESETS)

    llms = filter_models(stage="llm")
    assert all(m.stage == "llm" for m in llms)

    # Alias target filtering + VRAM ceiling (TranslateGemma excluded; Qwen3 covers zh-HK)
    hk_8gb = filter_models(stage="llm", target="hk", vram_gb=8.0)
    ids = {m.id for m in hk_8gb}
    assert "Qwen3-4B" in ids
    assert "Qwen3-8B" in ids
    assert "Huihui-Qwen3-8B-abliterated-v2" in ids
    assert not any("TranslateGemma" in m.id for m in catalog.models)

    # CPU-only filter (vram_gb=0)
    cpu_models = filter_models(vram_gb=0.0)
    assert all(m.cpu_friendly for m in cpu_models)
    assert any(m.id == "Qwen3-4B" for m in cpu_models)
    assert any(m.id == "HY-MT1.5-1.8B" for m in cpu_models)
    assert any(m.id == "faster-whisper-large-v3-turbo" for m in cpu_models)

    # ASMR domain filter includes Qwen3 & local non-refusing LLMs (Sakura/TranslateGemma excluded)
    asmr_llms = filter_models(stage="llm", domain="asmr")
    asmr_ids = {m.id for m in asmr_llms}
    assert "Qwen3-8B" in asmr_ids
    assert "Qwen3-14B" in asmr_ids
    assert "Huihui-Qwen3-8B-abliterated-v2" in asmr_ids
    assert "HY-MT1.5-7B" in asmr_ids
    assert not any("Sakura" in m.id for m in catalog.models)


def test_catalog_filter_validation_errors() -> None:
    with pytest.raises(ConfigError):
        filter_models(stage="invalid")
    with pytest.raises(ConfigError):
        filter_models(domain="podcast")
    with pytest.raises(ConfigError):
        filter_models(target="xx")
    with pytest.raises(ConfigError):
        filter_models(vram_gb=-1.0)
    with pytest.raises(ConfigError):
        get_preset("ultra-99gb")


def test_quirk_checks_translategemma_qwen3_gemma4_sakura_and_asmr() -> None:
    # 1. TranslateGemma is incompatible regardless of batch_size
    tg_bad = KotosubConfig.model_validate(
        {"llm": {"local": {"model": "TranslateGemma-12B", "batch_size": 10}}}
    )
    codes = [w.code for w in check_config_quirks(tg_bad)]
    assert "QUIRK_TRANSLATEGEMMA_INCOMPATIBLE" in codes

    # 2. Qwen3 without thinking disabled triggers quirk; with extra_body disabled is clean
    qwen_bad = KotosubConfig.model_validate(
        {"llm": {"local": {"model": "qwen3-14b-instruct", "batch_size": 25}}}
    )
    assert any(w.code == "QUIRK_QWEN3_THINKING_ENABLED" for w in check_config_quirks(qwen_bad))

    qwen_ok = KotosubConfig.model_validate(
        {
            "llm": {
                "local": {
                    "model": "qwen3-14b-instruct",
                    "batch_size": 25,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                }
            }
        }
    )
    assert check_config_quirks(qwen_ok) == ()

    # 2b. Gemma 4 without thinking disabled triggers quirk; with extra_body disabled is clean
    gemma_bad = KotosubConfig.model_validate(
        {"llm": {"local": {"model": "Gemma-4-26B-A4B", "batch_size": 30}}}
    )
    assert any(w.code == "QUIRK_GEMMA4_THINKING_ENABLED" for w in check_config_quirks(gemma_bad))

    gemma_ok = KotosubConfig.model_validate(
        {
            "llm": {
                "local": {
                    "model": "Gemma-4-26B-A4B",
                    "batch_size": 30,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                }
            }
        }
    )
    assert check_config_quirks(gemma_ok) == ()

    # 3. Sakura targeting English warns
    sakura_en = KotosubConfig.model_validate(
        {
            "defaults": {"target_lang": "en"},
            "llm": {"local": {"model": "Sakura-14B-Qwen2.5-v1.0", "batch_size": 20}},
        }
    )
    assert any(w.code == "QUIRK_SAKURA_TARGET_MISMATCH" for w in check_config_quirks(sakura_en))

    # 4. ASMR with active separator & frontier enabled warns
    asmr_risky = KotosubConfig.model_validate(
        {
            "defaults": {"mode": "asmr"},
            "ingest": {"separator": SeparatorMode.TWO_PASS.value},
            "llm": {
                "local": {"model": "HY-MT1.5-7B", "batch_size": 16},
                "frontier": {"enabled": True},
            },
        }
    )
    asmr_codes = {w.code for w in check_config_quirks(asmr_risky)}
    assert "QUIRK_ASMR_SEPARATOR_ACTIVE" in asmr_codes
    assert "QUIRK_ASMR_FRONTIER_ENABLED" in asmr_codes


@pytest.mark.parametrize("preset_name", VALID_PRESETS)
@pytest.mark.parametrize("mode", [OperatingMode.VIDEO, OperatingMode.ASMR])
def test_rendered_init_presets_validate_cleanly(
    tmp_path: Path, preset_name: str, mode: OperatingMode
) -> None:
    preset = get_preset(preset_name)
    toml_text = render_init_config_toml(
        preset=preset, mode=mode, target_lang=TargetLang.ZH_HANS
    )
    cfg_path = tmp_path / f"{preset_name}_{mode.value}.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")

    loaded = load_config(cfg_path, env={})
    assert loaded.defaults.mode == mode
    assert loaded.llm.local.model == preset.llm_model
    assert loaded.llm.local.batch_size == preset.llm_batch_size
    if mode == OperatingMode.ASMR:
        assert loaded.ingest.separator == SeparatorMode.NONE
    # All starter presets should pass quirk guardrails with zero warnings
    assert check_config_quirks(loaded) == ()


def test_rendered_init_binding_yaml_is_clean(tmp_path: Path) -> None:
    bpath = tmp_path / "binding.yaml"
    bpath.write_text(render_init_binding_yaml(), encoding="utf-8")
    merged = load_bindings([bpath])
    assert len(merged.entries) >= 3
    assert diagnose_bindings(merged, target=TargetLang.ZH_HANS) == ()
