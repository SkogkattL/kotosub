"""Tests for config loading, strict schemas, precedence, and video/ASMR mode resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from kotosub.config import CliOverrides, load_config, parse_formats_spec
from kotosub.languages import TargetLang
from kotosub.models import (
    BinauralMode,
    ConfigError,
    ExitCode,
    OperatingMode,
    PreflightMode,
    SeparatorMode,
    SubtitleFormat,
)


def test_default_video_config_and_normalized_frontier_threshold() -> None:
    cfg = load_config(discover=False, env={})
    assert cfg.defaults.mode == OperatingMode.VIDEO
    assert cfg.defaults.target_lang == TargetLang.ZH_HANS
    assert cfg.defaults.formats == (SubtitleFormat.ASS, SubtitleFormat.SRT)
    assert cfg.ingest.separator == SeparatorMode.TWO_PASS
    assert cfg.asr.vad_threshold == 0.5
    assert cfg.llm.frontier.batch_escalate_threshold == 0.75
    assert cfg.llm.frontier.escalate_low_asr_confidence is True
    assert len(cfg.config_digest()) == 64


def test_extra_forbid_rejects_legacy_threshold_and_unknown_keys(tmp_path: Path) -> None:
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        """
[llm.frontier]
batch_step_escalate_threshold = 0.75
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_config(bad_toml, env={})
    assert exc_info.value.exit_code == ExitCode.CONFIG_ERROR

    unknown_toml = tmp_path / "unknown.toml"
    unknown_toml.write_text("[defaults]\nunknown_option = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(unknown_toml, env={})


def test_precedence_defaults_lt_toml_lt_env_lt_cli(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kotosub.toml"
    cfg_file.write_text(
        """
[defaults]
target_lang = "tw"
cache_dir = ".toml_cache"

[llm.local]
batch_size = 18

[llm.frontier]
batch_escalate_threshold = 0.80
""",
        encoding="utf-8",
    )

    # 1. TOML overrides defaults
    cfg_toml = load_config(cfg_file, env={})
    assert cfg_toml.defaults.target_lang == TargetLang.ZH_HANT
    assert cfg_toml.defaults.cache_dir == ".toml_cache"
    assert cfg_toml.llm.local.batch_size == 18
    assert cfg_toml.llm.frontier.batch_escalate_threshold == 0.80

    # 2. Env overrides TOML (both explicit KOTOSUB_* and structured KOTOSUB__*)
    env = {
        "KOTOSUB_TARGET_LANG": "hk",
        "KOTOSUB_CACHE_DIR": ".env_cache",
        "KOTOSUB_LLM_LOCAL_BATCH_SIZE": "10",
        "KOTOSUB_LLM_FRONTIER_BATCH_ESCALATE_THRESHOLD": "0.65",
        "KOTOSUB__VERIFY__MAX_CPS_ZH": "14.5",
        # Secret env var referenced by api_key_env must be ignored by config loader
        "KOTOSUB_FRONTIER_API_KEY": "sk-test-secret",
    }
    cfg_env = load_config(cfg_file, env=env)
    assert cfg_env.defaults.target_lang == TargetLang.ZH_HK
    assert cfg_env.defaults.cache_dir == ".env_cache"
    assert cfg_env.llm.local.batch_size == 10
    assert cfg_env.llm.frontier.batch_escalate_threshold == 0.65
    assert cfg_env.verify.max_cps_zh == 14.5

    # 3. CLI overrides Env and TOML
    cli = CliOverrides(
        target_lang="jp",
        cache_dir=".cli_cache",
        skip_preflight=True,
        no_escalate=True,
        no_resume=True,
    )
    cfg_cli = load_config(cfg_file, env=env, cli_overrides=cli)
    assert cfg_cli.defaults.target_lang == TargetLang.JA
    assert cfg_cli.defaults.cache_dir == ".cli_cache"
    assert cfg_cli.preflight.enabled is False
    assert cfg_cli.preflight.mode == PreflightMode.OFF
    assert cfg_cli.llm.frontier.enabled is False
    assert cfg_cli.llm.local.resume_checkpoints is False


def test_asmr_mode_profile_resolution_and_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "kotosub.toml"
    cfg_file.write_text(
        """
[defaults]
mode = "video"
formats = ["ass", "srt"]

[ingest]
separator = "2pass"

[asmr]
separator = "none"
binaural_mode = "dual_merge"
vad_threshold = 0.22
escalate_low_asr_confidence = false
default_formats = ["lrc", "vtt"]
""",
        encoding="utf-8",
    )

    # Video mode keeps [ingest] / [defaults] / [asr] / [llm.frontier]
    video_cfg = load_config(cfg_file, env={})
    assert video_cfg.defaults.mode == OperatingMode.VIDEO
    assert video_cfg.ingest.separator == SeparatorMode.TWO_PASS
    assert video_cfg.defaults.formats == (SubtitleFormat.ASS, SubtitleFormat.SRT)
    assert video_cfg.asr.vad_threshold == 0.5
    assert video_cfg.llm.frontier.escalate_low_asr_confidence is True

    # Switching to --mode asmr applies [asmr] defaults cleanly
    asmr_cfg = load_config(cfg_file, env={}, cli_overrides=CliOverrides(mode=OperatingMode.ASMR))
    assert asmr_cfg.defaults.mode == OperatingMode.ASMR
    assert asmr_cfg.ingest.separator == SeparatorMode.NONE
    assert asmr_cfg.defaults.formats == (SubtitleFormat.LRC, SubtitleFormat.VTT)
    assert asmr_cfg.asr.vad_threshold == 0.22
    assert asmr_cfg.asmr.binaural_mode == BinauralMode.DUAL_MERGE
    assert asmr_cfg.llm.frontier.escalate_low_asr_confidence is False

    # Explicit CLI overrides win over [asmr] profile defaults
    asmr_cli_override = load_config(
        cfg_file,
        env={},
        cli_overrides=CliOverrides(
            mode=OperatingMode.ASMR,
            separator=SeparatorMode.TWO_PASS,
            formats="srt",
            binaural_mode=BinauralMode.LEFT,
            vad_threshold=0.35,
            escalate_low_asr_confidence=True,
        ),
    )
    assert asmr_cli_override.ingest.separator == SeparatorMode.TWO_PASS
    assert asmr_cli_override.defaults.formats == (SubtitleFormat.SRT,)
    assert asmr_cli_override.asmr.binaural_mode == BinauralMode.LEFT
    assert asmr_cli_override.asr.vad_threshold == 0.35
    assert asmr_cli_override.llm.frontier.escalate_low_asr_confidence is True

    # Explicit env overrides also win over [asmr] profile defaults
    asmr_env_override = load_config(
        cfg_file,
        env={"KOTOSUB_MODE": "asmr", "KOTOSUB_SEPARATOR": "custom", "KOTOSUB_FORMATS": "lrc"},
    )
    assert asmr_env_override.defaults.mode == OperatingMode.ASMR
    assert asmr_env_override.ingest.separator == SeparatorMode.CUSTOM
    assert asmr_env_override.defaults.formats == (SubtitleFormat.LRC,)
    assert asmr_env_override.asr.vad_threshold == 0.22


def test_toml_asmr_overridden_to_video_by_cli(tmp_path: Path) -> None:
    cfg_file = tmp_path / "asmr.toml"
    cfg_file.write_text('[defaults]\nmode = "asmr"\n', encoding="utf-8")

    asmr_default = load_config(cfg_file, env={})
    assert asmr_default.ingest.separator == SeparatorMode.NONE
    assert asmr_default.defaults.formats == (SubtitleFormat.LRC, SubtitleFormat.VTT)

    forced_video = load_config(
        cfg_file, env={}, cli_overrides=CliOverrides(mode=OperatingMode.VIDEO)
    )
    assert forced_video.defaults.mode == OperatingMode.VIDEO
    assert forced_video.ingest.separator == SeparatorMode.TWO_PASS
    assert forced_video.defaults.formats == (SubtitleFormat.ASS, SubtitleFormat.SRT)


def test_parse_formats_spec_and_errors(tmp_path: Path) -> None:
    assert parse_formats_spec("both") == (SubtitleFormat.ASS, SubtitleFormat.SRT)
    assert parse_formats_spec("all") == (
        SubtitleFormat.SRT,
        SubtitleFormat.ASS,
        SubtitleFormat.LRC,
        SubtitleFormat.VTT,
    )
    assert parse_formats_spec("lrc, vtt, lrc") == (SubtitleFormat.LRC, SubtitleFormat.VTT)

    with pytest.raises(ConfigError):
        parse_formats_spec("docx")

    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.toml", env={})
