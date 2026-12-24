"""Tests for smoke test report writers, Steps 1-2 runner, and CLI I/O & exit-code contracts."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import kotosub.cli as cli_mod
from kotosub.adapters.base import HealthCheckResult, LlmMessage, LlmResponse
from kotosub.cli import run_cli
from kotosub.config import KotosubConfig
from kotosub.languages import TargetLang
from kotosub.models import (
    CheckStatus,
    Cue,
    ExitCode,
    PreflightMode,
    SmokeTestCheck,
    SmokeTestReport,
    StemKind,
)
from kotosub.output.smoketest_report import (
    render_smoketest_json,
    render_smoketest_markdown,
    write_smoketest_reports,
)
from kotosub.smoketest import PipelineAdapters, run_smoketest


class _HealthySeparator:
    @property
    def name(self) -> str:
        return "2pass:mock"

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(ok=True, latency_ms=1, message="mock separator ok")

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
        del out_dir
        return {StemKind.MIX: audio_path}


class _HealthyAsr:
    @property
    def name(self) -> str:
        return "qwen3-asr-http"

    @property
    def model_name(self) -> str:
        return "Qwen3-ASR-1.7B"

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(ok=True, latency_ms=1, message="mock asr ok")

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "ja",
        word_timestamps: bool = True,
        vad_threshold: float | None = None,
    ) -> tuple[Cue, ...]:
        del audio_path, language, word_timestamps, vad_threshold
        return ()


class _HealthyLlm:
    @property
    def name(self) -> str:
        return "mock-llm"

    @property
    def model_name(self) -> str:
        return "HY-MT1.5-7B"

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(ok=True, latency_ms=1, message="mock llm ok")

    def complete(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float | None = None,
        json_mode: bool = True,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        del messages, temperature, json_mode, extra_body
        payload = {
            "translations": [
                {"id": 1, "text": "今天坐出租车去车站吧。"},
                {"id": 2, "text": "非常感谢。"},
            ]
        }
        return LlmResponse(
            content=json.dumps(payload, ensure_ascii=False),
            model=self.model_name,
            latency_ms=2,
        )


def _healthy_adapters() -> PipelineAdapters:
    def _runner(
        args: Sequence[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del capture_output, text, check, timeout
        return subprocess.CompletedProcess(
            args=list(args),
            returncode=0,
            stdout="ffmpeg version 7.0-mock\n",
            stderr="",
        )

    return PipelineAdapters(
        runner=_runner,
        which_fn=lambda b: f"/usr/bin/{b}",
        separator=_HealthySeparator(),
        asr_engine=_HealthyAsr(),
        local_llm=_HealthyLlm(),
    )


def test_smoketest_report_json_and_markdown_sync(tmp_path: Path) -> None:
    report = SmokeTestReport(
        mode=PreflightMode.FAST,
        passed=False,
        status=CheckStatus.FAIL,
        target_lang=TargetLang.ZH_HANS,
        config_digest="a" * 64,
        total_latency_ms=42,
        checks=(
            SmokeTestCheck(
                id="env_and_paths",
                step=1,
                name="Env & Paths",
                status=CheckStatus.PASS,
                latency_ms=10,
                message="OK",
            ),
            SmokeTestCheck(
                id="bindings",
                step=2,
                name="Bindings",
                status=CheckStatus.FAIL,
                latency_ms=32,
                message="Schema error in ep04.yaml",
                error_code="ERR_BINDING_SCHEMA",
                raw_snippet="Extra inputs are not permitted [type=extra_forbidden]",
                suggested_fix="Remove unknown field and run `kotosub check-bindings`.",
            ),
        ),
    )

    json_text = render_smoketest_json(report)
    assert SmokeTestReport.model_validate_json(json_text) == report

    md_text = render_smoketest_markdown(report)
    assert "# kotosub Smoke Test Report" in md_text
    assert "`FAIL`" in md_text
    assert "`ERR_BINDING_SCHEMA`" in md_text
    assert "Extra inputs are not permitted" in md_text
    assert "Remove unknown field" in md_text

    json_path, md_path = write_smoketest_reports(report, tmp_path, stem="ep04")
    assert json_path == tmp_path / "ep04.smoketest.report.json"
    assert md_path == tmp_path / "ep04.smoketest.report.md"
    assert SmokeTestReport.model_validate_json(json_path.read_text(encoding="utf-8")) == report
    assert "ep04.yaml" in md_path.read_text(encoding="utf-8")


def test_smoketest_steps_1_and_2_pass_warn_and_fail(tmp_path: Path) -> None:
    clean_cfg = KotosubConfig.model_validate(
        {
            "defaults": {"cache_dir": str(tmp_path / ".cache")},
            "llm": {"local": {"model": "HY-MT1.5-7B", "batch_size": 16}},
        }
    )
    clean_binding = tmp_path / "clean.yaml"
    clean_binding.write_text(
        """
version: 1
entries:
  - canonical: "星野光"
    zh-Hans: "星野光"
""",
        encoding="utf-8",
    )

    outcome = run_smoketest(
        clean_cfg,
        binding_paths=[clean_binding],
        out_dir=tmp_path / "reports",
        mode=PreflightMode.FAST,
        adapters=_healthy_adapters(),
    )
    assert outcome.report.passed is True
    assert outcome.report.status == CheckStatus.PASS
    assert outcome.report.checks[0].status == CheckStatus.PASS
    assert outcome.report.checks[1].status == CheckStatus.PASS
    assert outcome.json_report_path is not None
    assert outcome.markdown_report_path is not None
    assert Path(outcome.json_report_path).is_file()
    assert Path(outcome.markdown_report_path).is_file()

    # Step 1 warning (TranslateGemma incompatible) + fail_on_warn=True -> FAIL
    warn_cfg = KotosubConfig.model_validate(
        {
            "defaults": {"cache_dir": str(tmp_path / ".cache")},
            "preflight": {"fail_on_warn": True},
            "llm": {"local": {"model": "TranslateGemma-12B", "batch_size": 20}},
        }
    )
    warn_outcome = run_smoketest(
        warn_cfg,
        out_dir=tmp_path / "reports_warn",
        adapters=_healthy_adapters(),
    )
    assert warn_outcome.report.checks[0].status == CheckStatus.WARN
    assert warn_outcome.report.checks[0].error_code == "QUIRK_TRANSLATEGEMMA_INCOMPATIBLE"
    assert warn_outcome.report.passed is False
    assert warn_outcome.report.status == CheckStatus.FAIL

    # Step 2 invalid binding schema -> FAIL
    broken_binding = tmp_path / "broken.yaml"
    broken_binding.write_text("version: 99\n", encoding="utf-8")
    fail_outcome = run_smoketest(
        clean_cfg,
        binding_paths=[broken_binding],
        out_dir=tmp_path / "reports_fail",
        adapters=_healthy_adapters(),
    )
    assert fail_outcome.report.checks[1].status == CheckStatus.FAIL
    assert fail_outcome.report.checks[1].error_code == "ERR_BINDING_SCHEMA"
    assert fail_outcome.report.passed is False


def test_cli_init_doctor_check_bindings_and_strict_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli_mod, "_build_cli_adapters", _healthy_adapters)
    # 1. init writes kotosub.toml & binding.yaml, stdout MUST be empty
    code = run_cli(
        [
            "init",
            "--mode",
            "asmr",
            "--preset",
            "quality-16gb",
            "-t",
            "cn",
            "-o",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert captured.out == ""
    assert "Created" in captured.err
    assert (tmp_path / "kotosub.toml").is_file()
    assert (tmp_path / "binding.yaml").is_file()

    # 2. init without --force refuses overwrite with exit 10
    code_dup = run_cli(["init", "-o", str(tmp_path)])
    captured = capsys.readouterr()
    assert code_dup == int(ExitCode.CONFIG_ERROR)
    assert captured.out == ""
    assert "Refusing to overwrite" in captured.err

    # 3. doctor validates generated config on stderr with empty stdout
    code_doc = run_cli(["doctor", "-c", str(tmp_path / "kotosub.toml")])
    captured = capsys.readouterr()
    assert code_doc == int(ExitCode.OK)
    assert captured.out == ""
    assert "Catalog guardrails: 0 warnings." in captured.err

    # 4. check-bindings validates generated binding on stderr with empty stdout
    code_cb = run_cli(
        ["check-bindings", "-b", str(tmp_path / "binding.yaml"), "-t", "zh-Hans"]
    )
    captured = capsys.readouterr()
    assert code_cb == int(ExitCode.OK)
    assert captured.out == ""
    assert "Diagnostics: 0 warnings." in captured.err


def test_cli_models_table_stderr_vs_json_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Table mode: human output on stderr, stdout strictly empty
    code_table = run_cli(["models", "--stage", "llm", "--domain", "asmr"])
    captured = capsys.readouterr()
    assert code_table == int(ExitCode.OK)
    assert captured.out == ""
    assert "Qwen3-8B" in captured.err

    # JSON mode: valid JSON array on stdout, stderr empty
    code_json = run_cli(["models", "--stage", "llm", "--target", "hk", "--json"])
    captured = capsys.readouterr()
    assert code_json == int(ExitCode.OK)
    assert captured.err == ""
    parsed = json.loads(captured.out)
    assert isinstance(parsed, list)
    assert any(item["id"] == "Qwen3-8B" for item in parsed)
    assert any(item["id"] == "Gemma-4-26B-A4B" for item in parsed)


def test_cli_doctor_warns_when_model_not_listed_in_v1_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "kotosub.toml"
    cfg_path.write_text(
        """
[llm.local]
model = "missing-alias"
batch_size = 16
""",
        encoding="utf-8",
    )

    class _UnlistedModelLlm:
        @property
        def name(self) -> str:
            return "mock-local"

        @property
        def model_name(self) -> str:
            return "missing-alias"

        def complete(self, *_args: object, **_kwargs: object) -> object:
            raise AssertionError("doctor must not call complete")

        def health_check(self) -> HealthCheckResult:
            return HealthCheckResult(
                ok=True,
                latency_ms=1,
                message="LLM endpoint reachable (1 model(s) listed).",
                details={"models_count": 1, "model_listed": False},
            )

    base = _healthy_adapters()
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=base.runner,
            which_fn=base.which_fn,
            separator=base.separator,
            asr_engine=base.asr_engine,
            local_llm=_UnlistedModelLlm(),  # type: ignore[arg-type]
        ),
    )

    code = run_cli(["doctor", "-c", str(cfg_path)])
    captured = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert captured.out == ""
    assert "WARN: model 'missing-alias' not listed in /v1/models" in captured.err


def test_cli_smoketest_ndjson_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli_mod, "_build_cli_adapters", _healthy_adapters)
    cfg_path = tmp_path / "kotosub.toml"
    cfg_path.write_text(
        f"""
[defaults]
cache_dir = "{(tmp_path / '.cache').as_posix()}"

[llm.local]
model = "HY-MT1.5-7B"
batch_size = 16
""",
        encoding="utf-8",
    )

    # Pass with --json-events -> NDJSON exclusively on stdout, summary on stderr
    out_ok = tmp_path / "ok_out"
    code_ok = run_cli(
        [
            "smoketest",
            "--mode",
            "fast",
            "-c",
            str(cfg_path),
            "-o",
            str(out_ok),
            "--json-events",
        ]
    )
    captured = capsys.readouterr()
    assert code_ok == int(ExitCode.OK)
    events = [json.loads(line) for line in captured.out.splitlines() if line]
    assert events[0]["event"] == "preflight_start"
    assert events[-1]["event"] == "preflight_complete"
    assert events[-1]["passed"] is True
    assert "Smoketest PASSED" in captured.err
    assert (out_ok / "kotosub.smoketest.report.json").is_file()
    assert (out_ok / "kotosub.smoketest.report.md").is_file()

    # Failing binding -> exit code 15 (PREFLIGHT_FAILED) and reports written
    bad_b = tmp_path / "bad_binding.yaml"
    bad_b.write_text(
        "version: 1\nentries:\n  - canonical: '['\n    match_mode: regex\n",
        encoding="utf-8",
    )
    out_fail = tmp_path / "fail_out"
    code_fail = run_cli(
        [
            "smoketest",
            "--mode",
            "fast",
            "-c",
            str(cfg_path),
            "-b",
            str(bad_b),
            "-o",
            str(out_fail),
        ]
    )
    captured = capsys.readouterr()
    assert code_fail == int(ExitCode.PREFLIGHT_FAILED)
    assert captured.out == ""
    assert "Smoketest FAILED" in captured.err
    assert (out_fail / "kotosub.smoketest.report.json").is_file()
    assert (out_fail / "kotosub.smoketest.report.md").is_file()


def test_cli_usage_error_maps_to_exit_code_10_not_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(["models", "--nonexistent-flag"])
    captured = capsys.readouterr()
    assert code == int(ExitCode.CONFIG_ERROR)
    assert code != int(ExitCode.FLAGGED)
    assert captured.out == ""
    assert captured.err != ""


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_cli_version_flag(
    flag: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from kotosub import __version__

    code = run_cli([flag])
    captured = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert captured.out == ""
    assert f"kotosub {__version__}" in captured.err
