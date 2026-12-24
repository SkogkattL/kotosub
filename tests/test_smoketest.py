"""Comprehensive tests for all 6 smoke test steps (`fast` & `full`) and report output."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kotosub.adapters.base import HealthCheckResult, LlmMessage, LlmResponse
from kotosub.config import KotosubConfig
from kotosub.languages import TargetLang
from kotosub.models import (
    AsrError,
    CheckStatus,
    Cue,
    IngestError,
    LlmError,
    PreflightMode,
    SmokeTestReport,
    StemKind,
    WordTimestamp,
)
from kotosub.smoketest import PipelineAdapters, run_smoketest, stage_bundled_probe_wav

# ---------------------------------------------------------------------------
# Offline deterministic stubs for all 6 smoketest steps
# ---------------------------------------------------------------------------


def _make_fake_runner(
    *,
    has_audio: bool = True,
    width: int | None = 1920,
    height: int | None = 1080,
    decode_fail: bool = False,
    probe_wav_bytes: bytes | None = None,
) -> tuple[Any, list[list[str]]]:
    calls: list[list[str]] = []
    cached_wav = probe_wav_bytes

    def runner(
        args: Sequence[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del capture_output, text, check, timeout
        argv = list(args)
        calls.append(argv)
        exe = Path(argv[0]).name.lower()

        if "-version" in argv:
            return subprocess.CompletedProcess(
                args=argv,
                returncode=0,
                stdout="ffmpeg version 7.0-mock\n",
                stderr="",
            )

        if "ffprobe" in exe:
            streams: list[dict[str, Any]] = []
            if width is not None and height is not None:
                streams.append(
                    {
                        "index": 0,
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": width,
                        "height": height,
                    }
                )
            if has_audio:
                streams.append(
                    {
                        "index": 1,
                        "codec_type": "audio",
                        "codec_name": "aac",
                        "channels": 2,
                        "sample_rate": "48000",
                    }
                )
            payload = {"format": {"duration": "12.5"}, "streams": streams}
            return subprocess.CompletedProcess(
                args=argv,
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
            )

        # ffmpeg WAV decode
        if decode_fail:
            return subprocess.CompletedProcess(
                args=argv,
                returncode=1,
                stdout="",
                stderr="Invalid data found when processing input",
            )
        out_path = Path(argv[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(cached_wav if cached_wav is not None else b"RIFF0000WAVEfmt ")
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    return runner, calls


class FakeSeparator:
    def __init__(
        self,
        *,
        name: str = "2pass:mock",
        health: HealthCheckResult | None = None,
        fail_separate: bool = False,
    ) -> None:
        self._name = name
        self._health = health or HealthCheckResult(ok=True, latency_ms=2, message="sep ok")
        self._fail_separate = fail_separate
        self.health_calls = 0
        self.separate_calls: list[Path] = []

    @property
    def name(self) -> str:
        return self._name

    def health_check(self) -> HealthCheckResult:
        self.health_calls += 1
        return self._health

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
        self.separate_calls.append(audio_path)
        if self._fail_separate:
            raise IngestError("Simulated separator crash.")
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals = out_dir / f"{audio_path.stem}_vocals.wav"
        vocals.write_bytes(audio_path.read_bytes())
        return {StemKind.VOCALS: vocals}


class FakeAsrEngine:
    def __init__(
        self,
        *,
        health: HealthCheckResult | None = None,
        cues: Sequence[Cue] | None = None,
        fail_transcribe: bool = False,
    ) -> None:
        self._health = health or HealthCheckResult(
            ok=True, latency_ms=3, message="asr endpoint ok"
        )
        self._cues = (
            tuple(cues)
            if cues is not None
            else (
                Cue(
                    cue_id=1,
                    start_ms=0,
                    end_ms=1800,
                    raw_text="こんにちは。",
                    words=(WordTimestamp(word="こんにちは。", start_ms=0, end_ms=1800),),
                    confidence=0.95,
                ),
            )
        )
        self._fail_transcribe = fail_transcribe
        self.health_calls = 0
        self.transcribe_calls: list[Path] = []

    @property
    def name(self) -> str:
        return "qwen3-asr-http"

    @property
    def model_name(self) -> str:
        return "Qwen3-ASR-1.7B"

    def health_check(self) -> HealthCheckResult:
        self.health_calls += 1
        return self._health

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "ja",
        word_timestamps: bool = True,
        vad_threshold: float | None = None,
    ) -> tuple[Cue, ...]:
        del language, word_timestamps, vad_threshold
        self.transcribe_calls.append(audio_path)
        if self._fail_transcribe:
            raise AsrError("ASR server returned HTTP 500.")
        return self._cues


class FakeLlmClient:
    def __init__(
        self,
        *,
        response_content: str | None = None,
        health: HealthCheckResult | None = None,
        complete_error: Exception | None = None,
        model: str = "HY-MT1.5-7B",
    ) -> None:
        self._response_content = (
            response_content
            if response_content is not None
            else json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "今天坐出租车去车站吧。"},
                        {"id": 2, "text": "非常感谢。"},
                    ]
                },
                ensure_ascii=False,
            )
        )
        self._health = health or HealthCheckResult(ok=True, latency_ms=4, message="llm ok")
        self._complete_error = complete_error
        self._model = model
        self.health_calls = 0
        self.complete_calls: list[tuple[LlmMessage, ...]] = []

    @property
    def name(self) -> str:
        return "mock-llm"

    @property
    def model_name(self) -> str:
        return self._model

    def health_check(self) -> HealthCheckResult:
        self.health_calls += 1
        return self._health

    def complete(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float | None = None,
        json_mode: bool = True,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        del temperature, json_mode, extra_body
        self.complete_calls.append(tuple(messages))
        if self._complete_error is not None:
            raise self._complete_error
        return LlmResponse(content=self._response_content, model=self._model, latency_ms=12)


def _clean_config(
    tmp_path: Path,
    *,
    target: str = "zh-Hans",
    frontier_enabled: bool = False,
) -> KotosubConfig:
    return KotosubConfig.model_validate(
        {
            "defaults": {
                "target_lang": target,
                "cache_dir": str(tmp_path / ".kotosub_cache"),
            },
            "llm": {
                "local": {"model": "HY-MT1.5-7B", "batch_size": 16},
                "frontier": {"enabled": frontier_enabled, "model": "gpt-5-mini"},
            },
        }
    )


# ---------------------------------------------------------------------------
# Fast & Full Mode End-to-End 6-Step Tests
# ---------------------------------------------------------------------------


def test_smoketest_fast_mode_all_6_steps_pass_with_media(tmp_path: Path) -> None:
    media = tmp_path / "ep04.mp4"
    media.write_bytes(b"fake-video-bytes")
    binding = tmp_path / "series.yaml"
    binding.write_text(
        'version: 1\nentries:\n  - canonical: "星野光"\n    zh-Hans: "星野光"\n',
        encoding="utf-8",
    )

    runner, calls = _make_fake_runner(width=1080, height=1920)
    sep = FakeSeparator()
    asr = FakeAsrEngine()
    llm = FakeLlmClient()

    outcome = run_smoketest(
        _clean_config(tmp_path),
        binding_paths=[binding],
        media_path=media,
        out_dir=tmp_path / "out",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    assert outcome.report.passed is True
    assert outcome.report.status == CheckStatus.PASS
    assert [c.step for c in outcome.report.checks] == [1, 2, 3, 4, 5, 6]
    assert all(c.status == CheckStatus.PASS for c in outcome.report.checks)
    assert outcome.report.checks[2].details["width"] == 1080
    assert outcome.report.checks[2].details["height"] == 1920

    # Fast mode: separator & ASR only call health_check(), NOT separate()/transcribe()
    assert sep.health_calls == 1
    assert sep.separate_calls == []
    assert asr.health_calls == 1
    assert asr.transcribe_calls == []
    # Step 6 runs synthetic 2-cue + 1-binding round-trip
    assert llm.health_calls == 1
    assert len(llm.complete_calls) == 1
    assert "タクシー" in llm.complete_calls[0][1].content
    assert any("ffprobe" in Path(c[0]).name for c in calls)

    # Synchronized JSON + MD reports written
    assert outcome.json_report_path is not None
    assert outcome.markdown_report_path is not None
    json_path = Path(outcome.json_report_path)
    md_path = Path(outcome.markdown_report_path)
    assert json_path.name == "ep04.smoketest.report.json"
    assert md_path.name == "ep04.smoketest.report.md"
    assert SmokeTestReport.model_validate_json(json_path.read_text("utf-8")) == outcome.report
    assert "`PASS`" in md_path.read_text("utf-8")


def test_smoketest_full_mode_uses_bundled_probe_ja_2s_wav_when_no_media(tmp_path: Path) -> None:
    runner, _ = _make_fake_runner()
    sep = FakeSeparator()
    asr = FakeAsrEngine()
    llm = FakeLlmClient()

    outcome = run_smoketest(
        _clean_config(tmp_path),
        media_path=None,
        out_dir=tmp_path / "out",
        mode=PreflightMode.FULL,
        adapters=PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    assert outcome.report.passed is True
    assert outcome.report.status == CheckStatus.PASS
    assert outcome.report.checks[2].details["probe_source"] == "probe_ja_2s.wav"
    assert len(sep.separate_calls) == 1
    assert sep.separate_calls[0].name == "probe_ja_2s.wav"
    assert len(asr.transcribe_calls) == 1
    assert outcome.report.checks[4].details["probe_source"] == "probe_ja_2s.wav"
    assert outcome.report.checks[4].details["has_word_timestamps"] is True

    # Confirm bundled probe WAV itself is readable & non-empty
    staged = stage_bundled_probe_wav(tmp_path / "probe_copy")
    assert staged.stat().st_size > 1000


def test_smoketest_subtitle_input_bypasses_ffmpeg_separator_and_asr(tmp_path: Path) -> None:
    srt_file = tmp_path / "ep04.srt"
    srt_file.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n今日は駅までタクシーで行きましょう。\n",
        encoding="utf-8",
    )

    # Deliberately supply broken ffmpeg/separator/ASR — none should be invoked!
    sep = FakeSeparator(health=HealthCheckResult(ok=False, error_code="ERR_SEP", message="nope"))
    asr = FakeAsrEngine(health=HealthCheckResult(ok=False, error_code="ERR_ASR", message="nope"))
    llm = FakeLlmClient()

    outcome = run_smoketest(
        _clean_config(tmp_path),
        media_path=srt_file,
        out_dir=tmp_path / "out",
        mode=PreflightMode.FULL,
        adapters=PipelineAdapters(
            which_fn=lambda _: None,
            separator=sep,
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    assert outcome.report.passed is True
    assert outcome.report.checks[2].status == CheckStatus.PASS
    assert outcome.report.checks[2].details["bypass_asr"] is True
    assert outcome.report.checks[3].status == CheckStatus.SKIP
    assert outcome.report.checks[4].status == CheckStatus.SKIP
    assert outcome.report.checks[5].status == CheckStatus.PASS
    assert sep.health_calls == 0
    assert asr.health_calls == 0

    # Malformed SRT fails Step 3 cleanly
    bad_srt = tmp_path / "bad.srt"
    bad_srt.write_text("NOT A VALID SRT BLOCK\n", encoding="utf-8")
    bad_outcome = run_smoketest(
        _clean_config(tmp_path),
        media_path=bad_srt,
        out_dir=tmp_path / "out_bad",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(local_llm=llm),
    )
    assert bad_outcome.report.passed is False
    assert bad_outcome.report.checks[2].status == CheckStatus.FAIL
    assert bad_outcome.report.checks[2].error_code == "ERR_SUBTITLE_INVALID"


def test_smoketest_step3_4_5_failure_diagnostics(tmp_path: Path) -> None:
    media = tmp_path / "no_audio.mp4"
    media.write_bytes(b"fake-video")

    # 1. Media with no audio stream -> Step 3 FAIL (ERR_NO_AUDIO_STREAM)
    runner_no_audio, _ = _make_fake_runner(has_audio=False)
    out1 = run_smoketest(
        _clean_config(tmp_path),
        media_path=media,
        out_dir=tmp_path / "out1",
        mode=PreflightMode.FULL,
        adapters=PipelineAdapters(
            runner=runner_no_audio,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=FakeSeparator(),
            asr_engine=FakeAsrEngine(),
            local_llm=FakeLlmClient(),
        ),
    )
    assert out1.report.passed is False
    assert out1.report.checks[2].error_code == "ERR_NO_AUDIO_STREAM"
    # Steps 4 & 5 skip full pass cleanly rather than cascading crash
    assert out1.report.checks[3].status == CheckStatus.SKIP
    assert out1.report.checks[4].status == CheckStatus.SKIP

    # 2. Separator unavailable + ASR transcribe failure in full mode
    runner_ok, _ = _make_fake_runner(has_audio=True)
    out2 = run_smoketest(
        _clean_config(tmp_path),
        media_path=media,
        out_dir=tmp_path / "out2",
        mode=PreflightMode.FULL,
        adapters=PipelineAdapters(
            runner=runner_ok,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=FakeSeparator(fail_separate=True),
            asr_engine=FakeAsrEngine(fail_transcribe=True),
            local_llm=FakeLlmClient(),
        ),
    )
    assert out2.report.passed is False
    assert out2.report.checks[3].status == CheckStatus.FAIL
    assert out2.report.checks[3].error_code == "ERR_SEPARATOR_FAILED"
    assert out2.report.checks[4].status == CheckStatus.FAIL
    assert out2.report.checks[4].error_code == "ERR_ASR_TRANSCRIBE"

    # 3. Missing word timestamps in full mode emits WARN_ASR_NO_WORD_TIMESTAMPS
    no_words_cue = Cue(cue_id=1, start_ms=0, end_ms=1000, raw_text="テスト", words=())
    out3 = run_smoketest(
        _clean_config(tmp_path),
        media_path=None,
        out_dir=tmp_path / "out3",
        mode=PreflightMode.FULL,
        adapters=PipelineAdapters(
            runner=runner_ok,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=FakeSeparator(),
            asr_engine=FakeAsrEngine(cues=[no_words_cue]),
            local_llm=FakeLlmClient(),
        ),
    )
    assert out3.report.checks[4].status == CheckStatus.WARN
    assert out3.report.checks[4].error_code == "WARN_ASR_NO_WORD_TIMESTAMPS"
    assert out3.report.passed is True  # fail_on_warn=False by default


# ---------------------------------------------------------------------------
# Step 6: Synthetic 2-cue + 1-binding LLM Round-Trip Diagnostics
# ---------------------------------------------------------------------------


def test_smoketest_step6_skips_for_target_ja(tmp_path: Path) -> None:
    runner, _ = _make_fake_runner()
    llm = FakeLlmClient(
        health=HealthCheckResult(ok=False, error_code="ERR_LLM_UNREACHABLE", message="offline")
    )

    outcome = run_smoketest(
        _clean_config(tmp_path, target="ja"),
        out_dir=tmp_path / "out_ja",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=FakeSeparator(),
            asr_engine=FakeAsrEngine(),
            local_llm=llm,
        ),
    )

    assert outcome.report.passed is True
    assert outcome.report.checks[5].status == CheckStatus.SKIP
    assert llm.health_calls == 0
    assert llm.complete_calls == []


def test_smoketest_step6_detects_offline_think_leak_invalid_json_and_wrong_zh_script(
    tmp_path: Path,
) -> None:
    runner, _ = _make_fake_runner()
    base_kwargs = {
        "runner": runner,
        "which_fn": lambda b: f"/usr/bin/{b}",
        "separator": FakeSeparator(),
        "asr_engine": FakeAsrEngine(),
    }

    # 1. Offline local LLM server
    offline_llm = FakeLlmClient(
        health=HealthCheckResult(
            ok=False,
            error_code="ERR_LLM_UNREACHABLE",
            message="Connection refused at http://127.0.0.1:8080/v1/models",
        )
    )
    out_offline = run_smoketest(
        _clean_config(tmp_path),
        out_dir=tmp_path / "offline",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(**base_kwargs, local_llm=offline_llm),
    )
    assert out_offline.report.passed is False
    assert out_offline.report.checks[5].error_code == "ERR_LLM_UNREACHABLE"
    assert out_offline.markdown_report_path is not None
    assert "ERR_LLM_UNREACHABLE" in Path(out_offline.markdown_report_path).read_text("utf-8")

    # 2. Qwen3 <think> tag leakage (even when followed by otherwise valid JSON!)
    think_llm = FakeLlmClient(
        response_content=(
            "<think>Let me translate carefully...</think>\n"
            '{"translations": [{"id": 1, "text": "今天坐出租车去车站吧。"}, '
            '{"id": 2, "text": "非常感谢。"}]}'
        )
    )
    out_think = run_smoketest(
        _clean_config(tmp_path),
        out_dir=tmp_path / "think",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(**base_kwargs, local_llm=think_llm),
    )
    assert out_think.report.passed is False
    assert out_think.report.checks[5].error_code == "ERR_LLM_THINK_LEAK"
    assert "<think>" in (out_think.report.checks[5].raw_snippet or "")
    assert "enable_thinking = false" in (out_think.report.checks[5].suggested_fix or "")

    # 3. Invalid {id, text} JSON (hallucinated start_ms extra key)
    extra_key_llm = FakeLlmClient(
        response_content=json.dumps(
            {
                "translations": [
                    {"id": 1, "start_ms": 0, "text": "今天坐出租车去车站吧。"},
                    {"id": 2, "text": "非常感谢。"},
                ]
            },
            ensure_ascii=False,
        )
    )
    out_json = run_smoketest(
        _clean_config(tmp_path),
        out_dir=tmp_path / "bad_json",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(**base_kwargs, local_llm=extra_key_llm),
    )
    assert out_json.report.passed is False
    assert out_json.report.checks[5].error_code == "ERR_LLM_INVALID_JSON"

    # 4. Wrong Chinese script variant: Traditional characters returned for zh-Hans
    wrong_script_hans = FakeLlmClient(
        response_content=json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "今天搭計程車去車站吧。"},
                    {"id": 2, "text": "非常感謝。"},
                ]
            },
            ensure_ascii=False,
        )
    )
    out_zh_hans = run_smoketest(
        _clean_config(tmp_path, target="zh-Hans"),
        out_dir=tmp_path / "wrong_hans",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(**base_kwargs, local_llm=wrong_script_hans),
    )
    assert out_zh_hans.report.passed is False
    assert out_zh_hans.report.checks[5].error_code == "ERR_LLM_ZH_SCRIPT_PURITY"
    assert "車" in str(out_zh_hans.report.checks[5].details.get("wrong_script_chars", ""))

    # 5. Wrong Chinese script variant: Simplified characters returned for zh-Hant
    wrong_script_hant = FakeLlmClient(
        response_content=json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "今天坐出租车去车站吧。"},
                    {"id": 2, "text": "非常感谢。"},
                ]
            },
            ensure_ascii=False,
        )
    )
    out_zh_hant = run_smoketest(
        _clean_config(tmp_path, target="zh-Hant"),
        out_dir=tmp_path / "wrong_hant",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(**base_kwargs, local_llm=wrong_script_hant),
    )
    assert out_zh_hant.report.passed is False
    assert out_zh_hant.report.checks[5].error_code == "ERR_LLM_ZH_SCRIPT_PURITY"

    # 6. Strict synthetic binding ignored on zh-HK (Traditional OK, but wrong regional term)
    ignored_binding_hk = FakeLlmClient(
        response_content=json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "今日坐計程車去車站啦。"},
                    {"id": 2, "text": "多謝晒。"},
                ]
            },
            ensure_ascii=False,
        )
    )
    out_hk = run_smoketest(
        _clean_config(tmp_path, target="zh-HK"),
        out_dir=tmp_path / "ignored_hk",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(**base_kwargs, local_llm=ignored_binding_hk),
    )
    assert out_hk.report.passed is False
    assert out_hk.report.checks[5].error_code == "ERR_LLM_BINDING_IGNORED"
    assert out_hk.report.checks[5].details["expected_binding"] == "的士"

    # 7. Frontier enabled: verifies both local and frontier checks execute
    frontier_err_llm = FakeLlmClient(
        complete_error=LlmError("LLM authentication failed (HTTP 401)")
    )
    out_frontier = run_smoketest(
        _clean_config(tmp_path, target="zh-Hans", frontier_enabled=True),
        out_dir=tmp_path / "frontier_fail",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(
            **base_kwargs,
            local_llm=FakeLlmClient(),
            frontier_llm=frontier_err_llm,
        ),
    )
    assert len(out_frontier.report.checks) == 7
    assert out_frontier.report.checks[5].id == "llm_local_roundtrip"
    assert out_frontier.report.checks[5].status == CheckStatus.PASS
    assert out_frontier.report.checks[6].id == "llm_frontier_roundtrip"
    assert out_frontier.report.checks[6].status == CheckStatus.FAIL
    assert out_frontier.report.checks[6].error_code == "ERR_LLM_AUTH_FAILED"
    assert out_frontier.report.passed is False
    assert out_frontier.report.target_lang == TargetLang.ZH_HANS
