"""Tests for languages, frozen Pydantic models, events, protocols, and lazy-import invariants."""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from kotosub.adapters.base import (
    AsrEngine,
    HealthCheckResult,
    LlmClient,
    LlmMessage,
    LlmResponse,
    Separator,
)
from kotosub.events import EventEmitter
from kotosub.languages import (
    TargetLang,
    binding_fallback_chain,
    is_chinese,
    is_simplified_chinese,
    is_traditional_chinese,
    resolve_language,
)
from kotosub.models import (
    BatchRunReport,
    BindingEntry,
    CheckStatus,
    Cue,
    ExitCode,
    MatchMode,
    MergedBindings,
    OperatingMode,
    PreflightMode,
    RunReport,
    RunStatus,
    SmokeTestCheck,
    SmokeTestReport,
    StemKind,
    TranscriptCache,
    VerificationFlag,
    WordTimestamp,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("zh-Hans", TargetLang.ZH_HANS),
        ("zh", TargetLang.ZH_HANS),
        ("cn", TargetLang.ZH_HANS),
        ("zh-cn", TargetLang.ZH_HANS),
        ("ZH_CN", TargetLang.ZH_HANS),
        ("sc", TargetLang.ZH_HANS),
        ("zh-Hant", TargetLang.ZH_HANT),
        ("tw", TargetLang.ZH_HANT),
        ("zh-tw", TargetLang.ZH_HANT),
        ("tc", TargetLang.ZH_HANT),
        ("zh-HK", TargetLang.ZH_HK),
        ("hk", TargetLang.ZH_HK),
        ("zh-hant-hk", TargetLang.ZH_HK),
        ("  ZH_Hant_HK  ", TargetLang.ZH_HK),
        ("en", TargetLang.EN),
        ("en-us", TargetLang.EN),
        ("en-gb", TargetLang.EN),
        ("ja", TargetLang.JA),
        ("jp", TargetLang.JA),
        ("ja-jp", TargetLang.JA),
    ],
)
def test_language_resolution_aliases(raw: str, expected: TargetLang) -> None:
    assert resolve_language(raw) == expected


def test_language_resolution_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported target language"):
        resolve_language("fr-FR")


def test_language_fallback_chains_and_predicates() -> None:
    assert binding_fallback_chain("cn") == ("zh-Hans", "zh")
    assert binding_fallback_chain("tw") == ("zh-Hant", "zh")
    assert binding_fallback_chain("hk") == ("zh-HK", "zh-Hant", "zh")
    assert binding_fallback_chain("en-us") == ("en",)
    assert binding_fallback_chain("jp") == ("canonical",)

    assert is_chinese(TargetLang.ZH_HANS)
    assert is_simplified_chinese(TargetLang.ZH_HANS)
    assert not is_traditional_chinese(TargetLang.ZH_HANS)
    assert is_traditional_chinese(TargetLang.ZH_HANT)
    assert is_traditional_chinese(TargetLang.ZH_HK)
    assert not is_chinese(TargetLang.EN)
    assert not is_chinese(TargetLang.JA)


def test_exit_codes_exact_values() -> None:
    assert int(ExitCode.OK) == 0
    assert int(ExitCode.INTERNAL_ERROR) == 1
    assert int(ExitCode.FLAGGED) == 2
    assert int(ExitCode.CONFIG_ERROR) == 10
    assert int(ExitCode.PREFLIGHT_FAILED) == 15
    assert int(ExitCode.INGEST_ERROR) == 20
    assert int(ExitCode.ASR_ERROR) == 30
    assert int(ExitCode.LLM_ERROR) == 40


def test_cue_and_word_timestamp_immutability_and_strictness() -> None:
    word = WordTimestamp(word="光", start_ms=100, end_ms=300, confidence=0.95)
    cue = Cue(
        cue_id=1,
        start_ms=100,
        end_ms=1200,
        raw_text="ほしのひかりだ",
        normalized_text="星野光だ",
        translated_text="是星野光",
        words=(word,),
        confidence=0.91,
        speaker_id="spk_0",
        stem_kind=StemKind.DIALOGUE,
    )
    assert cue.duration_ms == 1100
    assert cue.source_text == "星野光だ"

    with pytest.raises(ValidationError):
        cue.raw_text = "mutated"

    with pytest.raises(ValidationError):
        WordTimestamp(word="bad", start_ms=500, end_ms=200)

    with pytest.raises(ValidationError):
        Cue.model_validate(
            {
                "cue_id": 1,
                "start_ms": 0,
                "end_ms": 100,
                "raw_text": "テスト",
                "unknown_field": 123,
            }
        )


def test_binding_entry_fallback_and_regex_validation() -> None:
    taxi = BindingEntry.model_validate(
        {
            "canonical": "タクシー",
            "zh-Hans": "出租车",
            "zh-Hant": "計程車",
            "zh-HK": "的士",
            "en": "taxi",
        }
    )
    assert taxi.resolve_target("cn") == "出租车"
    assert taxi.resolve_target("tw") == "計程車"
    assert taxi.resolve_target("hk") == "的士"
    assert taxi.resolve_target("en-gb") == "taxi"
    assert taxi.resolve_target("jp") == "タクシー"

    # zh-HK falls back to zh-Hant, then zh
    fallback_entry = BindingEntry.model_validate(
        {"canonical": "学園祭", "zh": "学园祭", "zh-Hant": "學園祭"}
    )
    assert fallback_entry.resolve_target("zh-HK") == "學園祭"
    assert fallback_entry.resolve_target("zh-Hans") == "学园祭"

    with pytest.raises(ValidationError, match="Invalid regex"):
        BindingEntry(canonical="[unclosed", match_mode=MatchMode.REGEX)

    with pytest.raises(ValidationError):
        BindingEntry.model_validate({"canonical": "光", "extra_key": True})


def test_cache_and_report_models_round_trip() -> None:
    cue = Cue(cue_id=0, start_ms=0, end_ms=1000, raw_text="おはよう")
    cache = TranscriptCache(
        cache_key="abc123",
        media_hash="deadbeef",
        source_path="ep01.mkv",
        separator_mode="2pass",
        asr_backend="qwen3-asr-http",
        asr_model="Qwen3-ASR-1.7B",
        cues=(cue,),
    )
    assert TranscriptCache.model_validate_json(cache.model_dump_json()) == cache

    flag = VerificationFlag(cue_id=0, code="ERR_CPS_EXCEEDED", message="Too fast")
    check = SmokeTestCheck(
        id="env_and_paths", step=1, name="Env & Paths", status=CheckStatus.PASS
    )
    smoke = SmokeTestReport(
        mode=PreflightMode.FAST,
        passed=True,
        status=CheckStatus.PASS,
        target_lang=TargetLang.ZH_HANS,
        checks=(check,),
    )
    run_report = RunReport(
        status=RunStatus.FLAGGED,
        exit_code=ExitCode.FLAGGED,
        target_lang=TargetLang.ZH_HANS,
        input_path="ep01.mkv",
        outputs=("ep01.zh-Hans.ass", "ep01.report.json"),
        preflight=smoke,
        total_cues=1,
        passed_cues=0,
        flagged_cues_count=1,
        pass_rate=0.0,
        flagged_cues=(flag,),
    )
    assert RunReport.model_validate_json(run_report.model_dump_json()) == run_report

    batch = BatchRunReport(
        status=RunStatus.FLAGGED,
        exit_code=ExitCode.FLAGGED,
        operating_mode=OperatingMode.ASMR,
        target_lang=TargetLang.ZH_HANS,
        input_dir="album",
        output_dir="out",
        total_tracks=1,
        flagged_tracks=1,
        tracks=(run_report,),
    )
    assert BatchRunReport.model_validate_json(batch.model_dump_json()) == batch

    merged = MergedBindings()
    assert merged.by_canonical() == {}


def test_event_emitter_ndjson_and_silence() -> None:
    silent_buf = io.StringIO()
    silent = EventEmitter(enabled=False, stream=silent_buf)
    silent.preflight_start(mode="fast", checks=6)
    silent.run_complete(outputs=("a.ass",), total_cues=10, flagged_cues=0, exit_code=ExitCode.OK)
    assert silent_buf.getvalue() == ""

    buf = io.StringIO()
    emitter = EventEmitter(enabled=True, stream=buf)
    emitter.preflight_start(mode="fast", checks=6)
    emitter.preflight_check(
        check_id="llm_local_roundtrip", status=CheckStatus.PASS, latency_ms=610
    )
    emitter.stage_start(stage="translate", ts="2026-12-23T17:20:01Z")
    emitter.batch_done(batch=3, total_batches=18, pass_rate=0.92, escalated=False, resumed=False)
    emitter.batch_escalated(
        batch=4, reason="pass_rate_below_threshold", pass_rate=0.6, cues=12
    )
    emitter.run_complete(
        outputs=("ep04.zh-Hans.ass", "ep04.report.json"),
        total_cues=412,
        flagged_cues=3,
        exit_code=ExitCode.FLAGGED,
    )

    lines = [line for line in buf.getvalue().splitlines() if line]
    assert len(lines) == 6
    parsed = [json.loads(line) for line in lines]
    assert parsed[0] == {"event": "preflight_start", "mode": "fast", "checks": 6}
    assert parsed[1] == {
        "event": "preflight_check",
        "id": "llm_local_roundtrip",
        "status": "pass",
        "latency_ms": 610,
    }
    assert parsed[2] == {
        "event": "stage_start",
        "stage": "translate",
        "ts": "2026-12-23T17:20:01Z",
    }
    assert parsed[3]["event"] == "batch_done"
    assert parsed[4]["event"] == "batch_escalated"
    assert parsed[5] == {
        "event": "run_complete",
        "outputs": ["ep04.zh-Hans.ass", "ep04.report.json"],
        "total_cues": 412,
        "flagged_cues": 3,
        "exit_code": 2,
    }


def test_adapter_protocols_runtime_checkable() -> None:
    class _DummySeparator:
        @property
        def name(self) -> str:
            return "dummy-sep"

        def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
            return {StemKind.VOCALS: out_dir / audio_path.name}

        def health_check(self) -> HealthCheckResult:
            return HealthCheckResult(ok=True)

    class _DummyAsr:
        @property
        def name(self) -> str:
            return "dummy-asr"

        @property
        def model_name(self) -> str:
            return "Qwen3-ASR-1.7B"

        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str = "ja",
            word_timestamps: bool = True,
            vad_threshold: float | None = None,
        ) -> tuple[Cue, ...]:
            _ = (audio_path, language, word_timestamps, vad_threshold)
            return ()

        def health_check(self) -> HealthCheckResult:
            return HealthCheckResult(ok=True)

    class _DummyLlm:
        @property
        def name(self) -> str:
            return "dummy-llm"

        @property
        def model_name(self) -> str:
            return "Qwen3-14B"

        def complete(
            self,
            messages: Sequence[LlmMessage],
            *,
            temperature: float | None = None,
            json_mode: bool = True,
            extra_body: Mapping[str, Any] | None = None,
        ) -> LlmResponse:
            _ = (messages, temperature, json_mode, extra_body)
            return LlmResponse(content="[]", model=self.model_name)

        def health_check(self) -> HealthCheckResult:
            return HealthCheckResult(ok=True)

    assert isinstance(_DummySeparator(), Separator)
    assert isinstance(_DummyAsr(), AsrEngine)
    assert isinstance(_DummyLlm(), LlmClient)


def test_no_heavy_ml_top_level_imports() -> None:
    forbidden = ("torch", "faster_whisper", "audio_separator", "demucs")
    for mod in forbidden:
        assert mod not in sys.modules
