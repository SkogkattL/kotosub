"""End-to-end integration tests for the full kotosub pipeline and CLI."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import kotosub.cli as cli_mod
from kotosub.adapters.base import HealthCheckResult, LlmMessage, LlmResponse
from kotosub.cli import run_cli
from kotosub.models import (
    BatchRunReport,
    Cue,
    ExitCode,
    FlagCode,
    RunReport,
    RunStatus,
    SmokeTestReport,
    StemKind,
    WordTimestamp,
)
from kotosub.smoketest import PipelineAdapters

# ---------------------------------------------------------------------------
# Reusable offline fakes for end-to-end orchestration tests
# ---------------------------------------------------------------------------


def _extract_user_payload(messages: Sequence[LlmMessage]) -> dict[str, Any]:
    user_content = messages[-1].content
    payload_str = user_content.split("\n\n", 1)[1]
    parsed: dict[str, Any] = json.loads(payload_str)
    return parsed


class E2eCommandRunner:
    """Offline fake for `ffmpeg` and `ffprobe` recording every invocation."""

    def __init__(
        self,
        *,
        width: int | None = 1080,
        height: int | None = 1920,
        has_audio: bool = True,
        audio_channels: int = 2,
        fail_all: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.has_audio = has_audio
        self.audio_channels = audio_channels
        self.fail_all = fail_all
        self.calls: list[list[str]] = []

    def __call__(
        self,
        args: Sequence[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del capture_output, text, check, timeout
        argv = list(args)
        self.calls.append(argv)
        if self.fail_all:
            raise AssertionError(f"FFmpeg/ffprobe should not have been invoked: {argv}")

        if "-version" in argv:
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout="ffmpeg version 7.0-e2e\n", stderr=""
            )

        exe = Path(argv[0]).name.lower()
        if "ffprobe" in exe:
            streams: list[dict[str, Any]] = []
            if self.width is not None and self.height is not None:
                streams.append(
                    {
                        "index": 0,
                        "codec_type": "video",
                        "codec_name": "h264",
                        "width": self.width,
                        "height": self.height,
                    }
                )
            if self.has_audio:
                streams.append(
                    {
                        "index": 1,
                        "codec_type": "audio",
                        "codec_name": "flac",
                        "channels": self.audio_channels,
                        "sample_rate": "48000",
                    }
                )
            return subprocess.CompletedProcess(
                args=argv,
                returncode=0,
                stdout=json.dumps({"format": {"duration": "30.0"}, "streams": streams}),
                stderr="",
            )

        # ffmpeg WAV output
        out_path = Path(argv[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF0000WAVEfmt ")
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")


class E2eSeparator:
    def __init__(self, *, forbid_calls: bool = False) -> None:
        self.forbid_calls = forbid_calls
        self.health_calls = 0
        self.separate_calls: list[Path] = []

    @property
    def name(self) -> str:
        return "2pass:mock"

    def health_check(self) -> HealthCheckResult:
        if self.forbid_calls:
            raise AssertionError("Separator health_check should not be called.")
        self.health_calls += 1
        return HealthCheckResult(ok=True, latency_ms=1, message="separator ready")

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
        if self.forbid_calls:
            raise AssertionError("Separator separate should not be called.")
        self.separate_calls.append(audio_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals = out_dir / f"{audio_path.stem}_vocals.wav"
        vocals.write_bytes(audio_path.read_bytes())
        return {StemKind.VOCALS: vocals}


class E2eAsrEngine:
    def __init__(
        self,
        cues_provider: Callable[[Path, int], Sequence[Cue]],
        *,
        forbid_calls: bool = False,
    ) -> None:
        self._cues_provider = cues_provider
        self.forbid_calls = forbid_calls
        self.health_calls = 0
        self.transcribe_calls: list[Path] = []
        self.vad_thresholds: list[float | None] = []

    @property
    def name(self) -> str:
        return "qwen3-asr-http"

    @property
    def model_name(self) -> str:
        return "Qwen3-ASR-1.7B"

    def health_check(self) -> HealthCheckResult:
        if self.forbid_calls:
            raise AssertionError("ASR health_check should not be called.")
        self.health_calls += 1
        return HealthCheckResult(ok=True, latency_ms=1, message="asr ready")

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "ja",
        word_timestamps: bool = True,
        vad_threshold: float | None = None,
    ) -> tuple[Cue, ...]:
        del language, word_timestamps
        if self.forbid_calls:
            raise AssertionError("ASR transcribe should not be called.")
        idx = len(self.transcribe_calls)
        self.transcribe_calls.append(audio_path)
        self.vad_thresholds.append(vad_threshold)
        return tuple(self._cues_provider(audio_path, idx))


class E2eLlmClient:
    """Dynamic mock LLM that handles Step 6 synthetic probes and real pipeline batches."""

    def __init__(
        self,
        translate_fn: Callable[[dict[str, Any]], str],
        *,
        model: str = "HY-MT1.5-7B",
        health: HealthCheckResult | None = None,
        forbid_calls: bool = False,
    ) -> None:
        self._translate_fn = translate_fn
        self._model = model
        self._health = health or HealthCheckResult(ok=True, latency_ms=2, message="llm ready")
        self.forbid_calls = forbid_calls
        self.health_calls = 0
        self.preflight_calls = 0
        self.batch_calls = 0

    @property
    def name(self) -> str:
        return "mock-llm"

    @property
    def model_name(self) -> str:
        return self._model

    def health_check(self) -> HealthCheckResult:
        if self.forbid_calls:
            raise AssertionError("LLM health_check should not be called.")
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
        if self.forbid_calls:
            raise AssertionError("LLM complete should not be called.")
        payload = _extract_user_payload(messages)
        cues = payload.get("cues", [])
        if (
            len(cues) == 2
            and cues[0].get("text") == "今日は駅までタクシーで行きましょう。"
            and cues[1].get("text") == "本当にありがとうございました。"
        ):
            self.preflight_calls += 1
            target = payload.get("target_lang", "zh-Hans")
            if target == "en":
                reply = {
                    "translations": [
                        {"id": 1, "text": "Let's take a taxi to the station today."},
                        {"id": 2, "text": "Thank you very much."},
                    ]
                }
            elif target == "zh-Hant":
                reply = {
                    "translations": [
                        {"id": 1, "text": "今天搭計程車去車站吧。"},
                        {"id": 2, "text": "非常感謝。"},
                    ]
                }
            elif target == "zh-HK":
                reply = {
                    "translations": [
                        {"id": 1, "text": "今日坐的士去車站啦。"},
                        {"id": 2, "text": "多謝晒。"},
                    ]
                }
            else:
                reply = {
                    "translations": [
                        {"id": 1, "text": "今天坐出租车去车站吧。"},
                        {"id": 2, "text": "非常感谢。"},
                    ]
                }
            return LlmResponse(
                content=json.dumps(reply, ensure_ascii=False),
                model=self._model,
                latency_ms=5,
            )

        self.batch_calls += 1
        content = self._translate_fn(payload)
        return LlmResponse(content=content, model=self._model, latency_ms=8)


def _write_base_config(tmp_path: Path, *, extra_toml: str = "") -> Path:
    cfg_path = tmp_path / "kotosub.toml"
    cfg_path.write_text(
        f"""
[defaults]
cache_dir = "{(tmp_path / '.kotosub_cache').as_posix()}"

[llm.local]
model = "HY-MT1.5-7B"
batch_size = 16
{extra_toml}
""",
        encoding="utf-8",
    )
    return cfg_path


# ---------------------------------------------------------------------------
# 1. Full `video` mode run + cached ASR hit on Run #2 + retranslate + exit 0 vs 2
# ---------------------------------------------------------------------------


def test_e2e_video_mode_asr_cache_retranslate_and_exit_0_vs_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video = tmp_path / "ep04.mp4"
    video.write_bytes(b"synthetic-mp4-content-ep04")
    cfg_path = _write_base_config(tmp_path)

    binding_v1 = tmp_path / "b_v1.yaml"
    binding_v1.write_text(
        """
version: 1
entries:
  - canonical: "星野光"
    asr_aliases: ["星野ひかり"]
    zh-Hans: "星野光"
    en: "Hikari Hoshino"
    strict: true
""",
        encoding="utf-8",
    )
    binding_v2 = tmp_path / "b_v2.yaml"
    binding_v2.write_text(
        """
version: 1
entries:
  - canonical: "星野光"
    asr_aliases: ["星野ひかり"]
    zh-Hans: "光酱"
    en: "Hikari-chan"
    strict: true
""",
        encoding="utf-8",
    )

    # ASR returns 3 cues: hallucination outro + alias dialogue + lyrics cue in 00:10-00:16
    def asr_provider(_audio: Path, _call_idx: int) -> Sequence[Cue]:
        return (
            Cue(
                cue_id=1,
                start_ms=0,
                end_ms=1000,
                raw_text="ご視聴ありがとうございました",
                confidence=0.9,
            ),
            Cue(
                cue_id=2,
                start_ms=1500,
                end_ms=5500,
                raw_text="星野ひかりは学園祭へ行く。",
                words=(
                    WordTimestamp(
                        word="星野ひかりは",
                        start_ms=1500,
                        end_ms=3500,
                        confidence=0.95,
                    ),
                    WordTimestamp(
                        word="学園祭へ行く。",
                        start_ms=3500,
                        end_ms=5500,
                        confidence=0.96,
                    ),
                ),
                confidence=0.95,
            ),
            Cue(
                cue_id=3,
                start_ms=11000,
                end_ms=15000,
                raw_text="夢を歌おう。",
                words=(WordTimestamp(word="夢を歌おう。", start_ms=11000, end_ms=15000),),
                confidence=0.94,
            ),
        )

    def translate_clean(payload: dict[str, Any]) -> str:
        target = payload["target_lang"]
        bindings_list = payload.get("terminology_bindings", [])
        name_term = bindings_list[0]["target"] if bindings_list else "星野光"
        out_items: list[dict[str, Any]] = []
        for cue in payload["cues"]:
            text = cue["text"]
            if "星野光" in text:
                if target == "en":
                    translated = f"{name_term} goes to the festival."
                else:
                    translated = f"{name_term}去学园祭。"
            else:
                translated = "Let's sing our dream." if target == "en" else "一起唱出梦想吧。"
            out_items.append({"id": cue["id"], "text": translated})
        return json.dumps({"translations": out_items}, ensure_ascii=False)

    runner = E2eCommandRunner(width=1080, height=1920)
    sep = E2eSeparator()
    asr = E2eAsrEngine(asr_provider)
    llm = E2eLlmClient(translate_clean)

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    # --- Run #1: full video mode -> exit 0 ---
    out1 = tmp_path / "run1"
    code1 = run_cli(
        [
            "run",
            str(video),
            "-c",
            str(cfg_path),
            "-b",
            str(binding_v1),
            "-o",
            str(out1),
            "--lyrics-range",
            "00:10-00:16",
            "--source-track",
            "bilingual",
        ]
    )
    cap1 = capsys.readouterr()
    assert code1 == int(ExitCode.OK)
    assert cap1.out == ""
    assert len(asr.transcribe_calls) == 1
    assert len(sep.separate_calls) == 1

    ass_text = (out1 / "ep04.zh-Hans.ass").read_text("utf-8")
    srt_text = (out1 / "ep04.zh-Hans.srt").read_text("utf-8")
    report1 = RunReport.model_validate_json((out1 / "ep04.report.json").read_text("utf-8"))

    assert report1.status == RunStatus.SUCCESS
    assert report1.exit_code == ExitCode.OK
    assert report1.asr_cached is False
    assert report1.total_cues == 2  # hallucination filtered out
    assert report1.flagged_cues_count == 0
    assert "PlayResX: 1080" in ass_text
    assert "PlayResY: 1920" in ass_text
    assert ",Lyrics," in ass_text
    assert "星野光去学园祭。" in ass_text
    assert "星野光は学園祭へ行く。" in ass_text  # alias normalized in bilingual JA track
    assert "星野ひかり" not in srt_text

    # --- Run #2: same video -> cached ASR hit (no re-transcription, no re-separation) ---
    out2 = tmp_path / "run2"
    code2 = run_cli(
        [
            "run",
            str(video),
            "-c",
            str(cfg_path),
            "-b",
            str(binding_v1),
            "-o",
            str(out2),
        ]
    )
    cap2 = capsys.readouterr()
    assert code2 == int(ExitCode.OK)
    assert cap2.out == ""
    assert len(asr.transcribe_calls) == 1  # CACHED HIT!
    assert len(sep.separate_calls) == 1
    report2 = RunReport.model_validate_json((out2 / "ep04.report.json").read_text("utf-8"))
    assert report2.asr_cached is True
    assert report2.resumed_batches == 1  # checkpoint also reused cleanly!

    # --- Run #3: --force-asr + --no-resume re-runs both ASR and LLM ---
    prev_batch_calls = llm.batch_calls
    out3 = tmp_path / "run3"
    code3 = run_cli(
        [
            "run",
            str(video),
            "-c",
            str(cfg_path),
            "-b",
            str(binding_v1),
            "-o",
            str(out3),
            "--force-asr",
            "--no-resume",
        ]
    )
    capsys.readouterr()
    assert code3 == int(ExitCode.OK)
    assert len(asr.transcribe_calls) == 2
    assert llm.batch_calls == prev_batch_calls + 1

    # --- Retranslate with updated binding (binding_v2) -> skips ASR completely ---
    out_re = tmp_path / "retranslate_out"
    code_re = run_cli(
        [
            "retranslate",
            str(video),
            "-c",
            str(cfg_path),
            "-b",
            str(binding_v2),
            "-o",
            str(out_re),
        ]
    )
    cap_re = capsys.readouterr()
    assert code_re == int(ExitCode.OK)
    assert cap_re.out == ""
    assert len(asr.transcribe_calls) == 2  # still 2 — retranslate never runs ASR
    assert "光酱去学园祭。" in (out_re / "ep04.zh-Hans.srt").read_text("utf-8")
    re_report = RunReport.model_validate_json((out_re / "ep04.report.json").read_text("utf-8"))
    assert re_report.asr_cached is True

    # Also test direct *.asr.json path input to `retranslate`
    asr_json_files = list((tmp_path / ".kotosub_cache").glob("*.asr.json"))
    assert len(asr_json_files) == 1
    out_re_json = tmp_path / "retranslate_from_json"
    code_re_json = run_cli(
        [
            "retranslate",
            str(asr_json_files[0]),
            "-c",
            str(cfg_path),
            "-b",
            str(binding_v2),
            "-t",
            "en",
            "-o",
            str(out_re_json),
        ]
    )
    capsys.readouterr()
    assert code_re_json == int(ExitCode.OK)
    assert "Hikari-chan goes to the festival." in (out_re_json / "ep04.en.srt").read_text("utf-8")

    # --- Exit code 2 (FLAGGED): strict binding violated -> subtitles + report emitted, exit 2 ---
    bad_llm = E2eLlmClient(
        lambda payload: json.dumps(
            {
                "translations": [
                    {"id": cue["id"], "text": "她去参加学校活动。"} for cue in payload["cues"]
                ]
            },
            ensure_ascii=False,
        )
    )
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=bad_llm,
        ),
    )
    out_flagged = tmp_path / "flagged_out"
    code_flagged = run_cli(
        [
            "retranslate",
            str(video),
            "-c",
            str(cfg_path),
            "-b",
            str(binding_v1),
            "-o",
            str(out_flagged),
            "--no-resume",
            "--no-escalate",
        ]
    )
    cap_flagged = capsys.readouterr()
    assert code_flagged == int(ExitCode.FLAGGED)
    assert cap_flagged.out == ""
    assert (out_flagged / "ep04.zh-Hans.ass").is_file()
    assert (out_flagged / "ep04.zh-Hans.srt").is_file()
    flagged_report = RunReport.model_validate_json(
        (out_flagged / "ep04.report.json").read_text("utf-8")
    )
    assert flagged_report.status == RunStatus.FLAGGED
    assert flagged_report.exit_code == ExitCode.FLAGGED
    assert flagged_report.flagged_cues_count == 1
    assert flagged_report.flagged_cues[0].code == FlagCode.ERR_BINDING_MISSING.value

    # Missing ASR cache on retranslate -> exit 30 (ASR_ERROR)
    uncached = tmp_path / "never_seen.mp4"
    uncached.write_bytes(b"different-media-bytes")
    code_missing = run_cli(["retranslate", str(uncached), "-c", str(cfg_path)])
    capsys.readouterr()
    assert code_missing == int(ExitCode.ASR_ERROR)


# ---------------------------------------------------------------------------
# 2. Full `asmr` mode directory batch run (2 tracks, .lrc + .vtt, ERR_LLM_REFUSAL)
# ---------------------------------------------------------------------------


def test_e2e_asmr_directory_batch_lrc_vtt_and_refusal_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    album_dir = tmp_path / "asmr_album"
    album_dir.mkdir()
    track1 = album_dir / "01_welcome.flac"
    track2 = album_dir / "02_whisper.flac"
    track1.write_bytes(b"track-1-audio-bytes")
    track2.write_bytes(b"track-2-audio-bytes")

    binding = tmp_path / "asmr_binding.yaml"
    binding.write_text(
        'version: 1\nentries:\n  - canonical: "先輩"\n    zh-Hans: "前辈"\n    strict: true\n',
        encoding="utf-8",
    )
    cfg_path = _write_base_config(tmp_path)

    def asr_provider(_audio: Path, call_idx: int) -> Sequence[Cue]:
        if call_idx == 0:
            return (
                Cue(
                    cue_id=1,
                    start_ms=500,
                    end_ms=4000,
                    raw_text="先輩、おかえりなさい。",
                    confidence=0.92,
                ),
            )
        return (
            Cue(
                cue_id=1,
                start_ms=1000,
                end_ms=5000,
                raw_text="しーしーしー",  # ASMR sound trigger hallucination -> filtered
                confidence=0.30,
            ),
            Cue(
                cue_id=2,
                start_ms=6000,
                end_ms=11000,
                raw_text="先輩、耳元で囁いてもいい？",
                confidence=0.88,
            ),
        )

    def translate_asmr(payload: dict[str, Any]) -> str:
        items: list[dict[str, Any]] = []
        for cue in payload["cues"]:
            if "囁いて" in cue["text"]:
                # Simulate a model refusal on Track 2
                items.append({"id": cue["id"], "text": "抱歉，我无法满足这个请求。"})
            else:
                items.append({"id": cue["id"], "text": "前辈，欢迎回来。"})
        return json.dumps({"translations": items}, ensure_ascii=False)

    runner = E2eCommandRunner(width=None, height=None, has_audio=True, audio_channels=2)
    asr = E2eAsrEngine(asr_provider)
    llm = E2eLlmClient(translate_asmr)

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    out_dir = tmp_path / "asmr_out"
    code = run_cli(
        [
            "run",
            str(album_dir),
            "--mode",
            "asmr",
            "-c",
            str(cfg_path),
            "-b",
            str(binding),
            "-o",
            str(out_dir),
            "--source-track",
            "bilingual",
        ]
    )
    captured = capsys.readouterr()
    assert code == int(ExitCode.FLAGGED)
    assert captured.out == ""

    # Pre-flight ran ONCE across the 2-track batch
    assert llm.preflight_calls == 1
    assert len(asr.transcribe_calls) == 2
    # ASMR mode lowered VAD threshold to 0.25 and used default formats [.lrc, .vtt]
    assert asr.vad_thresholds == [0.25, 0.25]

    # Per-track .lrc + .vtt + .report.json emitted (no .ass/.srt)
    for stem in ("01_welcome", "02_whisper"):
        assert (out_dir / f"{stem}.zh-Hans.lrc").is_file()
        assert (out_dir / f"{stem}.zh-Hans.vtt").is_file()
        assert (out_dir / f"{stem}.report.json").is_file()
        assert not (out_dir / f"{stem}.zh-Hans.ass").exists()
        assert not (out_dir / f"{stem}.zh-Hans.srt").exists()

    t1_lrc = (out_dir / "01_welcome.zh-Hans.lrc").read_text("utf-8")
    assert "前辈，欢迎回来。" in t1_lrc
    assert "先輩、おかえりなさい。" in t1_lrc

    t2_report = RunReport.model_validate_json(
        (out_dir / "02_whisper.report.json").read_text("utf-8")
    )
    assert t2_report.status == RunStatus.FLAGGED
    assert any(flag.code == FlagCode.ERR_LLM_REFUSAL.value for flag in t2_report.flagged_cues)

    # Folder-level batch report written and aggregated cleanly
    batch_path = out_dir / "kotosub.batch.report.json"
    assert batch_path.is_file()
    batch = BatchRunReport.model_validate_json(batch_path.read_text("utf-8"))
    assert batch.status == RunStatus.FLAGGED
    assert batch.exit_code == ExitCode.FLAGGED
    assert batch.total_tracks == 2
    assert batch.succeeded_tracks == 1
    assert batch.flagged_tracks == 1
    assert batch.failed_tracks == 0
    assert batch.total_cues == 2
    assert batch.total_flagged_cues == 1
    assert batch.preflight is not None
    assert batch.preflight.passed is True


# ---------------------------------------------------------------------------
# 3. `.srt` input bypass skipping Stages 1-2
# ---------------------------------------------------------------------------


def test_e2e_srt_bypass_skips_stages_1_and_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    srt_in = tmp_path / "episode.srt"
    srt_in.write_text(
        (
            "1\n"
            "00:00:01,250 --> 00:00:04,500\n"
            "おはようございます。\n\n"
            "2\n"
            "00:00:05,000 --> 00:00:08,750\n"
            "今日も頑張りましょう。\n"
        ),
        encoding="utf-8",
    )
    cfg_path = _write_base_config(tmp_path)

    # Forbid ANY calls to ffmpeg, separator, or ASR!
    runner = E2eCommandRunner(fail_all=True)
    sep = E2eSeparator(forbid_calls=True)
    asr = E2eAsrEngine(lambda _p, _i: (), forbid_calls=True)
    llm = E2eLlmClient(
        lambda payload: json.dumps(
            {
                "translations": [
                    {
                        "id": cue["id"],
                        "text": "Good morning." if cue["id"] == 1 else "Let's do our best today.",
                    }
                    for cue in payload["cues"]
                ]
            }
        )
    )

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda _: None,
            separator=sep,
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    out_dir = tmp_path / "srt_out"
    code = run_cli(
        [
            "run",
            str(srt_in),
            "-t",
            "en",
            "-c",
            str(cfg_path),
            "-o",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert captured.out == ""
    assert runner.calls == []
    assert sep.separate_calls == []
    assert asr.transcribe_calls == []

    srt_out = (out_dir / "episode.en.srt").read_text("utf-8")
    assert "00:00:01,250 --> 00:00:04,500\nGood morning." in srt_out
    assert "00:00:05,000 --> 00:00:08,750\nLet's do our best today." in srt_out

    report = RunReport.model_validate_json((out_dir / "episode.report.json").read_text("utf-8"))
    assert report.status == RunStatus.SUCCESS
    assert report.models.asr_backend is None
    assert report.models.asr_model is None
    assert report.total_cues == 2


# ---------------------------------------------------------------------------
# 4. Pre-flight failure aborting with exit code 15 + JSON & MD reports
# ---------------------------------------------------------------------------


def test_e2e_preflight_failure_aborts_with_exit_15_and_writes_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video-bytes")
    cfg_path = _write_base_config(tmp_path)

    runner = E2eCommandRunner()
    sep = E2eSeparator()
    asr = E2eAsrEngine(lambda _p, _i: ())
    # Local LLM leaks <think> tags during pre-flight Step 6
    offline_llm = E2eLlmClient(
        lambda _p: "{}",
        health=HealthCheckResult(
            ok=False,
            error_code="ERR_LLM_UNREACHABLE",
            message="Local LLM server offline at http://127.0.0.1:8080/v1",
        ),
    )

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=offline_llm,
        ),
    )

    out_dir = tmp_path / "preflight_abort"
    code = run_cli(["run", str(media), "-c", str(cfg_path), "-o", str(out_dir)])
    captured = capsys.readouterr()

    assert code == int(ExitCode.PREFLIGHT_FAILED)
    assert captured.out == ""
    # Aborted before full processing: separator.separate and asr.transcribe NEVER called
    assert sep.separate_calls == []
    assert asr.transcribe_calls == []
    assert not (out_dir / "clip.zh-Hans.ass").exists()
    assert not (out_dir / "clip.zh-Hans.srt").exists()

    # Both JSON and Markdown smoke test reports written & synchronized
    st_json = out_dir / "clip.smoketest.report.json"
    st_md = out_dir / "clip.smoketest.report.md"
    assert st_json.is_file()
    assert st_md.is_file()
    st_report = SmokeTestReport.model_validate_json(st_json.read_text("utf-8"))
    assert st_report.passed is False
    assert "ERR_LLM_UNREACHABLE" in st_md.read_text("utf-8")

    # Run report written with status = "aborted_preflight"
    run_report = RunReport.model_validate_json((out_dir / "clip.report.json").read_text("utf-8"))
    assert run_report.status == RunStatus.ABORTED_PREFLIGHT
    assert run_report.exit_code == ExitCode.PREFLIGHT_FAILED
    assert run_report.preflight == st_report

    # Directory batch preflight abort also writes kotosub.batch.report.json (aborted_preflight)
    batch_dir = tmp_path / "batch_abort_in"
    batch_dir.mkdir()
    (batch_dir / "01.wav").write_bytes(b"a")
    (batch_dir / "02.wav").write_bytes(b"b")
    batch_out = tmp_path / "batch_abort_out"
    code_batch_abort = run_cli(
        ["run", str(batch_dir), "--mode", "asmr", "-c", str(cfg_path), "-o", str(batch_out)]
    )
    capsys.readouterr()
    assert code_batch_abort == int(ExitCode.PREFLIGHT_FAILED)
    assert (batch_out / "01.smoketest.report.json").is_file()
    assert (batch_out / "01.smoketest.report.md").is_file()
    aborted_batch = BatchRunReport.model_validate_json(
        (batch_out / "kotosub.batch.report.json").read_text("utf-8")
    )
    assert aborted_batch.status == RunStatus.ABORTED_PREFLIGHT
    assert aborted_batch.exit_code == ExitCode.PREFLIGHT_FAILED
    assert aborted_batch.total_tracks == 0


# ---------------------------------------------------------------------------
# 5. `-t ja` standalone Japanese bypass (zero LLM calls)
# ---------------------------------------------------------------------------


def test_e2e_target_ja_skips_llm_and_normalizes_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    media = tmp_path / "drama.mp4"
    media.write_bytes(b"drama-video-bytes")
    cfg_path = _write_base_config(tmp_path)
    binding = tmp_path / "names.yaml"
    binding.write_text(
        'version: 1\nentries:\n  - canonical: "星野光"\n    asr_aliases: ["ほしのひかり"]\n',
        encoding="utf-8",
    )

    runner = E2eCommandRunner()
    sep = E2eSeparator()
    asr = E2eAsrEngine(
        lambda _p, _i: (
            Cue(
                cue_id=1,
                start_ms=0,
                end_ms=4000,
                raw_text="ほしのひかりです。",
                confidence=0.95,
            ),
        )
    )
    # LLM MUST NEVER be touched when -t ja
    forbidden_llm = E2eLlmClient(lambda _p: "{}", forbid_calls=True)

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=forbidden_llm,
        ),
    )

    out_dir = tmp_path / "ja_out"
    code = run_cli(
        [
            "run",
            str(media),
            "-t",
            "jp",
            "-c",
            str(cfg_path),
            "-b",
            str(binding),
            "-o",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert captured.out == ""
    assert "星野光です。" in (out_dir / "drama.ja.srt").read_text("utf-8")
    assert "ほしのひかり" not in (out_dir / "drama.ja.srt").read_text("utf-8")
    report = RunReport.model_validate_json((out_dir / "drama.report.json").read_text("utf-8"))
    assert report.models.local_llm_model is None


# ---------------------------------------------------------------------------
# 6. Strict `stdout` NDJSON validation across run, batch, and preflight failure
# ---------------------------------------------------------------------------


def test_e2e_strict_stdout_ndjson_validation_with_json_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    album = tmp_path / "ndjson_batch"
    album.mkdir()
    (album / "01.wav").write_bytes(b"wav-1")
    (album / "02.wav").write_bytes(b"wav-2")
    cfg_path = _write_base_config(tmp_path)

    runner = E2eCommandRunner(width=None, height=None, has_audio=True)
    asr = E2eAsrEngine(
        lambda _p, _i: (
            Cue(cue_id=1, start_ms=0, end_ms=3000, raw_text="こんにちは。", confidence=0.95),
        )
    )
    llm = E2eLlmClient(
        lambda payload: json.dumps(
            {
                "translations": [
                    {"id": cue["id"], "text": "你好。"} for cue in payload["cues"]
                ]
            },
            ensure_ascii=False,
        )
    )

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    out_dir = tmp_path / "ndjson_out"
    code = run_cli(
        [
            "run",
            str(album),
            "--mode",
            "asmr",
            "-c",
            str(cfg_path),
            "-o",
            str(out_dir),
            "--json-events",
        ]
    )
    captured = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert captured.err != ""  # human summary strictly on stderr

    # Parse EVERY SINGLE LINE of stdout as strict JSON!
    raw_lines = captured.out.splitlines()
    assert len(raw_lines) >= 10
    parsed_events: list[dict[str, Any]] = []
    for line in raw_lines:
        assert line.strip() != ""
        obj = json.loads(line)
        assert isinstance(obj, dict)
        assert "event" in obj
        parsed_events.append(obj)

    event_types = [ev["event"] for ev in parsed_events]
    assert event_types[0] == "preflight_start"
    assert "preflight_check" in event_types
    assert "preflight_complete" in event_types
    assert event_types.count("track_start") == 2
    assert event_types.count("track_complete") == 2
    assert "stage_start" in event_types
    assert "stage_complete" in event_types
    assert "batch_done" in event_types
    assert event_types[-1] == "run_complete"
    assert parsed_events[-1]["exit_code"] == 0

    # Also verify pre-flight failure emits strictly valid NDJSON on stdout
    offline_llm = E2eLlmClient(
        lambda _p: "{}",
        health=HealthCheckResult(ok=False, error_code="ERR_LLM_UNREACHABLE", message="offline"),
    )
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            asr_engine=asr,
            local_llm=offline_llm,
        ),
    )
    fail_out = tmp_path / "ndjson_fail"
    code_fail = run_cli(
        [
            "run",
            str(album / "01.wav"),
            "--mode",
            "asmr",
            "-c",
            str(cfg_path),
            "-o",
            str(fail_out),
            "--json-events",
        ]
    )
    cap_fail = capsys.readouterr()
    assert code_fail == int(ExitCode.PREFLIGHT_FAILED)
    fail_lines = cap_fail.out.splitlines()
    assert len(fail_lines) >= 3
    fail_events = [json.loads(line) for line in fail_lines]
    assert fail_events[0]["event"] == "preflight_start"
    assert fail_events[-1]["event"] == "error"
    assert fail_events[-1]["exit_code"] == int(ExitCode.PREFLIGHT_FAILED)


# ---------------------------------------------------------------------------
# 7. Frontier escalation vs `--no-escalate` and batch pre-flight abort
# ---------------------------------------------------------------------------


def test_e2e_frontier_escalation_and_no_escalate_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    srt_in = tmp_path / "escalate.srt"
    srt_in.write_text(
        "1\n00:00:01,000 --> 00:00:04,000\n星野光はここにいる。\n",
        encoding="utf-8",
    )
    binding = tmp_path / "strict.yaml"
    binding.write_text(
        'version: 1\nentries:\n  - canonical: "星野光"\n    zh-Hans: "星野光"\n    strict: true\n',
        encoding="utf-8",
    )
    cfg_path = _write_base_config(
        tmp_path,
        extra_toml="""
[llm.frontier]
enabled = true
model = "gpt-5-mini"
api_key_env = ""
batch_escalate_threshold = 0.75
""",
    )

    local_bad = E2eLlmClient(
        lambda payload: json.dumps(
            {"translations": [{"id": cue["id"], "text": "她在这里。"} for cue in payload["cues"]]},
            ensure_ascii=False,
        )
    )
    frontier_good = E2eLlmClient(
        lambda payload: json.dumps(
            {
                "translations": [
                    {"id": cue["id"], "text": "星野光在这里。"} for cue in payload["cues"]
                ]
            },
            ensure_ascii=False,
        ),
        model="gpt-5-mini",
    )

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(local_llm=local_bad, frontier_llm=frontier_good),
    )

    # With --no-escalate: frontier MUST NOT be invoked, local output retained, exit 2
    out_no_esc = tmp_path / "no_escalate"
    code_no_esc = run_cli(
        [
            "run",
            str(srt_in),
            "-c",
            str(cfg_path),
            "-b",
            str(binding),
            "-o",
            str(out_no_esc),
            "--no-escalate",
            "--no-resume",
        ]
    )
    capsys.readouterr()
    assert code_no_esc == int(ExitCode.FLAGGED)
    assert frontier_good.preflight_calls == 0
    assert frontier_good.batch_calls == 0

    # Without --no-escalate: frontier escalates & repairs the cue -> exit 0
    out_esc = tmp_path / "with_escalate"
    code_esc = run_cli(
        [
            "run",
            str(srt_in),
            "-c",
            str(cfg_path),
            "-b",
            str(binding),
            "-o",
            str(out_esc),
            "--no-resume",
        ]
    )
    capsys.readouterr()
    assert code_esc == int(ExitCode.OK)
    assert frontier_good.preflight_calls == 1
    assert frontier_good.batch_calls == 1
    assert "星野光在这里。" in (out_esc / "escalate.zh-Hans.srt").read_text("utf-8")
    esc_report = RunReport.model_validate_json(
        (out_esc / "escalate.report.json").read_text("utf-8")
    )
    assert esc_report.escalated_batches == 1
    assert esc_report.escalated_cues == 1
    assert esc_report.flagged_cues_count == 0


def test_e2e_folder_batch_reuses_single_asr_engine_instance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Folder batches must reuse one lazily-created AsrEngine across tracks (no reload/deadlock)."""
    import kotosub.pipeline as pipeline_mod

    album = tmp_path / "album"
    album.mkdir()
    long_a = album / ("01.「" + ("おはよう" * 18) + "」.wav")
    long_b = album / ("02.「" + ("おやすみ" * 18) + "」.wav")
    long_a.write_bytes(b"wav-track-a")
    long_b.write_bytes(b"wav-track-b")

    cfg_path = _write_base_config(tmp_path)
    runner = E2eCommandRunner(width=None, height=None, audio_channels=1)
    sep = E2eSeparator()
    created_engines: list[E2eAsrEngine] = []

    def fake_create_asr_engine(_cfg: object) -> E2eAsrEngine:
        eng = E2eAsrEngine(
            lambda _path, idx: (
                Cue(
                    cue_id=1,
                    start_ms=0,
                    end_ms=2500,
                    raw_text=f"テスト台詞{idx}。",
                    confidence=0.95,
                ),
            )
        )
        created_engines.append(eng)
        return eng

    monkeypatch.setattr(pipeline_mod, "create_asr_engine", fake_create_asr_engine)
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=None,
            local_llm=E2eLlmClient(
                lambda payload: json.dumps(
                    {
                        "translations": [
                            {"id": c["id"], "text": f"测试台词{c['id']}。"}
                            for c in payload["cues"]
                        ]
                    },
                    ensure_ascii=False,
                ),
                model="Huihui-HY-MT1.5-7B-abliterated",
            ),
        ),
    )

    out_dir = tmp_path / "batch_out"
    code = run_cli(
        [
            "run",
            str(album),
            "--mode",
            "asmr",
            "--nsfw",
            "--skip-preflight",
            "-c",
            str(cfg_path),
            "-o",
            str(out_dir),
        ]
    )
    capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert len(created_engines) == 1
    assert len(created_engines[0].transcribe_calls) == 2
    # Internal temp WAV files use short `audio.mix.wav` stem instead of repeating long title
    assert len(sep.separate_calls) == 2
    assert all(p.name == "audio.mix.wav" for p in sep.separate_calls)
    assert all(len(p.parents[1].name) <= 32 + 1 + 16 for p in sep.separate_calls)

