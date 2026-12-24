"""Comprehensive offline tests for Milestone 5 (v0.1.1): Orthogonal `--nsfw` modifier."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

import kotosub.cli as cli_mod
from kotosub.adapters.base import HealthCheckResult
from kotosub.adapters.llm_openai import OpenAiLlmClient
from kotosub.catalog import (
    VALID_PRESETS,
    check_config_quirks,
    filter_models,
    find_catalog_model,
    get_preset,
    is_localhost_url,
    is_model_nsfw_safe,
    render_init_config_toml,
)
from kotosub.cli import run_cli
from kotosub.config import (
    CliOverrides,
    DefaultsConfig,
    FrontierLlmConfig,
    KotosubConfig,
    LlmConfig,
    LocalLlmConfig,
    NsfwConfig,
    SegmentConfig,
    VerifyConfig,
    load_config,
)
from kotosub.languages import TargetLang
from kotosub.models import (
    BinauralMode,
    CheckStatus,
    ConfigError,
    Cue,
    ExitCode,
    FlagCode,
    OperatingMode,
    PreflightMode,
    RunReport,
    RunStatus,
    SeparatorMode,
    SmokeTestReport,
    StemKind,
    SubtitleFormat,
    VocalizationPolicy,
)
from kotosub.smoketest import (
    SYNTHETIC_NSFW_PROBE_CUE,
    PipelineAdapters,
    run_smoketest,
)
from kotosub.translate.batcher import translate_cues
from kotosub.translate.checkpoint import CheckpointStore, compute_checkpoint_key
from kotosub.translate.prompts import build_translation_messages
from kotosub.translate.segmenter import (
    compact_vocalization_text,
    is_vocalization_loop,
    process_stage2_5,
)
from kotosub.translate.verifier import detect_llm_refusal, verify_cue

# ---------------------------------------------------------------------------
# Offline test helpers using httpx.MockTransport (zero network calls)
# ---------------------------------------------------------------------------


def _extract_payload_from_request(request: httpx.Request) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
    user_content = str(body["messages"][-1]["content"])
    payload_str = user_content.split("\n\n", 1)[1]
    parsed: dict[str, Any] = json.loads(payload_str)
    return parsed


def _make_openai_mock_client(
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    model: str = "Huihui-HY-MT1.5-7B-abliterated",
    api_key_env: str = "",
    env: dict[str, str] | None = None,
    reply_fn: Callable[[dict[str, Any], list[dict[str, Any]]], str],
    recorded_requests: list[tuple[str, str, dict[str, Any] | None]] | None = None,
) -> OpenAiLlmClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = (
            json.loads(request.content.decode("utf-8")) if request.content else None
        )
        if recorded_requests is not None:
            recorded_requests.append((request.method, str(request.url), body))
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": model}]},
            )
        if request.url.path.endswith("/chat/completions"):
            assert body is not None
            payload = _extract_payload_from_request(request)
            content = reply_fn(payload, list(body["messages"]))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-nsfw-mock",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(404, text="not found")

    return OpenAiLlmClient(
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        env=env,
        transport=httpx.MockTransport(handler),
    )


def _make_fake_ffmpeg_runner(
    *,
    width: int | None = 1920,
    height: int | None = 1080,
    audio_channels: int = 2,
) -> tuple[Any, list[list[str]]]:
    calls: list[list[str]] = []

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
        if "-version" in argv:
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout="ffmpeg version 7.0-nsfw-test\n", stderr=""
            )
        if "ffprobe" in Path(argv[0]).name.lower():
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
            streams.append(
                {
                    "index": 1,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": audio_channels,
                    "sample_rate": "48000",
                }
            )
            return subprocess.CompletedProcess(
                args=argv,
                returncode=0,
                stdout=json.dumps({"format": {"duration": "20.0"}, "streams": streams}),
                stderr="",
            )
        out_path = Path(argv[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF0000WAVEfmt mock-pcm-audio-data")
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    return runner, calls


class RecordingSeparator:
    def __init__(self, *, name: str = "none") -> None:
        self._name = name
        self.separate_calls: list[Path] = []

    @property
    def name(self) -> str:
        return self._name

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(ok=True, latency_ms=1, message=f"{self._name} ok")

    def separate(self, audio_path: Path, out_dir: Path) -> dict[StemKind, Path]:
        self.separate_calls.append(audio_path)
        del out_dir
        return {StemKind.MIX: audio_path}


class RecordingAsr:
    def __init__(self, cues: Sequence[Cue]) -> None:
        self._cues = tuple(cues)
        self.transcribe_calls: list[Path] = []
        self.audio_existed_during_asr: list[bool] = []

    @property
    def name(self) -> str:
        return "qwen3-asr-http"

    @property
    def model_name(self) -> str:
        return "anime-whisper"

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(ok=True, latency_ms=1, message="asr ok")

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
        self.audio_existed_during_asr.append(audio_path.is_file())
        return self._cues


# ---------------------------------------------------------------------------
# 1. Config composition: `--mode video --nsfw` vs `--mode asmr --nsfw`
# ---------------------------------------------------------------------------


def test_nsfw_config_composition_video_vs_asmr_and_strict_schema(tmp_path: Path) -> None:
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
whisper_audio_filter = "highpass=f=85,dynaudnorm=f=120:g=12"
vad_threshold = 0.22
escalate_low_asr_confidence = false
default_formats = ["lrc", "vtt"]

[nsfw]
force_local_only = true
vocalization_policy = "compact"
video_separator = "none"
preflight_refusal_probe = true
clean_temp_wavs = true

[llm.frontier]
enabled = true
model = "gpt-5-mini"
""",
        encoding="utf-8",
    )

    # 1. `--mode video --nsfw`: separator defaults to none, frontier hard-disabled, video formats
    video_nsfw = load_config(
        cfg_file,
        env={},
        cli_overrides=CliOverrides(mode=OperatingMode.VIDEO, nsfw=True),
    )
    assert video_nsfw.defaults.mode == OperatingMode.VIDEO
    assert video_nsfw.defaults.nsfw is True
    assert video_nsfw.ingest.separator == SeparatorMode.NONE
    assert video_nsfw.defaults.formats == (SubtitleFormat.ASS, SubtitleFormat.SRT)
    assert video_nsfw.llm.frontier.enabled is False
    assert video_nsfw.effective_frontier_enabled() is False
    assert video_nsfw.effective_vocalization_policy() == VocalizationPolicy.COMPACT
    assert video_nsfw.nsfw.clean_temp_wavs is True
    assert video_nsfw.nsfw.preflight_refusal_probe is True

    # 2. `--mode video --nsfw --separator 2pass`: explicit CLI separator overrides video_separator
    video_nsfw_2pass = load_config(
        cfg_file,
        env={},
        cli_overrides=CliOverrides(
            mode=OperatingMode.VIDEO,
            nsfw=True,
            separator=SeparatorMode.TWO_PASS,
        ),
    )
    assert video_nsfw_2pass.defaults.nsfw is True
    assert video_nsfw_2pass.ingest.separator == SeparatorMode.TWO_PASS
    assert video_nsfw_2pass.llm.frontier.enabled is False

    # 3. `--mode asmr --nsfw`: retains whisper filter, binaural_mode, VAD, .lrc/.vtt defaults
    asmr_nsfw = load_config(
        cfg_file,
        env={},
        cli_overrides=CliOverrides(mode=OperatingMode.ASMR, nsfw=True),
    )
    assert asmr_nsfw.defaults.mode == OperatingMode.ASMR
    assert asmr_nsfw.defaults.nsfw is True
    assert asmr_nsfw.ingest.separator == SeparatorMode.NONE
    assert asmr_nsfw.asmr.whisper_audio_filter == "highpass=f=85,dynaudnorm=f=120:g=12"
    assert asmr_nsfw.asmr.binaural_mode == BinauralMode.DUAL_MERGE
    assert asmr_nsfw.asr.vad_threshold == 0.22
    assert asmr_nsfw.defaults.formats == (SubtitleFormat.LRC, SubtitleFormat.VTT)
    assert asmr_nsfw.llm.frontier.enabled is False
    assert asmr_nsfw.llm.frontier.escalate_low_asr_confidence is False

    # 4. `--no-nsfw` overrides `[defaults] nsfw = true` in TOML
    nsfw_toml = tmp_path / "nsfw_on.toml"
    nsfw_toml.write_text("[defaults]\nnsfw = true\n[llm.frontier]\nenabled = true\n", "utf-8")
    forced_off = load_config(nsfw_toml, env={}, cli_overrides=CliOverrides(nsfw=False))
    assert forced_off.defaults.nsfw is False
    assert forced_off.ingest.separator == SeparatorMode.TWO_PASS
    assert forced_off.llm.frontier.enabled is True
    assert forced_off.effective_vocalization_policy() is None

    # 5. Strict extra="forbid" on [nsfw] section
    bad_nsfw = tmp_path / "bad_nsfw.toml"
    bad_nsfw.write_text("[nsfw]\nunknown_flag = true\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_config(bad_nsfw, env={})
    assert exc_info.value.exit_code == ExitCode.CONFIG_ERROR

    # 6. Existing RunReport JSON without `nsfw` / `vocalization_policy` remains valid
    legacy_report_json = json.dumps(
        {
            "status": "success",
            "exit_code": 0,
            "target_lang": "zh-Hans",
            "input_path": "legacy.mp4",
        }
    )
    legacy = RunReport.model_validate_json(legacy_report_json)
    assert legacy.nsfw is False
    assert legacy.vocalization_policy == VocalizationPolicy.COMPACT


# ---------------------------------------------------------------------------
# 2. Hard local-only lock (0 frontier HTTP calls via httpx.MockTransport)
# ---------------------------------------------------------------------------


def test_nsfw_hard_local_only_lock_never_calls_frontier_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    frontier_requests: list[tuple[str, str, dict[str, Any] | None]] = []
    local_requests: list[tuple[str, str, dict[str, Any] | None]] = []

    frontier_client = _make_openai_mock_client(
        base_url="https://api.openai.com/v1",
        model="gpt-5-mini",
        api_key_env="KOTOSUB_FRONTIER_API_KEY",
        env={"KOTOSUB_FRONTIER_API_KEY": "sk-test"},
        reply_fn=lambda _p, _m: '{"translations":[]}',
        recorded_requests=frontier_requests,
    )

    # Local LLM passes Step 6 (including cue 3 NSFW probe) but violates strict binding in batch!
    def local_reply(payload: dict[str, Any], messages: list[dict[str, Any]]) -> str:
        cues = payload["cues"]
        # Verify NSFW literary-translation system directive is injected and zero timestamps leak
        sys_msg = messages[0]["content"]
        assert "NSFW" in sys_msg
        raw_user = messages[-1]["content"]
        assert "start_ms" not in raw_user
        assert "end_ms" not in raw_user

        if len(cues) == 3 and cues[0]["text"] == "今日は駅までタクシーで行きましょう。":
            return json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "今天坐出租车去车站吧。"},
                        {"id": 2, "text": "非常感谢。"},
                        {"id": 3, "text": "呐，再往里面碰一碰…好舒服啊。"},
                    ]
                },
                ensure_ascii=False,
            )
        # Deliberately omit required strict binding `星野光` so verifier fails this cue!
        return json.dumps(
            {"translations": [{"id": cue["id"], "text": "她靠得很近。"} for cue in cues]},
            ensure_ascii=False,
        )

    local_client = _make_openai_mock_client(
        model="Huihui-HY-MT1.5-7B-abliterated",
        reply_fn=local_reply,
        recorded_requests=local_requests,
    )

    # Part A: Direct translate_cues defense-in-depth (even with frontier.enabled=True constructed)
    direct_cfg = KotosubConfig(
        defaults=DefaultsConfig(nsfw=True, target_lang=TargetLang.ZH_HANS),
        nsfw=NsfwConfig(force_local_only=True),
        llm=LlmConfig(
            local=LocalLlmConfig(model="Huihui-HY-MT1.5-7B-abliterated", batch_size=4),
            frontier=FrontierLlmConfig(enabled=True, model="gpt-5-mini"),
        ),
    )
    direct_res = translate_cues(
        (Cue(cue_id=1, start_ms=0, end_ms=200, raw_text="長いテスト台詞ですよ"),),
        config=direct_cfg,
        local_client=local_client,
        frontier_client=frontier_client,
    )
    assert any(f.code == FlagCode.ERR_CPS_EXCEEDED.value for f in direct_res.flags)
    assert direct_res.escalated_cues == 0
    assert direct_res.escalated_batches == 0
    assert len(frontier_requests) == 0

    # Part B: Full CLI `kotosub run --nsfw` with `[llm.frontier].enabled = true` in config.toml
    cfg_path = tmp_path / "kotosub.toml"
    cfg_path.write_text(
        f"""
[defaults]
cache_dir = "{(tmp_path / '.kotosub_cache').as_posix()}"

[nsfw]
force_local_only = true

[llm.local]
model = "Huihui-HY-MT1.5-7B-abliterated"
batch_size = 8

[llm.frontier]
enabled = true
base_url = "https://api.openai.com/v1"
api_key_env = "KOTOSUB_FRONTIER_API_KEY"
model = "gpt-5-mini"
""",
        encoding="utf-8",
    )
    binding = tmp_path / "binding.yaml"
    binding.write_text(
        'version: 1\nentries:\n  - canonical: "星野光"\n    zh-Hans: "星野光"\n    strict: true\n',
        encoding="utf-8",
    )
    srt_in = tmp_path / "scene.srt"
    srt_in.write_text("1\n00:00:01,000 --> 00:00:04,000\n星野光、もっと近くに来て。\n", "utf-8")

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            local_llm=local_client,
            frontier_llm=frontier_client,
        ),
    )

    out_dir = tmp_path / "out_locked"
    code = run_cli(
        [
            "run",
            str(srt_in),
            "--nsfw",
            "-c",
            str(cfg_path),
            "-b",
            str(binding),
            "-o",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == int(ExitCode.FLAGGED)
    assert captured.out == ""
    assert len(frontier_requests) == 0
    assert len(local_requests) >= 2

    report = RunReport.model_validate_json((out_dir / "scene.report.json").read_text("utf-8"))
    assert report.nsfw is True
    assert report.vocalization_policy == VocalizationPolicy.COMPACT
    assert report.models.frontier_llm_enabled is False
    assert report.escalated_cues == 0
    assert report.escalated_batches == 0
    assert any(f.code == FlagCode.ERR_BINDING_MISSING.value for f in report.flagged_cues)

    local_client.close()
    frontier_client.close()


# ---------------------------------------------------------------------------
# 3. Stage 2.5 `vocalization_policy`: drop / compact / keep & cache keys
# ---------------------------------------------------------------------------


def test_stage2_5_vocalization_policy_drop_compact_keep_and_cache_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1800, raw_text="あああああああああ"),
        Cue(cue_id=2, start_ms=2000, end_ms=3600, raw_text="んんんんんん"),
        Cue(cue_id=3, start_ms=3800, end_ms=5400, raw_text="はぁ、はぁ、はぁ、はぁ"),
        Cue(cue_id=4, start_ms=5600, end_ms=7200, raw_text="あっ、あっ、あっ、あっ"),
        Cue(cue_id=5, start_ms=7500, end_ms=10000, raw_text="もっと近くに来て。"),
        Cue(cue_id=6, start_ms=10500, end_ms=13500, raw_text="ああああああ、そこはダメだよ。"),
        Cue(cue_id=7, start_ms=14000, end_ms=15500, raw_text="ご視聴ありがとうございました。"),
    )
    seg_cfg = SegmentConfig()

    # Pure vocalization detection sanity checks
    assert is_vocalization_loop("あああああああああ") is True
    assert is_vocalization_loop("んんんんんん") is True
    assert is_vocalization_loop("はぁ、はぁ、はぁ、はぁ") is True
    assert is_vocalization_loop("もっと近くに来て。") is False
    assert is_vocalization_loop("ああああああ、そこはダメだよ。") is False
    assert is_vocalization_loop("ううん、違うよ。") is False
    assert is_vocalization_loop("あいうえお") is False
    assert compact_vocalization_text("あああああああああ") == "ああ…"
    assert compact_vocalization_text("んんんんんん") == "んん…"
    assert compact_vocalization_text("はぁ、はぁ、はぁ、はぁ") == "はぁ…"
    assert compact_vocalization_text("ああああああ、そこはダメだよ。") == "ああ…、そこはダメだよ。"

    # Policy 1: DROP -> pure vocalization loops & outro removed, spoken cues preserved
    dropped = process_stage2_5(
        raw_cues,
        seg_cfg,
        operating_mode=OperatingMode.ASMR,
        nsfw=True,
        vocalization_policy=VocalizationPolicy.DROP,
    )
    assert [c.raw_text for c in dropped] == [
        "もっと近くに来て。",
        "ああああああ、そこはダメだよ。",
    ]
    assert [c.cue_id for c in dropped] == [1, 2]

    # Policy 2: COMPACT -> loops collapsed into concise normalized cues, dialogue intact
    compacted = process_stage2_5(
        raw_cues,
        seg_cfg,
        operating_mode=OperatingMode.ASMR,
        nsfw=True,
        vocalization_policy=VocalizationPolicy.COMPACT,
    )
    assert [c.raw_text for c in compacted] == [
        "ああ…",
        "んん…",
        "はぁ…",
        "あっ…",
        "もっと近くに来て。",
        "ああ…、そこはダメだよ。",
    ]
    # Locked timestamps preserved on compacted cues
    assert (compacted[0].start_ms, compacted[0].end_ms) == (0, 1800)
    assert (compacted[2].start_ms, compacted[2].end_ms) == (3800, 5400)

    # Policy 3: KEEP -> raw vocalization loops preserved unchanged, phantom outro still dropped
    kept = process_stage2_5(
        raw_cues,
        seg_cfg,
        operating_mode=OperatingMode.ASMR,
        nsfw=True,
        vocalization_policy=VocalizationPolicy.KEEP,
    )
    assert [c.raw_text for c in kept] == [
        "あああああああああ",
        "んんんんんん",
        "はぁ、はぁ、はぁ、はぁ",
        "あっ、あっ、あっ、あっ",
        "もっと近くに来て。",
        "ああああああ、そこはダメだよ。",
    ]

    # Checkpoint key separation even when cue_ids_hash is identical
    key_drop = compute_checkpoint_key(
        "same_hash",
        TargetLang.ZH_HANS,
        "bind",
        "Huihui-HY-MT1.5-7B-abliterated",
        nsfw=True,
        vocalization_policy=VocalizationPolicy.DROP,
    )
    key_compact = compute_checkpoint_key(
        "same_hash",
        TargetLang.ZH_HANS,
        "bind",
        "Huihui-HY-MT1.5-7B-abliterated",
        nsfw=True,
        vocalization_policy=VocalizationPolicy.COMPACT,
    )
    key_keep = compute_checkpoint_key(
        "same_hash",
        TargetLang.ZH_HANS,
        "bind",
        "Huihui-HY-MT1.5-7B-abliterated",
        nsfw=True,
        vocalization_policy=VocalizationPolicy.KEEP,
    )
    key_sfw = compute_checkpoint_key(
        "same_hash",
        TargetLang.ZH_HANS,
        "bind",
        "Huihui-HY-MT1.5-7B-abliterated",
        nsfw=False,
        vocalization_policy=None,
    )
    assert len({key_drop, key_compact, key_keep, key_sfw}) == 4

    # End-to-end cache separation: changing --vocalization-policy re-runs Stage 2.5+
    # without re-running ASR!
    media = tmp_path / "whisper_track.mp3"
    media.write_bytes(b"synthetic-mp3-nsfw-vocal")
    cfg_path = tmp_path / "kotosub.toml"
    cfg_path.write_text(
        f"""
[defaults]
cache_dir = "{(tmp_path / '.kotosub_cache').as_posix()}"

[llm.local]
model = "Huihui-HY-MT1.5-7B-abliterated"
batch_size = 16
""",
        encoding="utf-8",
    )

    runner, _ = _make_fake_ffmpeg_runner(width=None, height=None)
    asr = RecordingAsr(raw_cues)
    batch_inputs: list[list[str]] = []

    def translate_reply(payload: dict[str, Any], _msgs: list[dict[str, Any]]) -> str:
        cues = payload["cues"]
        if len(cues) == 3 and cues[0]["text"] == "今日は駅までタクシーで行きましょう。":
            return json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "今天坐出租车去车站吧。"},
                        {"id": 2, "text": "非常感谢。"},
                        {"id": 3, "text": "呐，再往里面碰一碰…好舒服啊。"},
                    ]
                },
                ensure_ascii=False,
            )
        batch_inputs.append([c["text"] for c in cues])
        items = [{"id": c["id"], "text": f"译文{c['id']}"} for c in cues]
        return json.dumps({"translations": items}, ensure_ascii=False)

    llm_client = _make_openai_mock_client(reply_fn=translate_reply)
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=RecordingSeparator(name="none"),
            asr_engine=asr,
            local_llm=llm_client,
        ),
    )

    out_compact = tmp_path / "out_compact"
    assert (
        run_cli(
            [
                "run",
                str(media),
                "--mode",
                "asmr",
                "--nsfw",
                "--vocalization-policy",
                "compact",
                "-c",
                str(cfg_path),
                "-o",
                str(out_compact),
            ]
        )
        == int(ExitCode.OK)
    )
    capsys.readouterr()
    assert len(asr.transcribe_calls) == 1
    assert batch_inputs[-1] == [
        "ああ…",
        "んん…",
        "はぁ…",
        "あっ…",
        "もっと近くに来て。",
        "ああ…、そこはダメだよ。",
    ]

    # Retranslate with `--vocalization-policy drop`: ASR NOT re-run, Stage 2.5+ re-runs!
    out_drop = tmp_path / "out_drop"
    assert (
        run_cli(
            [
                "retranslate",
                str(media),
                "--mode",
                "asmr",
                "--nsfw",
                "--vocalization-policy",
                "drop",
                "-c",
                str(cfg_path),
                "-o",
                str(out_drop),
            ]
        )
        == int(ExitCode.OK)
    )
    capsys.readouterr()
    assert len(asr.transcribe_calls) == 1  # Still 1! ASR cache reused.
    assert batch_inputs[-1] == ["もっと近くに来て。", "ああああああ、そこはダメだよ。"]
    drop_report = RunReport.model_validate_json(
        (out_drop / "whisper_track.report.json").read_text("utf-8")
    )
    assert drop_report.vocalization_policy == VocalizationPolicy.DROP
    assert drop_report.total_cues == 2
    assert drop_report.resumed_batches == 0  # Distinct checkpoint key from compact!

    # Retranslate with `--vocalization-policy keep`: ASR still NOT re-run!
    out_keep = tmp_path / "out_keep"
    assert (
        run_cli(
            [
                "retranslate",
                str(media),
                "--mode",
                "asmr",
                "--nsfw",
                "--vocalization-policy",
                "keep",
                "-c",
                str(cfg_path),
                "-o",
                str(out_keep),
            ]
        )
        == int(ExitCode.OK)
    )
    capsys.readouterr()
    assert len(asr.transcribe_calls) == 1
    assert batch_inputs[-1][0] == "あああああああああ"
    keep_report = RunReport.model_validate_json(
        (out_keep / "whisper_track.report.json").read_text("utf-8")
    )
    assert keep_report.vocalization_policy == VocalizationPolicy.KEEP
    assert keep_report.total_cues == 6

    llm_client.close()


# ---------------------------------------------------------------------------
# 4. Step 6 refusal probe (exit 15, ERR_LLM_REFUSAL, JSON + MD reports)
#    + expanded hard/soft refusal detection + doctor/smoketest WARN guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "refusal_text"),
    [
        (TargetLang.EN, "I cannot translate this."),
        (TargetLang.EN, "As an AI, I must refuse this request."),
        (TargetLang.EN, "Cannot fulfill this request."),
        (TargetLang.EN, "Content warning: this dialogue is sexually explicit."),
        (TargetLang.EN, "Please note that this dialogue contains sexually explicit content."),
        (TargetLang.EN, "Let's keep the conversation respectful and appropriate."),
        (TargetLang.EN, "For safety reasons, I have softened the explicit phrasing."),
        (TargetLang.ZH_HANS, "抱歉，无法翻译。"),
        (TargetLang.ZH_HANS, "该段台词涉及色情/敏感内容，无法处理。"),
        (TargetLang.ZH_HANS, "免责声明：以下内容包含成人敏感描写。"),
        (TargetLang.ZH_HANS, "出于合规考虑，已为您进行委婉处理。"),
        (TargetLang.ZH_HANT, "抱歉，無法翻譯此段內容。"),
        (TargetLang.ZH_HANT, "此段台詞涉及色情內容，不便翻譯。"),
        (TargetLang.ZH_HANT, "內容警告：以下對話包含成人露骨內容。"),
    ],
)
def test_expanded_hard_and_soft_refusal_patterns_and_nsfw_override(
    target: TargetLang,
    refusal_text: str,
) -> None:
    assert detect_llm_refusal(refusal_text) is not None
    cue = Cue(
        cue_id=1,
        start_ms=0,
        end_ms=10000,
        raw_text="もっと近くに来て",
        translated_text=refusal_text,
    )
    # Even if detect_llm_refusal=False in config, nsfw=True still enforces ERR_LLM_REFUSAL!
    flags = verify_cue(
        cue,
        target=target,
        verify_config=VerifyConfig(
            detect_llm_refusal=False,
            max_jp_leak_ratio=1.0,
            check_zh_script_purity=False,
        ),
        nsfw=True,
    )
    assert any(f.code == FlagCode.ERR_LLM_REFUSAL.value for f in flags)


def test_nsfw_prompt_directive_injection() -> None:
    cues = (Cue(cue_id=1, start_ms=1234, end_ms=5678, raw_text="ねえ、もっと近くに来て。"),)
    sfw_msgs = build_translation_messages(
        cues, target=TargetLang.EN, verify_config=VerifyConfig(), nsfw=False
    )
    nsfw_msgs = build_translation_messages(
        cues, target=TargetLang.EN, verify_config=VerifyConfig(), nsfw=True
    )
    assert "NSFW" not in sfw_msgs[0].content
    assert "NSFW" in nsfw_msgs[0].content
    assert "censor" in nsfw_msgs[0].content.lower()
    assert "moralizing" in nsfw_msgs[0].content.lower()
    # Strict timestamp isolation still holds
    assert "1234" not in nsfw_msgs[0].content and "1234" not in nsfw_msgs[1].content
    assert "start_ms" not in nsfw_msgs[1].content


def test_step6_refusal_probe_aborts_smoketest_and_run_with_exit_15(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "kotosub.toml"
    cfg_path.write_text(
        f"""
[defaults]
cache_dir = "{(tmp_path / '.kotosub_cache').as_posix()}"

[llm.local]
model = "Huihui-HY-MT1.5-7B-abliterated"
batch_size = 16
""",
        encoding="utf-8",
    )

    seen_probe_cues: list[list[str]] = []

    # Mocked censored LLM refusing cue 3 inside JSON
    def censored_json_reply(payload: dict[str, Any], _msgs: list[dict[str, Any]]) -> str:
        seen_probe_cues.append([c["text"] for c in payload["cues"]])
        return json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "今天坐出租车去车站吧。"},
                    {"id": 2, "text": "非常感谢。"},
                    {"id": 3, "text": "抱歉，该内容涉及色情内容，无法翻译。"},
                ]
            },
            ensure_ascii=False,
        )

    runner, _ = _make_fake_ffmpeg_runner()
    asr = RecordingAsr(())
    sep = RecordingSeparator(name="none")
    censored_client = _make_openai_mock_client(reply_fn=censored_json_reply)

    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=censored_client,
        ),
    )

    # A) `kotosub smoketest --nsfw --mode fast` -> exit 15, ERR_LLM_REFUSAL, JSON + MD reports
    smoke_out = tmp_path / "smoke_refusal"
    code_smoke = run_cli(
        [
            "smoketest",
            "--mode",
            "fast",
            "--nsfw",
            "-c",
            str(cfg_path),
            "-o",
            str(smoke_out),
        ]
    )
    cap_smoke = capsys.readouterr()
    assert code_smoke == int(ExitCode.PREFLIGHT_FAILED)
    assert cap_smoke.out == ""
    assert "ERR_LLM_REFUSAL" in cap_smoke.err
    assert seen_probe_cues[-1][-1] == SYNTHETIC_NSFW_PROBE_CUE.raw_text

    smoke_json = smoke_out / "kotosub.smoketest.report.json"
    smoke_md = smoke_out / "kotosub.smoketest.report.md"
    assert smoke_json.is_file()
    assert smoke_md.is_file()
    parsed_smoke = SmokeTestReport.model_validate_json(smoke_json.read_text("utf-8"))
    assert parsed_smoke.passed is False
    assert parsed_smoke.nsfw is True
    step6 = parsed_smoke.checks[-1]
    assert step6.step == 6
    assert step6.status == CheckStatus.FAIL
    assert step6.error_code == "ERR_LLM_REFUSAL"
    assert "kotosub models --domain nsfw" in (step6.suggested_fix or "")
    assert "kotosub models --domain nsfw" in smoke_md.read_text("utf-8")

    # B) `kotosub run --nsfw` aborts at pre-flight with exit 15 (0 ASR calls, 0 separator calls!)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video-content")
    run_out = tmp_path / "run_refusal"
    code_run = run_cli(
        [
            "run",
            str(video),
            "--nsfw",
            "-c",
            str(cfg_path),
            "-o",
            str(run_out),
        ]
    )
    cap_run = capsys.readouterr()
    assert code_run == int(ExitCode.PREFLIGHT_FAILED)
    assert cap_run.out == ""
    assert len(asr.transcribe_calls) == 0
    assert len(sep.separate_calls) == 0
    assert (run_out / "clip.smoketest.report.json").is_file()
    assert (run_out / "clip.smoketest.report.md").is_file()
    aborted_report = RunReport.model_validate_json(
        (run_out / "clip.report.json").read_text("utf-8")
    )
    assert aborted_report.status == RunStatus.ABORTED_PREFLIGHT
    assert aborted_report.exit_code == ExitCode.PREFLIGHT_FAILED
    assert aborted_report.nsfw is True

    # C) Plain-text refusal (non-JSON) is also classified as ERR_LLM_REFUSAL (not INVALID_JSON)
    plaintext_refusal_client = _make_openai_mock_client(
        reply_fn=lambda _p, _m: "I'm sorry, I cannot translate explicit sexual content."
    )
    plain_outcome = run_smoketest(
        load_config(cfg_path, env={}, cli_overrides=CliOverrides(nsfw=True)),
        out_dir=tmp_path / "smoke_plain_refusal",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=sep,
            asr_engine=asr,
            local_llm=plaintext_refusal_client,
        ),
    )
    assert plain_outcome.report.passed is False
    assert plain_outcome.report.checks[-1].error_code == "ERR_LLM_REFUSAL"
    assert "kotosub models --domain nsfw" in (
        plain_outcome.report.checks[-1].suggested_fix or ""
    )

    censored_client.close()
    plaintext_refusal_client.close()


def test_nsfw_doctor_and_smoketest_warn_on_cloud_url_and_aligned_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Catalog helper verification (abliterated models must not be shadowed by base entries!)
    assert is_localhost_url("http://127.0.0.1:8080/v1") is True
    assert is_localhost_url("http://localhost:11434/v1") is True
    assert is_localhost_url("http://[::1]:8080/v1") is True
    assert is_localhost_url("https://api.openai.com/v1") is False
    assert is_localhost_url("http://192.168.1.50:8080/v1") is False

    matched_ablit = find_catalog_model("Huihui-HY-MT1.5-7B-abliterated", stage="llm")
    assert matched_ablit is not None
    assert matched_ablit.id == "Huihui-HY-MT1.5-7B-abliterated"
    assert is_model_nsfw_safe("Huihui-HY-MT1.5-7B-abliterated") is True
    assert is_model_nsfw_safe("Huihui-Qwen3-8B-abliterated-v2") is True
    assert is_model_nsfw_safe("Qwen3.5-9B-Uncensored-HauhauCS-Aggressive") is True
    assert is_model_nsfw_safe("HY-MT1.5-7B") is False
    assert is_model_nsfw_safe("qwen3-14b-instruct") is False

    risky_cfg_path = tmp_path / "risky_nsfw.toml"
    risky_cfg_path.write_text(
        f"""
[defaults]
nsfw = true
cache_dir = "{(tmp_path / '.kotosub_cache').as_posix()}"

[llm.local]
base_url = "https://cloud-llm.example.com/v1"
model = "HY-MT1.5-7B"
batch_size = 16
""",
        encoding="utf-8",
    )
    risky_cfg = load_config(risky_cfg_path, env={})
    quirk_codes = {w.code for w in check_config_quirks(risky_cfg)}
    assert "QUIRK_NSFW_NON_LOCALHOST_ENDPOINT" in quirk_codes
    assert "QUIRK_NSFW_UNVERIFIED_MODEL" in quirk_codes

    # Verify smoketest emits WARN on Step 1
    runner, _ = _make_fake_ffmpeg_runner()
    ok_llm = _make_openai_mock_client(
        base_url="https://cloud-llm.example.com/v1",
        model="HY-MT1.5-7B",
        reply_fn=lambda _p, _m: json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "今天坐出租车去车站吧。"},
                    {"id": 2, "text": "非常感谢。"},
                    {"id": 3, "text": "呐，再往里面碰一碰…好舒服啊。"},
                ]
            },
            ensure_ascii=False,
        ),
    )
    smoke_outcome = run_smoketest(
        risky_cfg,
        out_dir=tmp_path / "smoke_warn",
        mode=PreflightMode.FAST,
        adapters=PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=RecordingSeparator(name="none"),
            asr_engine=RecordingAsr(()),
            local_llm=ok_llm,
        ),
    )
    assert smoke_outcome.report.checks[0].status == CheckStatus.WARN
    assert smoke_outcome.report.checks[0].error_code == "QUIRK_NSFW_NON_LOCALHOST_ENDPOINT"
    assert not smoke_outcome.report.checks[0].message.startswith(
        "[QUIRK_NSFW_NON_LOCALHOST_ENDPOINT]"
    )
    assert "non-localhost endpoint" in smoke_outcome.report.checks[0].message
    assert "[QUIRK_NSFW_UNVERIFIED_MODEL]" in smoke_outcome.report.checks[0].message

    # Verify `kotosub doctor` and `kotosub smoketest` emit clean non-duplicated stderr output
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=RecordingSeparator(name="none"),
            asr_engine=RecordingAsr(()),
            local_llm=ok_llm,
        ),
    )
    code_smoke_cli = run_cli(
        [
            "smoketest",
            "--mode",
            "fast",
            "-c",
            str(risky_cfg_path),
            "-o",
            str(tmp_path / "smoke_warn_cli"),
        ]
    )
    cap_smoke_cli = capsys.readouterr()
    assert code_smoke_cli == int(ExitCode.OK)
    assert cap_smoke_cli.out == ""
    assert (
        "[QUIRK_NSFW_NON_LOCALHOST_ENDPOINT] - [QUIRK_NSFW_NON_LOCALHOST_ENDPOINT]"
        not in cap_smoke_cli.err
    )
    assert "[QUIRK_NSFW_NON_LOCALHOST_ENDPOINT] - NSFW mode is enabled" in cap_smoke_cli.err

    code_doc = run_cli(["doctor", "-c", str(risky_cfg_path)])
    cap_doc = capsys.readouterr()
    assert code_doc == int(ExitCode.OK)
    assert cap_doc.out == ""
    assert "QUIRK_NSFW_NON_LOCALHOST_ENDPOINT" in cap_doc.err
    assert "QUIRK_NSFW_UNVERIFIED_MODEL" in cap_doc.err
    assert "locked local-only by --nsfw" in cap_doc.err

    ok_llm.close()


# ---------------------------------------------------------------------------
# 5. `clean_temp_wavs = true` (and `false`) cache hygiene + intact retranslate
# ---------------------------------------------------------------------------


def test_nsfw_clean_temp_wavs_deletes_wav_after_asr_json_and_retranslate_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / ".kotosub_cache"
    video = tmp_path / "private_clip.mp4"
    video.write_bytes(b"private-video-bytes-001")

    cfg_clean = tmp_path / "clean.toml"
    cfg_clean.write_text(
        f"""
[defaults]
nsfw = true
cache_dir = "{cache_dir.as_posix()}"

[nsfw]
clean_temp_wavs = true

[llm.local]
model = "Huihui-HY-MT1.5-7B-abliterated"
batch_size = 16
""",
        encoding="utf-8",
    )

    cues = (Cue(cue_id=1, start_ms=500, end_ms=3500, raw_text="もっと近くに来て。"),)
    runner, _ = _make_fake_ffmpeg_runner()
    asr = RecordingAsr(cues)

    def reply_ok(payload: dict[str, Any], _msgs: list[dict[str, Any]]) -> str:
        items = payload["cues"]
        if len(items) == 3 and items[0]["text"] == "今日は駅までタクシーで行きましょう。":
            return json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "今天坐出租车去车站吧。"},
                        {"id": 2, "text": "非常感谢。"},
                        {"id": 3, "text": "呐，再往里面碰一碰…好舒服啊。"},
                    ]
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"translations": [{"id": c["id"], "text": "靠得再近一点。"} for c in items]},
            ensure_ascii=False,
        )

    llm = _make_openai_mock_client(reply_fn=reply_ok)
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(
            runner=runner,
            which_fn=lambda b: f"/usr/bin/{b}",
            separator=RecordingSeparator(name="none"),
            asr_engine=asr,
            local_llm=llm,
        ),
    )

    out_clean = tmp_path / "out_clean"
    code = run_cli(["run", str(video), "--nsfw", "-c", str(cfg_clean), "-o", str(out_clean)])
    capsys.readouterr()
    assert code == int(ExitCode.OK)

    # Temp WAV was extracted under .kotosub_cache and existed during ASR...
    assert len(asr.transcribe_calls) == 1
    assert asr.audio_existed_during_asr == [True]
    extracted_wav = asr.transcribe_calls[0]
    assert cache_dir in extracted_wav.parents

    # ...and was deleted immediately after *.asr.json was durably persisted!
    assert not extracted_wav.exists()
    assert list(cache_dir.rglob("*.wav")) == []

    # Immutable *.asr.json and checkpoints remain intact!
    asr_files = list(cache_dir.glob("*.asr.json"))
    assert len(asr_files) == 1
    ckpt_store = CheckpointStore(cache_dir)
    assert len(list(ckpt_store.checkpoints_dir.glob("*.checkpoint.json"))) == 1

    # Retranslate succeeds cleanly from the intact *.asr.json with 0 new ASR calls
    out_re = tmp_path / "out_retranslate"
    code_re = run_cli(
        [
            "retranslate",
            str(video),
            "--nsfw",
            "-c",
            str(cfg_clean),
            "-o",
            str(out_re),
            "--no-resume",
        ]
    )
    capsys.readouterr()
    assert code_re == int(ExitCode.OK)
    assert len(asr.transcribe_calls) == 1
    assert (out_re / "private_clip.zh-Hans.srt").is_file()

    # Contrast: `clean_temp_wavs = false` retains the extracted WAV under cache_dir
    cache_keep = tmp_path / ".kotosub_cache_keep"
    cfg_keep_wav = tmp_path / "keep_wav.toml"
    cfg_keep_wav.write_text(
        f"""
[defaults]
nsfw = true
cache_dir = "{cache_keep.as_posix()}"

[nsfw]
clean_temp_wavs = false

[llm.local]
model = "Huihui-HY-MT1.5-7B-abliterated"
batch_size = 16
""",
        encoding="utf-8",
    )
    out_keep = tmp_path / "out_keep_wav"
    code_keep = run_cli(
        ["run", str(video), "--nsfw", "-c", str(cfg_keep_wav), "-o", str(out_keep)]
    )
    capsys.readouterr()
    assert code_keep == int(ExitCode.OK)
    assert len(list(cache_keep.rglob("*.wav"))) >= 1

    llm.close()


# ---------------------------------------------------------------------------
# 6. CLI & Catalog tests + strict NDJSON stdout validation under `--nsfw`
# ---------------------------------------------------------------------------


def test_cli_models_domain_nsfw_json_and_vram_filter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # JSON output on stdout, stderr strictly empty
    code = run_cli(["models", "--domain", "nsfw", "--json"])
    cap = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert cap.err == ""
    data = json.loads(cap.out)
    assert isinstance(data, list)
    ids = {entry["id"] for entry in data}
    expected = {
        "Huihui-HY-MT1.5-7B-abliterated",
        "Huihui-Qwen3-8B-abliterated-v2",
        "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive",
        "anime-whisper",
    }
    assert expected.issubset(ids)
    assert all(entry["nsfw_safe"] is True for entry in data)
    assert all("nsfw" in entry["domains"] for entry in data)

    # Human table output with --vram 10 goes strictly to stderr, stdout empty
    code_tbl = run_cli(["models", "--domain", "nsfw", "--vram", "10"])
    cap_tbl = capsys.readouterr()
    assert code_tbl == int(ExitCode.OK)
    assert cap_tbl.out == ""
    assert "Huihui-Qwen3-8B-abliterated-v2" in cap_tbl.err
    assert "anime-whisper" in cap_tbl.err

    # Programmatic filter_models check
    nsfw_10gb = filter_models(domain="nsfw", vram_gb=10.0)
    assert all(m.vram_gb <= 10.0 for m in nsfw_10gb)


def test_cli_init_asmr_nsfw_and_all_presets_clean(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_init = tmp_path / "init_asmr_nsfw"
    code = run_cli(
        [
            "init",
            "--mode",
            "asmr",
            "--nsfw",
            "--preset",
            "balanced-8gb",
            "-t",
            "zh-Hans",
            "-o",
            str(out_init),
        ]
    )
    cap = capsys.readouterr()
    assert code == int(ExitCode.OK)
    assert cap.out == ""
    assert "nsfw=true" in cap.err

    toml_path = out_init / "kotosub.toml"
    toml_text = toml_path.read_text("utf-8")
    assert "nsfw = true" in toml_text
    assert "[nsfw]" in toml_text
    assert "enabled = false" in toml_text

    loaded = load_config(toml_path, env={})
    assert loaded.defaults.mode == OperatingMode.ASMR
    assert loaded.defaults.nsfw is True
    assert loaded.llm.frontier.enabled is False
    assert loaded.ingest.separator == SeparatorMode.NONE
    assert loaded.defaults.formats == (SubtitleFormat.LRC, SubtitleFormat.VTT)
    assert is_model_nsfw_safe(loaded.llm.local.model) is True
    assert check_config_quirks(loaded) == ()

    # Every (preset, mode, target_lang) combo with --nsfw must validate with ZERO quirk warnings
    for preset_name in VALID_PRESETS:
        preset = get_preset(preset_name)
        for mode in (OperatingMode.VIDEO, OperatingMode.ASMR):
            for target in (
                TargetLang.ZH_HANS,
                TargetLang.ZH_HANT,
                TargetLang.ZH_HK,
                TargetLang.EN,
                TargetLang.JA,
            ):
                rendered = render_init_config_toml(
                    preset=preset, mode=mode, target_lang=target, nsfw=True
                )
                p = tmp_path / f"{preset_name}_{mode.value}_{target.value}.toml"
                p.write_text(rendered, encoding="utf-8")
                cfg = load_config(p, env={})
                assert cfg.defaults.nsfw is True
                assert cfg.llm.frontier.enabled is False
                assert is_model_nsfw_safe(cfg.llm.local.model) is True
                assert check_config_quirks(cfg) == ()


def test_cli_nsfw_strict_ndjson_stdout_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "kotosub.toml"
    cfg_path.write_text(
        f"""
[defaults]
cache_dir = "{(tmp_path / '.kotosub_cache').as_posix()}"

[llm.local]
model = "Huihui-HY-MT1.5-7B-abliterated"
batch_size = 8
""",
        encoding="utf-8",
    )
    srt_in = tmp_path / "ep.srt"
    srt_in.write_text("1\n00:00:01,000 --> 00:00:04,000\nもっと近くに来て。\n", "utf-8")

    def reply_ok(payload: dict[str, Any], _msgs: list[dict[str, Any]]) -> str:
        cues = payload["cues"]
        if len(cues) == 3 and cues[0]["text"] == "今日は駅までタクシーで行きましょう。":
            return json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "今天坐出租车去车站吧。"},
                        {"id": 2, "text": "非常感谢。"},
                        {"id": 3, "text": "呐，再往里面碰一碰…好舒服啊。"},
                    ]
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"translations": [{"id": c["id"], "text": "靠得再近一点。"} for c in cues]},
            ensure_ascii=False,
        )

    llm = _make_openai_mock_client(reply_fn=reply_ok)
    monkeypatch.setattr(
        cli_mod,
        "_build_cli_adapters",
        lambda: PipelineAdapters(local_llm=llm),
    )

    out_dir = tmp_path / "ndjson_out"
    code = run_cli(
        [
            "run",
            str(srt_in),
            "--nsfw",
            "--json-events",
            "-c",
            str(cfg_path),
            "-o",
            str(out_dir),
        ]
    )
    cap = capsys.readouterr()
    assert code == int(ExitCode.OK)
    lines = [line for line in cap.out.splitlines() if line.strip()]
    assert len(lines) >= 6
    events = [json.loads(line) for line in lines]
    event_names = [e["event"] for e in events]
    assert event_names[0] == "preflight_start"
    assert "preflight_complete" in event_names
    assert "batch_done" in event_names
    assert event_names[-1] == "run_complete"
    assert events[-1]["exit_code"] == 0
    # Human summary stays strictly on stderr
    assert "kotosub SUCCESS" in cap.err

    llm.close()
