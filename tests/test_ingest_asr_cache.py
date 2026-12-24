"""Offline deterministic tests for Stage 1-2 ingest, subtitle IO, separator, ASR, and cache."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import subprocess
import sys
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from kotosub.adapters.asr_cache import (
    AsrCacheManager,
    compute_asr_cache_key,
    compute_media_hash,
)
from kotosub.adapters.asr_http import HttpAsrClient
from kotosub.adapters.asr_whisper import (
    WhisperAsrEngine,
    is_distilled_no_timestamp_whisper,
    resolve_whisper_model_id,
)
from kotosub.adapters.base import AsrEngine, Separator
from kotosub.adapters.ffmpeg import (
    build_audio_filter_chain,
    discover_tracks,
    extract_binaural_wavs,
    extract_probe_slice,
    extract_wav,
    ffmpeg_health_check,
    merge_dual_channel_cues,
    probe_media,
    resolve_ffprobe_bin,
)
from kotosub.adapters.separator import (
    NoneSeparator,
    ThreeStemSeparator,
    TwoPassSeparator,
    _tokenize_cmd_template,
    create_separator,
)
from kotosub.adapters.subtitle_io import (
    is_subtitle_file,
    load_subtitles,
    parse_ass,
    parse_lyrics_range,
    parse_srt,
    tag_lyrics_cues,
)
from kotosub.config import AsmrConfig, AsrConfig, DefaultsConfig, IngestConfig, KotosubConfig
from kotosub.models import (
    AsrError,
    BinauralMode,
    ConfigError,
    Cue,
    IngestError,
    MediaInfo,
    OperatingMode,
    SeparatorMode,
    StemKind,
)

# ---------------------------------------------------------------------------
# Helpers for offline command / ASR mocks
# ---------------------------------------------------------------------------


class RecordingRunner:
    """Offline mock `CommandRunner` recording invoked argv lists."""

    def __init__(
        self,
        *,
        stdout: str = "",
        stderr: str = "",
        returncode: int = 0,
        raise_exc: Exception | None = None,
        on_call: Any | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self._stdout = stdout
        self._stderr = stderr
        self._returncode = returncode
        self._raise_exc = raise_exc
        self._on_call = on_call

    def __call__(
        self,
        args: Sequence[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        argv = list(args)
        self.calls.append(argv)
        if self._raise_exc is not None:
            raise self._raise_exc
        if self._on_call is not None:
            self._on_call(argv)
        return subprocess.CompletedProcess(
            args=argv,
            returncode=self._returncode,
            stdout=self._stdout,
            stderr=self._stderr,
        )


class StubAsrEngine:
    """Deterministic in-memory `AsrEngine` counting invocations."""

    def __init__(self, cues: Sequence[Cue]) -> None:
        self._cues = tuple(cues)
        self.calls: int = 0
        self.last_vad: float | None = None

    @property
    def name(self) -> str:
        return "stub-asr"

    @property
    def model_name(self) -> str:
        return "stub-v1"

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "ja",
        word_timestamps: bool = True,
        vad_threshold: float | None = None,
    ) -> tuple[Cue, ...]:
        self.calls += 1
        self.last_vad = vad_threshold
        return self._cues

    def health_check(self) -> Any:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. FFmpeg / ffprobe tests
# ---------------------------------------------------------------------------


def test_resolve_ffprobe_bin_variants() -> None:
    assert resolve_ffprobe_bin("ffmpeg") == "ffprobe"
    assert resolve_ffprobe_bin("ffmpeg.exe") == "ffprobe.exe"
    assert resolve_ffprobe_bin("/usr/local/bin/ffmpeg") == "/usr/local/bin/ffprobe"
    assert resolve_ffprobe_bin(r"C:\tools\ffmpeg\bin\ffmpeg.exe").endswith("ffprobe.exe")
    assert resolve_ffprobe_bin("custom-bin") == "ffprobe"
    assert resolve_ffprobe_bin("") == "ffprobe"


def test_probe_media_16_9_and_subtitles(tmp_path: Path) -> None:
    media = tmp_path / "ep01.mkv"
    media.write_bytes(b"fake-mkv")

    payload = {
        "format": {"duration": "1420.500"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "sample_rate": "48000",
            },
            {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "ass",
                "tags": {"language": "jpn", "title": "Japanese"},
            },
        ],
    }
    runner = RecordingRunner(stdout=json.dumps(payload))
    info = probe_media(media, runner=runner)

    assert info.path == str(media)
    assert info.duration_ms == 1_420_500
    assert info.has_video is True
    assert info.has_audio is True
    assert info.width == 1920
    assert info.height == 1080
    assert info.video_codec == "h264"
    assert info.audio_codec == "aac"
    assert info.audio_channels == 2
    assert info.audio_sample_rate == 48000
    assert info.subtitle_streams == ("#2:ass:jpn:Japanese",)
    assert runner.calls[0][0] == "ffprobe"
    assert "-show_streams" in runner.calls[0]


def test_probe_media_vertical_9_16_native_and_rotated(tmp_path: Path) -> None:
    vertical_native = tmp_path / "short.mp4"
    vertical_native.write_bytes(b"fake-mp4")
    native_payload = {
        "format": {"duration": "15.2"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "hevc",
                "width": 1080,
                "height": 1920,
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 1,
                "sample_rate": "44100",
            },
        ],
    }
    info_native = probe_media(
        vertical_native, runner=RecordingRunner(stdout=json.dumps(native_payload))
    )
    assert info_native.width == 1080
    assert info_native.height == 1920

    # Phone video stored 1920x1080 with -90 displaymatrix rotation -> effective 1080x1920
    rotated_payload = {
        "format": {"duration": "12.0"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "side_data_list": [{"rotation": -90}],
            },
        ],
    }
    info_rot = probe_media(
        vertical_native, runner=RecordingRunner(stdout=json.dumps(rotated_payload))
    )
    assert info_rot.width == 1080
    assert info_rot.height == 1920
    assert info_rot.has_audio is False


def test_probe_media_error_paths(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(IngestError, match="not found"):
        probe_media(missing, runner=RecordingRunner())

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"data")

    with pytest.raises(IngestError, match="not found"):
        probe_media(media, runner=RecordingRunner(raise_exc=FileNotFoundError("no ffprobe")))

    with pytest.raises(IngestError, match="exit 1"):
        probe_media(media, runner=RecordingRunner(returncode=1, stderr="invalid data"))

    with pytest.raises(IngestError, match="malformed JSON"):
        probe_media(media, runner=RecordingRunner(stdout="{not-json"))


def test_build_audio_filter_chain_and_extract_binaural_modes(tmp_path: Path) -> None:
    asmr_cfg = AsmrConfig()
    assert (
        build_audio_filter_chain(
            operating_mode=OperatingMode.VIDEO,
            asmr_config=asmr_cfg,
            binaural_mode=BinauralMode.MONO_MIX,
        )
        is None
    )
    assert (
        build_audio_filter_chain(
            operating_mode=OperatingMode.ASMR,
            asmr_config=asmr_cfg,
            binaural_mode=BinauralMode.MONO_MIX,
        )
        == "highpass=f=80,dynaudnorm=f=150:g=15"
    )
    assert (
        build_audio_filter_chain(
            operating_mode=OperatingMode.ASMR,
            asmr_config=asmr_cfg,
            binaural_mode=BinauralMode.LEFT,
        )
        == "pan=mono|c0=c0,highpass=f=80,dynaudnorm=f=150:g=15"
    )
    assert (
        build_audio_filter_chain(
            operating_mode=OperatingMode.VIDEO,
            asmr_config=asmr_cfg,
            binaural_mode=BinauralMode.RIGHT,
        )
        == "pan=mono|c0=c1"
    )

    media = tmp_path / "binaural.flac"
    media.write_bytes(b"fake-flac")
    out_dir = tmp_path / "wavs"

    # MONO_MIX
    runner_mix = RecordingRunner()
    res_mix = extract_binaural_wavs(
        media,
        out_dir,
        operating_mode=OperatingMode.ASMR,
        binaural_mode=BinauralMode.MONO_MIX,
        runner=runner_mix,
    )
    assert list(res_mix.keys()) == ["mix"]
    assert "-af" in runner_mix.calls[0]
    af_idx = runner_mix.calls[0].index("-af")
    assert runner_mix.calls[0][af_idx + 1] == "highpass=f=80,dynaudnorm=f=150:g=15"

    # LEFT
    runner_left = RecordingRunner()
    res_left = extract_binaural_wavs(
        media,
        out_dir,
        operating_mode=OperatingMode.ASMR,
        binaural_mode=BinauralMode.LEFT,
        runner=runner_left,
    )
    assert list(res_left.keys()) == ["left"]
    assert "pan=mono|c0=c0,highpass=f=80,dynaudnorm=f=150:g=15" in runner_left.calls[0]

    # RIGHT
    runner_right = RecordingRunner()
    res_right = extract_binaural_wavs(
        media,
        out_dir,
        operating_mode=OperatingMode.ASMR,
        binaural_mode=BinauralMode.RIGHT,
        runner=runner_right,
    )
    assert list(res_right.keys()) == ["right"]
    assert "pan=mono|c0=c1,highpass=f=80,dynaudnorm=f=150:g=15" in runner_right.calls[0]

    # DUAL_MERGE -> extracts both left and right mono WAVs
    runner_dual = RecordingRunner()
    res_dual = extract_binaural_wavs(
        media,
        out_dir,
        operating_mode=OperatingMode.ASMR,
        binaural_mode=BinauralMode.DUAL_MERGE,
        runner=runner_dual,
    )
    assert set(res_dual.keys()) == {"left", "right"}
    assert len(runner_dual.calls) == 2
    assert any("pan=mono|c0=c0" in tok for tok in runner_dual.calls[0])
    assert any("pan=mono|c0=c1" in tok for tok in runner_dual.calls[1])


def test_extract_probe_slice_and_extract_wav_errors(tmp_path: Path) -> None:
    media = tmp_path / "ep02.mp4"
    media.write_bytes(b"fake-video")
    out_wav = tmp_path / "probe.wav"

    runner = RecordingRunner()
    produced = extract_probe_slice(media, out_wav, duration_s=3.0, runner=runner)
    assert produced == out_wav
    argv = runner.calls[0]
    assert "-t" in argv
    assert argv[argv.index("-t") + 1] == "3.000"
    assert "-af" not in argv
    assert "-ar" in argv and argv[argv.index("-ar") + 1] == "16000"
    assert "-ac" in argv and argv[argv.index("-ac") + 1] == "1"

    with pytest.raises(IngestError, match="exit 1"):
        extract_wav(media, out_wav, runner=RecordingRunner(returncode=1, stderr="decode error"))


def test_merge_dual_channel_cues_deduplicates_and_preserves_distinct() -> None:
    left_cues = (
        Cue(cue_id=1, start_ms=1000, end_ms=3000, raw_text="おやすみなさい。", confidence=0.80),
        Cue(cue_id=2, start_ms=5000, end_ms=7000, raw_text="左耳だよ。", confidence=0.92),
    )
    right_cues = (
        # Duplicate center-channel leak with higher confidence -> should win
        Cue(cue_id=1, start_ms=1050, end_ms=2950, raw_text="おやすみなさい", confidence=0.95),
        # Simultaneous different right-ear whisper -> must be kept alongside left ear
        Cue(cue_id=2, start_ms=5100, end_ms=7100, raw_text="右耳からも聞こえる？", confidence=0.88),
        # Earlier unique right cue -> should sort first
        Cue(cue_id=3, start_ms=200, end_ms=900, raw_text="聞こえる？", confidence=0.90),
    )

    merged = merge_dual_channel_cues(left_cues, right_cues)
    assert [c.cue_id for c in merged] == [1, 2, 3, 4]
    assert [c.raw_text for c in merged] == [
        "聞こえる？",
        "おやすみなさい",
        "左耳だよ。",
        "右耳からも聞こえる？",
    ]
    assert merged[1].confidence == pytest.approx(0.95)


def test_discover_tracks_natural_sort_and_exclusions(tmp_path: Path) -> None:
    album = tmp_path / "album"
    album.mkdir()
    for name in ("track10.mp3", "track2.mp3", "track1.mp3", ".hidden.mp3", "notes.txt"):
        (album / name).write_bytes(b"x")
    (album / "track1.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
    (album / "track1.report.json").write_text("{}", encoding="utf-8")
    cache_dir = album / ".kotosub_cache"
    cache_dir.mkdir()
    (cache_dir / "temp.wav").write_bytes(b"x")

    tracks = discover_tracks(album)
    assert [p.name for p in tracks] == ["track1.mp3", "track2.mp3", "track10.mp3"]

    # Single subtitle file is accepted
    single_sub = album / "track1.srt"
    assert discover_tracks(single_sub) == (single_sub,)

    # Empty directory raises IngestError
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(IngestError, match="No supported media tracks"):
        discover_tracks(empty_dir)

    # Non-existent path raises IngestError
    with pytest.raises(IngestError, match="does not exist"):
        discover_tracks(tmp_path / "missing")


def test_ffmpeg_health_check_states() -> None:
    ok_res = ffmpeg_health_check(
        "ffmpeg",
        which_fn=lambda name: f"/usr/bin/{name}",
        runner=RecordingRunner(stdout="ffmpeg version 7.0 Copyright\nbuilt with gcc"),
    )
    assert ok_res.ok is True
    assert "7.0" in ok_res.message

    missing_ffmpeg = ffmpeg_health_check("ffmpeg", which_fn=lambda _name: None)
    assert missing_ffmpeg.ok is False
    assert missing_ffmpeg.error_code == "ERR_FFMPEG_NOT_FOUND"

    missing_probe = ffmpeg_health_check(
        "ffmpeg",
        which_fn=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )
    assert missing_probe.ok is False
    assert missing_probe.error_code == "ERR_FFPROBE_NOT_FOUND"


# ---------------------------------------------------------------------------
# 2. Subtitle IO & --lyrics-range tests
# ---------------------------------------------------------------------------


def test_parse_srt_and_load_subtitles_with_bom_crlf(tmp_path: Path) -> None:
    srt_text = (
        "\ufeff1\r\n"
        "00:00:01,250 --> 00:00:03,500\r\n"
        "おはよう、光！\r\n"
        "\r\n"
        "2\r\n"
        "00:01:02.050 --> 00:01:05.000\r\n"
        "今日は学園祭だね。\r\n"
        "楽しみだな。\r\n"
    )
    srt_file = tmp_path / "ep01.srt"
    srt_file.write_bytes(srt_text.encode("utf-8"))

    assert is_subtitle_file(srt_file) is True
    assert is_subtitle_file(tmp_path / "ep01.mp4") is False

    cues = load_subtitles(srt_file)
    assert len(cues) == 2
    assert cues[0].cue_id == 1
    assert cues[0].start_ms == 1250
    assert cues[0].end_ms == 3500
    assert cues[0].raw_text == "おはよう、光！"
    assert cues[1].cue_id == 2
    assert cues[1].start_ms == 62_050
    assert cues[1].end_ms == 65_000
    assert cues[1].raw_text == "今日は学園祭だね。\n楽しみだな。"

    with pytest.raises(IngestError):
        parse_srt("1\n00:00:05,000 --> 00:00:02,000\nInverted\n")
    with pytest.raises(IngestError, match="not found"):
        load_subtitles(tmp_path / "missing.srt")
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(IngestError, match="Unsupported subtitle"):
        load_subtitles(bad_ext)


def test_parse_ass_dynamic_format_styles_and_overrides(tmp_path: Path) -> None:
    # Deliberately reorder [Events] Format columns and include ASS overrides + commas in text
    ass_text = (
        "[Script Info]\n"
        "Title: Test\n"
        "\n"
        "[Events]\n"
        "Format: Style, Name, Start, End, Text\n"
        "Comment: Dialogue,Ignored,0:00:00.00,0:00:01.00,Should be skipped\n"
        "Dialogue: Default,Hikari,0:00:01.50,0:00:04.25,{\\i1}こんにちは、{\\i0}世界！\\N元気？\n"
        "Dialogue: OP_Lyrics,,0:01:30.00,0:01:35.00,{\\an8\\fad(200,200)}青い空へ、駆けていく\n"
    )
    ass_file = tmp_path / "ep01.ass"
    ass_file.write_text(ass_text, encoding="utf-8")

    cues = load_subtitles(ass_file)
    assert len(cues) == 2
    assert cues[0].cue_id == 1
    assert cues[0].start_ms == 1500
    assert cues[0].end_ms == 4250
    assert cues[0].speaker_id == "Hikari"
    assert cues[0].stem_kind == StemKind.DIALOGUE
    assert cues[0].raw_text == "こんにちは、世界！\n元気？"

    assert cues[1].cue_id == 2
    assert cues[1].start_ms == 90_000
    assert cues[1].end_ms == 95_000
    assert cues[1].speaker_id is None
    assert cues[1].stem_kind == StemKind.LYRICS
    assert cues[1].raw_text == "青い空へ、駆けていく"

    with pytest.raises(IngestError, match="\\[Events\\]"):
        parse_ass("[Script Info]\nTitle: Missing Events\n")


def test_lyrics_range_parsing_and_tagging() -> None:
    assert parse_lyrics_range("01:30-03:00") == (90_000, 180_000)
    assert parse_lyrics_range("00:01:30.500-00:03:00.250") == (90_500, 180_250)

    for bad_spec in ("invalid", "03:00-01:30", "01:30-01:30", "01:99-02:00", "01:00-"):
        with pytest.raises(ConfigError):
            parse_lyrics_range(bad_spec)

    cues = (
        # Touches boundary at 90_000 (end_ms == 90_000) -> NOT lyrics
        Cue(cue_id=1, start_ms=85_000, end_ms=90_000, raw_text="会話1"),
        # Inside OP range -> tagged LYRICS
        Cue(cue_id=2, start_ms=91_000, end_ms=95_000, raw_text="歌詞1"),
        # Overlapping end of OP range -> tagged LYRICS
        Cue(cue_id=3, start_ms=178_000, end_ms=181_000, raw_text="歌詞2"),
        # After OP range -> stays DIALOGUE
        Cue(cue_id=4, start_ms=180_000, end_ms=185_000, raw_text="会話2"),
    )
    tagged = tag_lyrics_cues(cues, ["01:30-03:00"])
    assert [c.stem_kind for c in tagged] == [
        StemKind.DIALOGUE,
        StemKind.LYRICS,
        StemKind.LYRICS,
        StemKind.DIALOGUE,
    ]
    # Original cues remain immutable
    assert cues[1].stem_kind == StemKind.DIALOGUE


# ---------------------------------------------------------------------------
# 3. Separator adapter tests (zero heavy imports)
# ---------------------------------------------------------------------------


def test_separators_none_2pass_3stem_and_no_heavy_imports(tmp_path: Path) -> None:
    assert "audio_separator" not in sys.modules
    assert "demucs" not in sys.modules
    assert "torch" not in sys.modules

    audio = tmp_path / "mix.wav"
    audio.write_bytes(b"RIFFfake")

    # NoneSeparator
    none_sep = NoneSeparator()
    assert isinstance(none_sep, Separator)
    assert none_sep.health_check().ok is True
    assert none_sep.separate(audio, tmp_path / "out_none") == {StemKind.MIX: audio}

    # TwoPassSeparator via custom separator_cmd
    out_custom = tmp_path / "out_custom"

    def make_custom_stems(_argv: list[str]) -> None:
        out_custom.mkdir(parents=True, exist_ok=True)
        (out_custom / "mix_(Vocals).wav").write_bytes(b"v")
        (out_custom / "mix_(Instrumental).wav").write_bytes(b"m")

    custom_runner = RecordingRunner(on_call=make_custom_stems)
    custom_sep = TwoPassSeparator(
        separator_cmd="my-sep --in {input} --out {out_dir}",
        backend="custom",
        runner=custom_runner,
        which_fn=lambda name: f"/bin/{name}",
    )
    assert custom_sep.health_check().ok is True
    stems_custom = custom_sep.separate(audio, out_custom)
    assert stems_custom[StemKind.VOCALS].name == "mix_(Vocals).wav"
    assert stems_custom[StemKind.MUSIC].name == "mix_(Instrumental).wav"
    assert str(audio) in custom_runner.calls[0]
    assert str(out_custom) in custom_runner.calls[0]

    # TwoPassSeparator auto-detecting demucs when audio-separator is absent
    out_demucs = tmp_path / "out_demucs"

    def make_demucs_stems(_argv: list[str]) -> None:
        nested = out_demucs / "htdemucs" / "mix"
        nested.mkdir(parents=True, exist_ok=True)
        (nested / "vocals.wav").write_bytes(b"v")
        (nested / "no_vocals.wav").write_bytes(b"m")

    demucs_runner = RecordingRunner(on_call=make_demucs_stems)
    demucs_sep = TwoPassSeparator(
        runner=demucs_runner,
        which_fn=lambda name: "/usr/bin/demucs" if name == "demucs" else None,
    )
    assert demucs_sep.name == "2pass:demucs"
    stems_demucs = demucs_sep.separate(audio, out_demucs)
    assert stems_demucs[StemKind.VOCALS].name == "vocals.wav"
    assert stems_demucs[StemKind.MUSIC].name == "no_vocals.wav"
    assert "--two-stems=vocals" in demucs_runner.calls[0]

    # TwoPassSeparator error when vocals output missing
    with pytest.raises(IngestError, match="no vocals stem"):
        TwoPassSeparator(
            runner=RecordingRunner(),
            which_fn=lambda name: "/usr/bin/audio-separator" if name == "audio-separator" else None,
        ).separate(audio, tmp_path / "empty_out")

    # ThreeStemSeparator returning DIALOGUE, MUSIC, SFX
    out_3stem = tmp_path / "out_3stem"

    def make_3stems(_argv: list[str]) -> None:
        out_3stem.mkdir(parents=True, exist_ok=True)
        (out_3stem / "track_dialogue.wav").write_bytes(b"d")
        (out_3stem / "track_music.wav").write_bytes(b"m")
        (out_3stem / "track_sfx.wav").write_bytes(b"s")

    three_sep = ThreeStemSeparator(
        separator_cmd="sep3 {input} {out_dir}",
        runner=RecordingRunner(on_call=make_3stems),
        which_fn=lambda name: f"/bin/{name}",
    )
    assert three_sep.health_check().ok is True
    stems_3 = three_sep.separate(audio, out_3stem)
    assert set(stems_3.keys()) == {StemKind.DIALOGUE, StemKind.MUSIC, StemKind.SFX}

    # Factory mapping
    cfg_none = KotosubConfig(ingest=IngestConfig(separator=SeparatorMode.NONE))
    assert isinstance(create_separator(cfg_none), NoneSeparator)
    cfg_3 = KotosubConfig(
        ingest=IngestConfig(
            separator=SeparatorMode.THREE_STEM,
            separator_cmd="sep3 {input} {out_dir}",
        )
    )
    assert isinstance(create_separator(cfg_3), ThreeStemSeparator)


# ---------------------------------------------------------------------------
# 4. HttpAsrClient tests (httpx.MockTransport, 100% offline)
# ---------------------------------------------------------------------------


def test_http_asr_client_openai_verbose_json_and_auth(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFFdemo")

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = request.read().decode("utf-8", errors="ignore")
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "whisper-large-v3-turbo"}]})
        return httpx.Response(
            200,
            json={
                "text": "おはようございます",
                "segments": [
                    {
                        "id": 0,
                        "start": 0.5,
                        "end": 2.0,
                        "text": "おはようございます",
                        "avg_logprob": math.log(0.85),
                    }
                ],
                "words": [
                    {"word": "おはよう", "start": 0.5, "end": 1.2, "probability": 0.90},
                    {"word": "ございます", "start": 1.2, "end": 2.0, "probability": 0.80},
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    cfg = AsrConfig(
        backend="openai-http",
        model="whisper-large-v3-turbo",
        endpoint="http://asr.local:8000/v1",
        api_key_env="TEST_ASR_KEY",
    )
    client = HttpAsrClient(cfg, transport=transport, env={"TEST_ASR_KEY": "secret-token"})
    assert isinstance(client, AsrEngine)

    health = client.health_check()
    assert health.ok is True
    assert health.details["model_listed"] is True
    assert captured["auth"] == "Bearer secret-token"

    cues = client.transcribe(audio, language="ja", word_timestamps=True, vad_threshold=0.25)
    assert len(cues) == 1
    assert cues[0].cue_id == 1
    assert cues[0].start_ms == 500
    assert cues[0].end_ms == 2000
    assert cues[0].raw_text == "おはようございます"
    assert cues[0].confidence == pytest.approx(0.85, abs=1e-4)
    assert len(cues[0].words) == 2
    assert cues[0].words[0].word == "おはよう"
    assert cues[0].words[0].start_ms == 500
    assert cues[0].words[0].end_ms == 1200
    assert cues[0].words[0].confidence == pytest.approx(0.90)
    assert "timestamp_granularities[]" in captured["body"]
    assert "vad_threshold" in captured["body"]


def test_http_asr_client_qwen3_shape_and_errors(tmp_path: Path) -> None:
    audio = tmp_path / "qwen.wav"
    audio.write_bytes(b"RIFFqwen")

    def qwen_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "cues": [
                    {
                        "start_ms": 100,
                        "end_ms": 1450,
                        "text": "星野光です。",
                        "confidence": 0.94,
                        "speaker_id": "SPK_01",
                        "words": [
                            {"text": "星野光", "start_ms": 100, "end_ms": 800, "confidence": 0.96},
                            {"text": "です。", "start_ms": 800, "end_ms": 1450, "confidence": 0.92},
                        ],
                    }
                ]
            },
        )

    client = HttpAsrClient(
        AsrConfig(backend="qwen3-asr-http", model="Qwen3-ASR-1.7B", endpoint="http://127.0.0.1:8000/v1"),
        transport=httpx.MockTransport(qwen_handler),
    )
    cues = client.transcribe(audio)
    assert len(cues) == 1
    assert cues[0].speaker_id == "SPK_01"
    assert cues[0].confidence == pytest.approx(0.94)
    assert len(cues[0].words) == 2

    # HTTP 401 on health_check & HTTP 500 on transcribe
    err_client = HttpAsrClient(
        endpoint="http://127.0.0.1:8000/v1",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(401, text="Unauthorized")
            if req.url.path.endswith("/models")
            else httpx.Response(500, text="Internal Server Error")
        ),
    )
    h = err_client.health_check()
    assert h.ok is False
    assert h.error_code == "ERR_ASR_AUTH"
    with pytest.raises(AsrError, match="HTTP 500"):
        err_client.transcribe(audio)


# ---------------------------------------------------------------------------
# 5. WhisperAsrEngine tests (lazy import + mock model factory)
# ---------------------------------------------------------------------------


@dataclass
class _FakeWord:
    word: str
    start: float
    end: float
    probability: float


@dataclass
class _FakeSegment:
    start: float
    end: float
    text: str
    avg_logprob: float
    words: list[_FakeWord]


def test_whisper_engine_lazy_import_and_mock_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Module import MUST NOT import heavy ML packages
    assert "faster_whisper" not in sys.modules
    assert "torch" not in sys.modules
    assert "numpy" not in sys.modules

    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFFwav")

    captured_kwargs: dict[str, Any] = {}

    class FakeWhisperModel:
        def transcribe(self, path: Any, **kwargs: Any) -> tuple[list[_FakeSegment], dict[str, Any]]:
            captured_kwargs["path"] = path
            captured_kwargs.update(kwargs)
            return (
                [
                    _FakeSegment(
                        start=0.2,
                        end=1.8,
                        text="今日はいい天気ですね。",
                        avg_logprob=math.log(0.91),
                        words=[
                            _FakeWord("今日は", 0.2, 0.7, 0.95),
                            _FakeWord("いい天気ですね。", 0.7, 1.8, 0.88),
                        ],
                    )
                ],
                {"language": "ja"},
            )

    engine = WhisperAsrEngine(
        AsrConfig(backend="faster-whisper", model="large-v3-turbo", vad_threshold=0.3),
        model_factory=lambda _name, **_kw: FakeWhisperModel(),
    )
    assert isinstance(engine, AsrEngine)
    assert engine.health_check().ok is True

    cues = engine.transcribe(audio, language="ja", word_timestamps=True, vad_threshold=0.25)
    assert len(cues) == 1
    assert cues[0].start_ms == 200
    assert cues[0].end_ms == 1800
    assert cues[0].confidence == pytest.approx(0.91, abs=1e-4)
    assert len(cues[0].words) == 2
    assert captured_kwargs["path"] == str(audio)
    assert captured_kwargs["vad_filter"] is True
    assert captured_kwargs["vad_parameters"] == {"threshold": 0.25}

    # Missing faster_whisper triggers clear AsrError & failed health_check
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    uninstalled = WhisperAsrEngine()
    hc = uninstalled.health_check()
    assert hc.ok is False
    assert hc.error_code == "ERR_WHISPER_NOT_INSTALLED"
    with pytest.raises(AsrError, match=r"kotosub\[whisper\]"):
        uninstalled.transcribe(audio)


def _write_pcm16_wav(
    path: Path,
    samples: Sequence[int],
    *,
    channels: int = 1,
    sample_rate: int = 16000,
) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def test_whisper_engine_decodes_16k_mono_pcm16_wav_without_av_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """16 kHz mono 16-bit PCM WAVs decode via stdlib `wave` + lazy `numpy`, bypassing `av.open`."""

    class _FakeArray:
        def __init__(self, values: list[float], dtype: str) -> None:
            self.values = values
            self.dtype = dtype

        def astype(self, target_dtype: Any) -> _FakeArray:
            return _FakeArray([float(v) for v in self.values], str(target_dtype))

        def __itruediv__(self, divisor: float) -> _FakeArray:
            self.values = [v / divisor for v in self.values]
            return self

    class _FakeNumpy:
        float32 = "float32"

        @staticmethod
        def frombuffer(buf: bytes, *, dtype: str) -> _FakeArray:
            assert dtype == "<i2"
            count = len(buf) // 2
            unpacked = list(struct.unpack(f"<{count}h", buf))
            return _FakeArray([float(v) for v in unpacked], dtype)

    real_import = importlib.import_module
    numpy_available = True

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "numpy":
            if not numpy_available:
                raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
            return _FakeNumpy()
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    received_inputs: list[Any] = []

    class RecordingWhisperModel:
        def transcribe(
            self, audio: Any, **_kwargs: Any
        ) -> tuple[list[_FakeSegment], dict[str, Any]]:
            received_inputs.append(audio)
            return ([], {"language": "ja"})

    engine = WhisperAsrEngine(model_factory=lambda _name, **_kw: RecordingWhisperModel())

    # 1. Matching 16 kHz mono 16-bit WAV -> decoded float32 array passed directly (bypassing av)
    wav_16k = _write_pcm16_wav(tmp_path / "ok_16k.wav", [-32768, 0, 16384, 32767])
    engine.transcribe(wav_16k)
    first_input = received_inputs[-1]
    assert isinstance(first_input, _FakeArray)
    assert first_input.dtype == "float32"
    assert first_input.values == pytest.approx([-1.0, 0.0, 0.5, 32767 / 32768.0])

    # 2. Non-16 kHz WAV -> falls back to file path string
    wav_44k = _write_pcm16_wav(tmp_path / "hi_44k.wav", [0, 1000], sample_rate=44100)
    engine.transcribe(wav_44k)
    assert received_inputs[-1] == str(wav_44k)

    # 3. Stereo WAV -> falls back to file path string
    wav_stereo = _write_pcm16_wav(tmp_path / "stereo.wav", [0, 0, 1000, -1000], channels=2)
    engine.transcribe(wav_stereo)
    assert received_inputs[-1] == str(wav_stereo)

    # 4. Missing numpy -> falls back cleanly to file path string
    numpy_available = False
    engine.transcribe(wav_16k)
    assert received_inputs[-1] == str(wav_16k)


def test_whisper_engine_catches_ctranslate2_dll_oserror_with_vcredist_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing `ctranslate2.dll` OSError produces `AsrError` + VC++ Redistributable hint."""
    audio = tmp_path / "probe.wav"
    audio.write_bytes(b"RIFFwav")

    real_import = importlib.import_module

    def failing_import(name: str, package: str | None = None) -> Any:
        if name == "faster_whisper":
            raise FileNotFoundError(
                "Could not find module "
                "'C:\\venv\\Lib\\site-packages\\ctranslate2\\ctranslate2.dll' "
                "(or one of its dependencies)."
            )
        return real_import(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(importlib, "import_module", failing_import)

    engine = WhisperAsrEngine()

    # health_check reports ERR_WHISPER_RUNTIME with VC++ Redistributable hint
    hc = engine.health_check()
    assert hc.ok is False
    assert hc.error_code == "ERR_WHISPER_RUNTIME"
    assert "Visual C++ Redistributable" in hc.message
    assert "Microsoft.VCRedist.2015+.x64" in hc.message

    # transcribe raises AsrError (never raw OSError) with VC++ Redistributable hint
    with pytest.raises(AsrError, match=r"Visual C\+\+ Redistributable"):
        engine.transcribe(audio)


# ---------------------------------------------------------------------------
# 6. ASR Cache Manager tests
# ---------------------------------------------------------------------------


def test_asr_cache_manager_hit_miss_force_and_retranslate(tmp_path: Path) -> None:
    media = tmp_path / "episode04.mp4"
    media.write_bytes(b"deterministic-media-payload")
    audio = tmp_path / "episode04.wav"
    audio.write_bytes(b"RIFFaudio")

    cfg = KotosubConfig()
    h1 = compute_media_hash(media)
    key1 = compute_asr_cache_key(
        media_hash=h1,
        separator_mode=cfg.ingest.separator.value,
        asr_config=cfg.asr,
        operating_mode=cfg.defaults.mode,
        binaural_mode=cfg.asmr.binaural_mode,
    )
    # Changing low_confidence_threshold must NOT invalidate ASR cache key
    cfg_same_asr = cfg.model_copy(
        update={"asr": cfg.asr.model_copy(update={"low_confidence_threshold": 0.5})}
    )
    key_same = compute_asr_cache_key(
        media_hash=h1,
        separator_mode=cfg_same_asr.ingest.separator.value,
        asr_config=cfg_same_asr.asr,
        operating_mode=cfg_same_asr.defaults.mode,
        binaural_mode=cfg_same_asr.asmr.binaural_mode,
    )
    assert key1 == key_same

    # Changing ASR model invalidates cache key
    cfg_diff_model = cfg.model_copy(
        update={"asr": cfg.asr.model_copy(update={"model": "Qwen3-ASR-0.6B"})}
    )
    key_diff = compute_asr_cache_key(
        media_hash=h1,
        separator_mode=cfg_diff_model.ingest.separator.value,
        asr_config=cfg_diff_model.asr,
        operating_mode=cfg_diff_model.defaults.mode,
        binaural_mode=cfg_diff_model.asmr.binaural_mode,
    )
    assert key1 != key_diff

    sample_cues = (
        Cue(cue_id=1, start_ms=0, end_ms=1500, raw_text="テスト発話です。", confidence=0.92),
    )
    engine = StubAsrEngine(sample_cues)
    cache_mgr = AsrCacheManager(tmp_path / ".kotosub_cache")

    # 1st run: cache miss -> transcribes and persists
    t1, cached1 = cache_mgr.get_or_transcribe(
        media_path=media, audio_path=audio, engine=engine, config=cfg
    )
    assert cached1 is False
    assert engine.calls == 1
    assert t1.cues == sample_cues

    # 2nd run: cache hit -> skips ASR engine completely
    t2, cached2 = cache_mgr.get_or_transcribe(
        media_path=media, audio_path=audio, engine=engine, config=cfg
    )
    assert cached2 is True
    assert engine.calls == 1
    assert t2.cache_key == t1.cache_key
    assert t2.cues == sample_cues

    # force_asr=True: re-runs ASR engine
    t3, cached3 = cache_mgr.get_or_transcribe(
        media_path=media, audio_path=audio, engine=engine, config=cfg, force_asr=True
    )
    assert cached3 is False
    assert engine.calls == 2
    assert t3.cues == sample_cues

    # load_file for `retranslate <asr_json>`
    saved_path = cache_mgr.cache_path_for(t1.cache_key, stem=media.stem)
    loaded = cache_mgr.load_file(saved_path)
    assert loaded.cache_key == t1.cache_key

    with pytest.raises(AsrError, match="not found"):
        cache_mgr.load_file(tmp_path / "missing.asr.json")

    corrupt = tmp_path / "corrupt.asr.json"
    corrupt.write_text("{bad json", encoding="utf-8")
    with pytest.raises(AsrError, match="Invalid ASR cache schema"):
        cache_mgr.load_file(corrupt)


# ---------------------------------------------------------------------------
# 7. Bundled `probe_ja_2s.wav` validation
# ---------------------------------------------------------------------------


def test_bundled_probe_ja_2s_wav_header_and_signal() -> None:
    wav_path = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "kotosub"
        / "data"
        / "probe_ja_2s.wav"
    )
    assert wav_path.is_file()

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 32000
        raw_frames = wf.readframes(wf.getnframes())

    assert len(raw_frames) == 32000 * 2
    samples = struct.unpack("<32000h", raw_frames)
    # Confirm deterministic non-silent speech-band signal with smooth fade-in/out
    assert abs(samples[0]) == 0
    assert abs(samples[-1]) <= 10
    assert max(abs(s) for s in samples) > 1000


# ---------------------------------------------------------------------------
# 8. Adversarial audit regression tests
# ---------------------------------------------------------------------------


def test_separator_input_stem_keywords_and_shared_outdir_hygiene(tmp_path: Path) -> None:
    """[HIGH-4] Filenames containing bgm/music/sfx/fx must not misclassify vocals/dialogue."""
    shared_out = tmp_path / "shared_sep_out"
    shared_out.mkdir()

    # Pre-populate stale stems from an earlier track in the same shared out_dir
    stale_vocal = shared_out / "prev_track_(Vocals).wav"
    stale_vocal.write_bytes(b"stale-vocal")

    # Input filename contains "bgm"
    bgm_audio = tmp_path / "01_bgm_scene.wav"
    bgm_audio.write_bytes(b"RIFFbgm")

    def produce_bgm_stems(_argv: list[str]) -> None:
        (shared_out / "01_bgm_scene_(Vocals).wav").write_bytes(b"new-vocal")
        (shared_out / "01_bgm_scene_(Instrumental).wav").write_bytes(b"new-bgm")

    sep2 = TwoPassSeparator(
        separator_cmd="my-sep --in {input} --out {out_dir}",
        backend="custom",
        runner=RecordingRunner(on_call=produce_bgm_stems),
        which_fn=lambda name: f"/bin/{name}",
    )
    stems2 = sep2.separate(bgm_audio, shared_out)
    assert stems2[StemKind.VOCALS].name == "01_bgm_scene_(Vocals).wav"
    assert stems2[StemKind.MUSIC].name == "01_bgm_scene_(Instrumental).wav"

    # If a later track writes only instrumental (missing vocals), DO NOT return stale vocals!
    broken_audio = tmp_path / "02_broken.wav"
    broken_audio.write_bytes(b"RIFFbroken")

    def produce_only_music(_argv: list[str]) -> None:
        (shared_out / "02_broken_(Instrumental).wav").write_bytes(b"only-bgm")

    sep2_broken = TwoPassSeparator(
        separator_cmd="my-sep --in {input} --out {out_dir}",
        backend="custom",
        runner=RecordingRunner(on_call=produce_only_music),
        which_fn=lambda name: f"/bin/{name}",
    )
    with pytest.raises(IngestError, match="no vocals stem"):
        sep2_broken.separate(broken_audio, shared_out)

    # ThreeStemSeparator with input filename containing "music" and "sfx"
    music_drama = tmp_path / "music_drama_fx.wav"
    music_drama.write_bytes(b"RIFFdrama")
    out3 = tmp_path / "out3_drama"

    def produce_drama_3stems(_argv: list[str]) -> None:
        out3.mkdir(parents=True, exist_ok=True)
        (out3 / "music_drama_fx_dialogue.wav").write_bytes(b"d")
        (out3 / "music_drama_fx_music.wav").write_bytes(b"m")
        (out3 / "music_drama_fx_sfx.wav").write_bytes(b"s")

    sep3 = ThreeStemSeparator(
        separator_cmd="sep3 {input} {out_dir}",
        runner=RecordingRunner(on_call=produce_drama_3stems),
        which_fn=lambda name: f"/bin/{name}",
    )
    stems3 = sep3.separate(music_drama, out3)
    assert stems3[StemKind.DIALOGUE].name == "music_drama_fx_dialogue.wav"
    assert stems3[StemKind.MUSIC].name == "music_drama_fx_music.wav"
    assert stems3[StemKind.SFX].name == "music_drama_fx_sfx.wav"


def test_separator_windows_non_posix_flag_quote_stripping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[LOW-16] Balanced quotes around `=`-delimited flag values must be stripped."""
    monkeypatch.setattr("kotosub.adapters.separator.os.name", "nt")
    cmd = (
        'C:\\tools\\sep.exe --model="my model" '
        "--mode='fast mode' \"{input}\" --out=\"{out_dir}\""
    )
    tokens = _tokenize_cmd_template(cmd)
    assert tokens == [
        r"C:\tools\sep.exe",
        "--model=my model",
        "--mode=fast mode",
        "{input}",
        "--out={out_dir}",
    ]


def test_asr_cache_key_includes_sample_rate_separator_cmd_and_whisper_filter(
    tmp_path: Path,
) -> None:
    """[MEDIUM-8] Cache key hashes sample_rate, separator_cmd (when active), & ASMR filter."""
    media = tmp_path / "clip.wav"
    media.write_bytes(b"audio-bytes")
    mhash = compute_media_hash(media)
    asr_cfg = AsrConfig()

    base_video = compute_asr_cache_key(
        media_hash=mhash,
        separator_mode="2pass",
        asr_config=asr_cfg,
        operating_mode=OperatingMode.VIDEO,
        sample_rate=16000,
        separator_cmd="sep-a {input} {out_dir}",
        whisper_audio_filter="highpass=f=80",
    )
    # Different sample_rate -> different key
    diff_sr = compute_asr_cache_key(
        media_hash=mhash,
        separator_mode="2pass",
        asr_config=asr_cfg,
        operating_mode=OperatingMode.VIDEO,
        sample_rate=24000,
        separator_cmd="sep-a {input} {out_dir}",
        whisper_audio_filter="highpass=f=80",
    )
    assert base_video != diff_sr

    # Different separator_cmd when separator_mode != "none" -> different key
    diff_cmd = compute_asr_cache_key(
        media_hash=mhash,
        separator_mode="2pass",
        asr_config=asr_cfg,
        operating_mode=OperatingMode.VIDEO,
        sample_rate=16000,
        separator_cmd="sep-b {input} {out_dir}",
        whisper_audio_filter="highpass=f=80",
    )
    assert base_video != diff_cmd

    # Changing whisper_audio_filter in VIDEO mode does NOT change key
    same_video_filter = compute_asr_cache_key(
        media_hash=mhash,
        separator_mode="2pass",
        asr_config=asr_cfg,
        operating_mode=OperatingMode.VIDEO,
        sample_rate=16000,
        separator_cmd="sep-a {input} {out_dir}",
        whisper_audio_filter="highpass=f=120,dynaudnorm",
    )
    assert base_video == same_video_filter

    # Changing separator_cmd when separator_mode == "none" does NOT change key
    none_a = compute_asr_cache_key(
        media_hash=mhash,
        separator_mode="none",
        asr_config=asr_cfg,
        operating_mode=OperatingMode.ASMR,
        separator_cmd="sep-a",
        whisper_audio_filter="highpass=f=80",
    )
    none_b = compute_asr_cache_key(
        media_hash=mhash,
        separator_mode="none",
        asr_config=asr_cfg,
        operating_mode=OperatingMode.ASMR,
        separator_cmd="sep-b",
        whisper_audio_filter="highpass=f=80",
    )
    assert none_a == none_b

    # Changing whisper_audio_filter in ASMR mode DOES change key
    asmr_diff_filter = compute_asr_cache_key(
        media_hash=mhash,
        separator_mode="none",
        asr_config=asr_cfg,
        operating_mode=OperatingMode.ASMR,
        separator_cmd="",
        whisper_audio_filter="highpass=f=120",
    )
    assert none_a != asmr_diff_filter


def test_ffmpeg_video_mode_no_binaural_leak_and_mono_channel_guard(tmp_path: Path) -> None:
    """[MEDIUM-9 & LOW-19a] Video mode ignores config.asmr.binaural_mode; mono input guarded."""
    # Exact PureWindowsPath handling regardless of host platform
    assert (
        resolve_ffprobe_bin(r"C:\tools\ffmpeg\bin\ffmpeg.exe")
        == r"C:\tools\ffmpeg\bin\ffprobe.exe"
    )

    media = tmp_path / "ep01.mp4"
    media.write_bytes(b"fake-video")

    # Config in VIDEO mode with asmr.binaural_mode = LEFT must NOT leak pan=mono|c0=c0
    video_cfg_with_asmr_left = KotosubConfig(
        defaults=DefaultsConfig(mode=OperatingMode.VIDEO),
        asmr=AsmrConfig(binaural_mode=BinauralMode.LEFT),
    )
    runner_vid = RecordingRunner()
    extract_wav(media, tmp_path / "vid.wav", config=video_cfg_with_asmr_left, runner=runner_vid)
    assert "-af" not in runner_vid.calls[0]

    runner_bin_vid = RecordingRunner()
    vid_wavs = extract_binaural_wavs(
        media, tmp_path / "vid_dir", config=video_cfg_with_asmr_left, runner=runner_bin_vid
    )
    assert list(vid_wavs.keys()) == ["mix"]
    assert "-af" not in runner_bin_vid.calls[0]

    # Known 1-channel mono input: dual_merge & left degrade safely to mono mix; right raises error
    mono_info = MediaInfo(path=str(media), has_audio=True, audio_channels=1)
    runner_mono_dual = RecordingRunner()
    mono_dual = extract_binaural_wavs(
        media,
        tmp_path / "mono_dual",
        operating_mode=OperatingMode.ASMR,
        binaural_mode=BinauralMode.DUAL_MERGE,
        media_info=mono_info,
        runner=runner_mono_dual,
    )
    assert list(mono_dual.keys()) == ["mix"]
    assert len(runner_mono_dual.calls) == 1
    assert not any("c0=c1" in tok for tok in runner_mono_dual.calls[0])

    with pytest.raises(IngestError, match="1-channel mono"):
        extract_binaural_wavs(
            media,
            tmp_path / "mono_right",
            operating_mode=OperatingMode.ASMR,
            binaural_mode=BinauralMode.RIGHT,
            audio_channels=1,
            runner=RecordingRunner(),
        )

    with pytest.raises(IngestError, match="1-channel mono"):
        extract_wav(
            media,
            tmp_path / "mono_right.wav",
            binaural_mode=BinauralMode.RIGHT,
            audio_channels=1,
            runner=RecordingRunner(),
        )


def test_merge_dual_channel_cues_does_not_dedup_right_against_right() -> None:
    """[LOW-19a] Distinct right-channel cues must never be deduplicated against each other."""
    left_cues: tuple[Cue, ...] = ()
    right_cues = (
        Cue(cue_id=1, start_ms=1000, end_ms=2000, raw_text="ねえ", confidence=0.80),
        Cue(cue_id=2, start_ms=1100, end_ms=2100, raw_text="ねえ", confidence=0.90),
    )
    merged = merge_dual_channel_cues(left_cues, right_cues)
    assert len(merged) == 2
    assert [c.cue_id for c in merged] == [1, 2]


def test_ass_escaped_braces_roundtrip_empty_lines_and_lyrics_spillover() -> None:
    """[MEDIUM-12 & LOW-17] Preserve escaped braces, skip empty sign lines, avoid 10ms spillover."""
    ass_text = (
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,Signs,,0,0,0,,{\\pos(100,200)}\n"
        "Dialogue: 0,0:00:03.00,0:00:05.00,Default,Ren,0,0,0,,"
        "{\\i1}設定\\{重要\\}{\\i0}を確認\\Nしました\n"
    )
    cues = parse_ass(ass_text)
    assert len(cues) == 1
    assert cues[0].cue_id == 1
    assert cues[0].raw_text == "設定{重要}を確認\nしました"

    # 3s dialogue cue spilling only 10ms into 01:30-03:00 must NOT be tagged as LYRICS
    spillover_cues = (
        Cue(cue_id=1, start_ms=87_000, end_ms=90_010, raw_text="最後のセリフ"),
        Cue(cue_id=2, start_ms=89_000, end_ms=92_000, raw_text="OP開始歌詞"),
    )
    tagged = tag_lyrics_cues(spillover_cues, ["01:30-03:00"])
    assert tagged[0].stem_kind == StemKind.DIALOGUE
    assert tagged[1].stem_kind == StemKind.LYRICS


def test_http_asr_empty_segment_words_falls_back_to_top_level_words(tmp_path: Path) -> None:
    """[LOW-19b] Empty per-segment `words: []` must still inherit top-level `words`."""
    audio = tmp_path / "empty_seg_words.wav"
    audio.write_bytes(b"RIFFdemo")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.5,
                        "text": "こんばんは",
                        "words": [],
                    }
                ],
                "words": [
                    {"word": "こん", "start": 0.0, "end": 0.6, "probability": 0.9},
                    {"word": "ばんは", "start": 0.6, "end": 1.5, "probability": 0.95},
                ],
            },
        )

    client = HttpAsrClient(
        endpoint="http://127.0.0.1:8000/v1",
        transport=httpx.MockTransport(handler),
    )
    cues = client.transcribe(audio)
    assert len(cues) == 1
    assert [w.word for w in cues[0].words] == ["こん", "ばんは"]


def test_whisper_model_alias_resolution_and_cuda_cpu_fallback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert resolve_whisper_model_id("faster-whisper-large-v3-turbo") == "large-v3-turbo"
    assert resolve_whisper_model_id("kotoba-whisper-v2") == "kotoba-tech/kotoba-whisper-v2.0-faster"
    assert resolve_whisper_model_id("ANIME-WHISPER") == "quantumcookie/anime-whisper-ct2"
    assert resolve_whisper_model_id("large-v3-turbo") == "large-v3-turbo"

    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"RIFFwav")
    factory_calls: list[tuple[str, str, str]] = []

    class _CudaFailThenCpuModel:
        def __init__(self, device: str) -> None:
            self.device = device

        def transcribe(
            self, _audio: Any, **_kwargs: Any
        ) -> tuple[list[_FakeSegment], dict[str, Any]]:
            if self.device != "cpu":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            return (
                [
                    _FakeSegment(
                        start=0.0,
                        end=1.2,
                        text="おはよう。",
                        avg_logprob=math.log(0.9),
                        words=[_FakeWord("おはよう。", 0.0, 1.2, 0.9)],
                    )
                ],
                {"language": "ja"},
            )

    def factory(model_id: str, *, device: str, compute_type: str) -> _CudaFailThenCpuModel:
        factory_calls.append((model_id, device, compute_type))
        return _CudaFailThenCpuModel(device)

    engine = WhisperAsrEngine(
        AsrConfig(backend="faster-whisper", model="anime-whisper", vad_threshold=0.25),
        device="auto",
        compute_type="default",
        model_factory=factory,
    )
    hc = engine.health_check()
    assert hc.ok is True
    assert hc.details["resolved_model"] == "quantumcookie/anime-whisper-ct2"

    cues = engine.transcribe(audio)
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "falling back to CPU (int8)" in cap.err
    assert len(cues) == 1
    assert cues[0].raw_text == "おはよう。"
    assert factory_calls == [
        ("quantumcookie/anime-whisper-ct2", "auto", "default"),
        ("quantumcookie/anime-whisper-ct2", "cpu", "int8"),
    ]

    # Explicit device="cuda" must NOT silently fall back; raises AsrError with CUDA hint
    cuda_only = WhisperAsrEngine(
        AsrConfig(backend="faster-whisper", model="tiny"),
        device="cuda",
        model_factory=factory,
    )
    with pytest.raises(AsrError, match=r"cublas64_12\.dll|CUDA 12"):
        cuda_only.transcribe(audio)


def test_asr_cache_caps_long_unicode_stems_for_windows_max_path(tmp_path: Path) -> None:
    cache_mgr = AsrCacheManager(tmp_path / ".kotosub_cache")
    long_stem = "06.「" + ("あ" * 120) + "」"
    path = cache_mgr.cache_path_for("0123456789abcdef" * 4, stem=long_stem)
    assert len(path.name) <= 64 + 1 + 16 + len(".asr.json")


def test_distilled_whisper_detection_and_vad_chunked_decoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert is_distilled_no_timestamp_whisper("anime-whisper") is True
    assert is_distilled_no_timestamp_whisper("quantumcookie/anime-whisper-ct2") is True
    assert is_distilled_no_timestamp_whisper("kotoba-whisper-v2") is True
    assert is_distilled_no_timestamp_whisper("large-v3-turbo") is False

    wav_16k = _write_pcm16_wav(tmp_path / "asmr.wav", [0] * 32000)
    transcribe_calls: list[dict[str, Any]] = []

    class _FakeVadOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeVadMod:
        VadOptions = _FakeVadOptions

        @staticmethod
        def get_speech_timestamps(
            _audio: Any, *, vad_options: _FakeVadOptions
        ) -> list[dict[str, int]]:
            assert vad_options.kwargs["threshold"] == pytest.approx(0.25)
            return [{"start": 1600, "end": 16000}, {"start": 17600, "end": 30400}]

    class _FakeDistilledModel:
        def transcribe(
            self, audio_slice: Any, **kwargs: Any
        ) -> tuple[list[_FakeSegment], dict[str, Any]]:
            transcribe_calls.append({"len": len(audio_slice), **kwargs})
            idx = len(transcribe_calls)
            return (
                [
                    _FakeSegment(
                        start=0.0,
                        end=1.0,
                        text=f"発話{idx}",
                        avg_logprob=math.log(0.85),
                        words=[],
                    )
                ],
                {"language": "ja"},
            )

    class _FakeSliceableArray(list[float]):
        def astype(self, _dtype: Any) -> _FakeSliceableArray:
            return self

        def __itruediv__(self, divisor: float) -> _FakeSliceableArray:
            return _FakeSliceableArray([v / divisor for v in self])

    class _FakeNumpy:
        float32 = "float32"

        @staticmethod
        def frombuffer(buf: bytes, *, dtype: str) -> _FakeSliceableArray:
            assert dtype == "<i2"
            count = len(buf) // 2
            return _FakeSliceableArray([0.0] * count)

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "faster_whisper.vad":
            return _FakeVadMod()
        if name == "numpy":
            return _FakeNumpy()
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    engine = WhisperAsrEngine(
        AsrConfig(backend="faster-whisper", model="anime-whisper", vad_threshold=0.25)
    )
    cues = engine._transcribe_distilled_vad_chunked(
        _FakeDistilledModel(),
        wav_16k,
        language="ja",
        vad_threshold=0.25,
    )
    assert len(cues) == 2
    assert cues[0].start_ms == 100
    assert cues[0].end_ms == 1000
    assert cues[0].raw_text == "発話1"
    assert cues[1].start_ms == 1100
    assert cues[1].end_ms == 1900
    assert cues[1].raw_text == "発話2"
    assert all(call["word_timestamps"] is False for call in transcribe_calls)
    assert all(call["without_timestamps"] is True for call in transcribe_calls)
    assert all(call["condition_on_previous_text"] is False for call in transcribe_calls)
