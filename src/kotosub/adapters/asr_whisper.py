"""Optional in-process `faster-whisper` ASR adapter with strict lazy imports.

`faster_whisper`, `numpy`, and `torch` are NEVER imported at module top-level.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import importlib.util
import math
import os
import sys
import time
import wave
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Final

from kotosub.adapters.base import HealthCheckResult
from kotosub.config import AsrConfig
from kotosub.models import AsrError, Cue, StemKind, WordTimestamp

_WAV_TARGET_SAMPLE_RATE: Final[int] = 16000
_WAV_TARGET_CHANNELS: Final[int] = 1
_WAV_TARGET_SAMPWIDTH: Final[int] = 2

# Process-wide latch once CUDA auto-detection determines CUDA runtime libs are unusable,
# preventing ctranslate2 from re-entering a corrupted CUDA state on subsequent tracks.
_CUDA_AUTO_DISABLED: bool = False
_CUDA_FALLBACK_NOTICED: bool = False
_REGISTERED_DLL_HANDLES: list[Any] = []
_NVIDIA_DLL_DIRS_REGISTERED: bool = False

WHISPER_MODEL_ALIASES: Final[dict[str, str]] = {
    "faster-whisper-large-v3-turbo": "large-v3-turbo",
    "kotoba-whisper-v2": "kotoba-tech/kotoba-whisper-v2.0-faster",
    "anime-whisper": "quantumcookie/anime-whisper-ct2",
}

# Distilled 2-decoder-layer Japanese Whisper builds (`kotoba-whisper-v2.0` / `anime-whisper`)
# ship out-of-bounds `alignment_heads` (layers 7..25) that segfault `ctranslate2` on
# `word_timestamps=True` and were fine-tuned without internal Whisper timestamp tokens.
# For these models we run Silero VAD utterance chunking + `without_timestamps=True`.
_DISTILLED_NO_TIMESTAMP_MARKERS: Final[tuple[str, ...]] = (
    "anime-whisper",
    "kotoba-whisper",
)

_VCREDIST_HINT: Final[str] = (
    "On Windows, faster-whisper (ctranslate2.dll) requires the Microsoft Visual C++ "
    "Redistributable (x64): install it with `winget install Microsoft.VCRedist.2015+.x64` "
    "(or from https://aka.ms/vs/17/release/vc_redist.x64.exe) and retry."
)

_CUDA_RUNTIME_HINT: Final[str] = (
    "CUDA runtime libraries (e.g., cublas64_12.dll / cudnn_ops64_9.dll) are missing or "
    "cannot be loaded; install the CUDA 12 / cuDNN 9 runtime libraries on PATH or run "
    "faster-whisper on CPU."
)


def resolve_whisper_model_id(model_name: str) -> str:
    """Resolve kotosub catalog shorthand ASR IDs to faster-whisper / HF CTranslate2 IDs."""
    cleaned = model_name.strip()
    if not cleaned:
        return cleaned
    return WHISPER_MODEL_ALIASES.get(cleaned.lower(), cleaned)


def is_distilled_no_timestamp_whisper(model_name: str) -> bool:
    """Return True for distilled Whisper builds that lack timestamp/alignment-head support."""
    lower = model_name.strip().lower()
    resolved_lower = resolve_whisper_model_id(model_name).lower()
    return any(
        marker in lower or marker in resolved_lower
        for marker in _DISTILLED_NO_TIMESTAMP_MARKERS
    )


def _clamp_prob(value: float) -> float:
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return min(1.0, max(0.0, value))


def _register_nvidia_pip_dll_dirs() -> None:
    """Register `nvidia/*/bin` (Windows) or `nvidia/*/lib` (Linux) from pip wheels if present.

    Python packages such as `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` install native DLLs
    under `<site-packages>/nvidia/<pkg>/bin` without adding them to `PATH` or the Windows DLL
    search order. Registering them lazily lets `ctranslate2` use CUDA without a manual system
    CUDA Toolkit installation.
    """
    global _NVIDIA_DLL_DIRS_REGISTERED
    if _NVIDIA_DLL_DIRS_REGISTERED:
        return
    _NVIDIA_DLL_DIRS_REGISTERED = True

    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return

    sub_name = "bin" if sys.platform == "win32" else "lib"
    add_dll_dir = getattr(os, "add_dll_directory", None)
    path_entries = os.environ.get("PATH", "").split(os.pathsep) if sys.platform == "win32" else []
    added_to_path = False

    for root_str in spec.submodule_search_locations:
        root = Path(root_str)
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            lib_dir = child / sub_name
            if not lib_dir.is_dir():
                continue
            lib_dir_str = str(lib_dir)
            if sys.platform == "win32":
                if callable(add_dll_dir):
                    with contextlib.suppress(OSError):
                        _REGISTERED_DLL_HANDLES.append(add_dll_dir(lib_dir_str))
                if lib_dir_str not in path_entries:
                    path_entries.insert(0, lib_dir_str)
                    added_to_path = True

    if sys.platform == "win32" and added_to_path:
        os.environ["PATH"] = os.pathsep.join(path_entries)


def _probe_missing_cuda_runtime_lib() -> str | None:
    """Return missing CUDA runtime library reason if ctranslate2 sees GPU without CUDA DLLs.

    Probes cuBLAS/cuDNN via `ctypes` BEFORE `WhisperModel(..., device="auto")` initializes
    a CUDA context, avoiding both mid-transcription `cublas64_12.dll` crashes and subsequent
    `ctranslate2` deadlocks on Windows NVIDIA systems without CUDA Toolkit DLLs.
    """
    _register_nvidia_pip_dll_dirs()
    try:
        ct2: Any = importlib.import_module("ctranslate2")
        get_count = getattr(ct2, "get_cuda_device_count", None)
        if not callable(get_count) or int(get_count()) <= 0:
            return None
    except Exception:
        return None

    if sys.platform == "win32":
        # ctranslate2 >=4 uses CUDA 12 (`cublas64_12.dll`) + cuDNN 9 (`cudnn_ops64_9.dll`);
        # older builds may use CUDA 11 (`cublas64_11.dll`) / cuDNN 8 (`cudnn_ops_infer64_8.dll`).
        def _can_load_any(names: tuple[str, ...]) -> bool:
            for lib_name in names:
                try:
                    ctypes.CDLL(lib_name)
                    return True
                except OSError:
                    continue
            return False

        if not _can_load_any(("cublas64_12.dll", "cublas64_11.dll")):
            return "cublas64_12.dll not found"
        if not _can_load_any(("cudnn_ops64_9.dll", "cudnn_ops_infer64_8.dll")):
            return "cudnn_ops64_9.dll not found"
        return None

    if sys.platform.startswith("linux"):
        for lib_name in ("libcublas.so.12", "libcublas.so.11"):
            try:
                ctypes.CDLL(lib_name)
                return None
            except OSError:
                continue
        return "libcublas.so.12 not found"

    return None


def _is_cuda_runtime_error(exc: BaseException) -> bool:
    """Return True if `exc` indicates missing/unusable CUDA/cuBLAS/cuDNN runtime libraries."""
    lower = str(exc).lower()
    return any(
        token in lower
        for token in (
            "cublas",
            "cudnn",
            "cudart",
            "libcublas",
            "libcudnn",
            "cuda failed",
            "cuda driver",
            "no kernel image",
            "cudnn_status",
            "cublas_status",
        )
    )


def _is_ctranslate2_or_dll_error(exc: BaseException) -> bool:
    """Return True if `exc` indicates a missing `ctranslate2.dll` or Windows VC++ DLL dependency."""
    if _is_cuda_runtime_error(exc):
        return False
    winerror = getattr(exc, "winerror", None)
    if winerror in (126, 127, 193, 1114):
        return True
    lower = str(exc).lower()
    return any(
        token in lower
        for token in (
            "ctranslate2",
            "dll load failed",
            ".dll",
            "vcruntime",
            "msvcp",
            "could not find module",
            "specified module could not be found",
            "specified procedure could not be found",
            "one of its dependencies",
        )
    )


def _import_faster_whisper() -> Any:
    """Lazily import `faster_whisper`, translating missing DLL / VC++ errors into `AsrError`."""
    try:
        faster_whisper_mod = importlib.import_module("faster_whisper")
    except OSError as exc:
        if _is_ctranslate2_or_dll_error(exc):
            raise AsrError(
                f"Failed to load faster-whisper native runtime ({exc}). {_VCREDIST_HINT}"
            ) from exc
        raise AsrError(f"Failed to load faster-whisper native runtime: {exc}") from exc
    except ModuleNotFoundError as exc:
        if exc.name in ("faster_whisper", None):
            raise AsrError(
                "Optional dependency 'faster-whisper' is not installed. "
                "Install it with: uv pip install 'kotosub[whisper]'"
            ) from exc
        raise AsrError(
            f"faster-whisper dependency {exc.name!r} is missing ({exc}). "
            "Reinstall with: uv pip install 'kotosub[whisper]'"
        ) from exc
    except ImportError as exc:
        if _is_ctranslate2_or_dll_error(exc):
            raise AsrError(
                f"Failed to load faster-whisper native runtime ({exc}). {_VCREDIST_HINT}"
            ) from exc
        raise AsrError(
            f"Optional dependency 'faster-whisper' could not be imported ({exc}). "
            "Install it with: uv pip install 'kotosub[whisper]'"
        ) from exc

    if not hasattr(faster_whisper_mod, "WhisperModel"):
        raise AsrError(
            "Optional dependency 'faster-whisper' is not installed or is incomplete "
            "(missing WhisperModel). Install it with: uv pip install 'kotosub[whisper]'"
        )
    return faster_whisper_mod


def _try_decode_wav_16k_mono_pcm16(audio_path: Path) -> Any | None:
    """Decode a 16 kHz mono 16-bit PCM WAV via stdlib `wave` + lazy `numpy`.

    Returning a 1-D `float32` numpy array normalized to `[-1.0, 1.0]` lets
    `faster-whisper` bypass `av.open` for standard 16 kHz mono PCM WAVs.
    Returns `None` when the file is not a matching PCM WAV or `numpy` is absent,
    falling back to passing `str(audio_path)`.
    """
    if audio_path.suffix.lower() != ".wav":
        return None

    try:
        with wave.open(str(audio_path), "rb") as wf:
            if (
                wf.getcomptype() != "NONE"
                or wf.getnchannels() != _WAV_TARGET_CHANNELS
                or wf.getsampwidth() != _WAV_TARGET_SAMPWIDTH
                or wf.getframerate() != _WAV_TARGET_SAMPLE_RATE
            ):
                return None
            raw_frames = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError, OSError):
        return None

    if len(raw_frames) % _WAV_TARGET_SAMPWIDTH != 0:
        return None

    try:
        np: Any = importlib.import_module("numpy")
    except ImportError:
        return None

    samples: Any = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32)
    samples /= 32768.0
    return samples


class WhisperAsrEngine:
    """In-process `faster-whisper` adapter implementing `AsrEngine` with lazy loading."""

    def __init__(
        self,
        config: AsrConfig | None = None,
        *,
        model: str | None = None,
        device: str = "auto",
        compute_type: str = "default",
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        base_cfg = config if config is not None else AsrConfig(
            backend="faster-whisper", model="large-v3-turbo"
        )
        self._model_name: str = model if model is not None else base_cfg.model
        self._resolved_model_name: str = resolve_whisper_model_id(self._model_name)
        self._default_vad_threshold: float | None = base_cfg.vad_threshold
        self._device: str = device
        self._compute_type: str = compute_type
        self._active_device: str = device
        self._active_compute_type: str = compute_type
        self._model_factory: Callable[..., Any] | None = model_factory
        self._model_instance: Any | None = None

    @property
    def name(self) -> str:
        return "faster-whisper"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def resolved_model_name(self) -> str:
        return self._resolved_model_name

    def _can_fallback_to_cpu(self) -> bool:
        return self._device == "auto" and self._active_device != "cpu"

    def _fallback_to_cpu(self, reason: BaseException | str) -> None:
        global _CUDA_AUTO_DISABLED, _CUDA_FALLBACK_NOTICED
        if self._model_factory is None:
            _CUDA_AUTO_DISABLED = True
        self._active_device = "cpu"
        if self._active_compute_type in (
            "default",
            "auto",
            "float16",
            "int8_float16",
            "bfloat16",
        ):
            self._active_compute_type = "int8"
        self._model_instance = None
        if self._model_factory is not None or not _CUDA_FALLBACK_NOTICED:
            if self._model_factory is None:
                _CUDA_FALLBACK_NOTICED = True
            sys.stderr.write(
                f"[kotosub] faster-whisper CUDA runtime unavailable ({reason}); "
                f"falling back to CPU ({self._active_compute_type}).\n"
            )
            sys.stderr.flush()

    def _get_model(self) -> Any:
        if self._model_instance is not None:
            return self._model_instance

        if self._model_factory is not None:
            for _attempt in range(2):
                try:
                    self._model_instance = self._model_factory(
                        self._resolved_model_name,
                        device=self._active_device,
                        compute_type=self._active_compute_type,
                    )
                    return self._model_instance
                except Exception as exc:
                    if _is_cuda_runtime_error(exc) and self._can_fallback_to_cpu():
                        self._fallback_to_cpu(exc)
                        continue
                    if _is_cuda_runtime_error(exc):
                        raise AsrError(
                            f"Failed to initialize faster-whisper CUDA runtime ({exc}). "
                            f"{_CUDA_RUNTIME_HINT}"
                        ) from exc
                    if isinstance(exc, OSError) and _is_ctranslate2_or_dll_error(exc):
                        raise AsrError(
                            f"Failed to initialize faster-whisper model factory ({exc}). "
                            f"{_VCREDIST_HINT}"
                        ) from exc
                    raise AsrError(
                        f"Failed to initialize faster-whisper model factory: {exc}"
                    ) from exc

        faster_whisper_mod = _import_faster_whisper()
        whisper_model_cls = faster_whisper_mod.WhisperModel
        _register_nvidia_pip_dll_dirs()

        if self._can_fallback_to_cpu():
            if _CUDA_AUTO_DISABLED:
                self._fallback_to_cpu("CUDA disabled after earlier fallback")
            else:
                missing_lib = _probe_missing_cuda_runtime_lib()
                if missing_lib is not None:
                    self._fallback_to_cpu(missing_lib)

        for _attempt in range(2):
            try:
                self._model_instance = whisper_model_cls(
                    self._resolved_model_name,
                    device=self._active_device,
                    compute_type=self._active_compute_type,
                )
                return self._model_instance
            except Exception as exc:
                if _is_cuda_runtime_error(exc) and self._can_fallback_to_cpu():
                    self._fallback_to_cpu(exc)
                    continue
                if _is_cuda_runtime_error(exc):
                    raise AsrError(
                        f"Failed to load faster-whisper model {self._model_name!r} on CUDA "
                        f"({exc}). {_CUDA_RUNTIME_HINT}"
                    ) from exc
                if isinstance(exc, OSError) and _is_ctranslate2_or_dll_error(exc):
                    raise AsrError(
                        f"Failed to load faster-whisper model {self._model_name!r} ({exc}). "
                        f"{_VCREDIST_HINT}"
                    ) from exc
                raise AsrError(
                    f"Failed to load faster-whisper model {self._model_name!r}: {exc}"
                ) from exc

        raise AsrError(f"Failed to load faster-whisper model {self._model_name!r}.")

    def _transcribe_distilled_vad_chunked(
        self,
        model: Any,
        audio_path: Path,
        *,
        language: str,
        vad_threshold: float | None,
    ) -> tuple[Cue, ...]:
        """Transcribe distilled no-timestamp Whisper models via Silero VAD utterance chunks."""
        audio_arr = _try_decode_wav_16k_mono_pcm16(audio_path)
        if audio_arr is None:
            faster_whisper_mod = _import_faster_whisper()
            decode_audio = faster_whisper_mod.decode_audio
            audio_arr = decode_audio(str(audio_path), sampling_rate=_WAV_TARGET_SAMPLE_RATE)

        vad_mod: Any = importlib.import_module("faster_whisper.vad")
        vad_opts = vad_mod.VadOptions(
            threshold=vad_threshold if vad_threshold is not None else 0.35,
            min_silence_duration_ms=300,
            max_speech_duration_s=8.0,
        )
        speech_chunks: list[dict[str, int]] = vad_mod.get_speech_timestamps(
            audio_arr, vad_options=vad_opts
        )
        if not speech_chunks:
            return ()

        cues: list[Cue] = []
        for chunk in speech_chunks:
            start_sample = int(chunk["start"])
            end_sample = int(chunk["end"])
            if end_sample - start_sample < 160:
                continue
            audio_slice = audio_arr[start_sample:end_sample]
            result = model.transcribe(
                audio_slice,
                language=language,
                word_timestamps=False,
                without_timestamps=True,
                condition_on_previous_text=False,
                no_repeat_ngram_size=5,
                vad_filter=False,
            )
            segments_iter: Iterable[Any] = (
                result[0] if isinstance(result, tuple) and len(result) >= 1 else result
            )

            parts: list[str] = []
            logprobs: list[float] = []
            for seg in segments_iter:
                seg_text = str(getattr(seg, "text", "")).strip()
                if seg_text:
                    parts.append(seg_text)
                avg_lp = getattr(seg, "avg_logprob", None)
                if avg_lp is not None and not isinstance(avg_lp, bool):
                    logprobs.append(float(avg_lp))

            joined = "".join(parts).strip()
            if not joined:
                continue

            start_ms = max(0, round(start_sample * 1000.0 / _WAV_TARGET_SAMPLE_RATE))
            end_ms = max(start_ms, round(end_sample * 1000.0 / _WAV_TARGET_SAMPLE_RATE))
            confidence: float | None = (
                _clamp_prob(math.exp(sum(logprobs) / len(logprobs))) if logprobs else None
            )
            cues.append(
                Cue(
                    cue_id=len(cues) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    raw_text=joined,
                    words=(),
                    confidence=confidence,
                    stem_kind=StemKind.DIALOGUE,
                )
            )
        return tuple(cues)

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "ja",
        word_timestamps: bool = True,
        vad_threshold: float | None = None,
    ) -> tuple[Cue, ...]:
        if not audio_path.is_file():
            raise AsrError(f"Audio file not found for faster-whisper ASR: {audio_path}")

        effective_vad = vad_threshold if vad_threshold is not None else self._default_vad_threshold
        use_distilled_vad = (
            self._model_factory is None
            and is_distilled_no_timestamp_whisper(self._model_name)
        )

        kwargs: dict[str, Any] = {
            "language": language,
            "word_timestamps": word_timestamps,
            "condition_on_previous_text": False,
        }
        if effective_vad is not None:
            kwargs["vad_filter"] = True
            kwargs["vad_parameters"] = {"threshold": effective_vad}

        audio_input: Any = None
        if not use_distilled_vad:
            audio_input = _try_decode_wav_16k_mono_pcm16(audio_path)
            if audio_input is None:
                audio_input = str(audio_path)

        for _attempt in range(2):
            model = self._get_model()
            try:
                if use_distilled_vad:
                    return self._transcribe_distilled_vad_chunked(
                        model,
                        audio_path,
                        language=language,
                        vad_threshold=effective_vad,
                    )

                result = model.transcribe(audio_input, **kwargs)
                segments_iter: Iterable[Any] = (
                    result[0] if isinstance(result, tuple) and len(result) >= 1 else result
                )

                cues: list[Cue] = []
                for seg in segments_iter:
                    text = str(getattr(seg, "text", "")).strip()
                    if not text:
                        continue

                    start_ms = max(0, round(float(seg.start) * 1000.0))
                    end_ms = max(start_ms, round(float(seg.end) * 1000.0))

                    words_list: list[WordTimestamp] = []
                    raw_words = getattr(seg, "words", None)
                    if raw_words:
                        for word_obj in raw_words:
                            w_text = str(getattr(word_obj, "word", ""))
                            if not w_text:
                                continue
                            w_start = max(0, round(float(word_obj.start) * 1000.0))
                            w_end = max(w_start, round(float(word_obj.end) * 1000.0))
                            raw_prob = getattr(word_obj, "probability", None)
                            w_conf = (
                                _clamp_prob(float(raw_prob))
                                if raw_prob is not None and not isinstance(raw_prob, bool)
                                else None
                            )
                            words_list.append(
                                WordTimestamp(
                                    word=w_text,
                                    start_ms=w_start,
                                    end_ms=w_end,
                                    confidence=w_conf,
                                )
                            )

                    words_tuple = tuple(words_list)
                    confidence: float | None = None
                    avg_logprob = getattr(seg, "avg_logprob", None)
                    if avg_logprob is not None and not isinstance(avg_logprob, bool):
                        confidence = _clamp_prob(math.exp(float(avg_logprob)))
                    else:
                        word_confs = [
                            w.confidence for w in words_tuple if w.confidence is not None
                        ]
                        if word_confs:
                            confidence = _clamp_prob(sum(word_confs) / len(word_confs))

                    cues.append(
                        Cue(
                            cue_id=len(cues) + 1,
                            start_ms=start_ms,
                            end_ms=end_ms,
                            raw_text=text,
                            words=words_tuple,
                            confidence=confidence,
                            stem_kind=StemKind.DIALOGUE,
                        )
                    )
                return tuple(cues)
            except AsrError:
                raise
            except Exception as exc:
                if _is_cuda_runtime_error(exc) and self._can_fallback_to_cpu():
                    self._fallback_to_cpu(exc)
                    continue
                if _is_cuda_runtime_error(exc):
                    raise AsrError(
                        f"faster-whisper CUDA runtime error for {audio_path} ({exc}). "
                        f"{_CUDA_RUNTIME_HINT}"
                    ) from exc
                if isinstance(exc, OSError) and _is_ctranslate2_or_dll_error(exc):
                    raise AsrError(
                        f"faster-whisper native runtime error for {audio_path} ({exc}). "
                        f"{_VCREDIST_HINT}"
                    ) from exc
                raise AsrError(
                    f"faster-whisper transcription failed for {audio_path}: {exc}"
                ) from exc

        raise AsrError(f"faster-whisper transcription failed for {audio_path}.")

    def health_check(self) -> HealthCheckResult:
        start = time.perf_counter()
        base_details: dict[str, str | int | float | bool] = {
            "backend": "faster-whisper",
            "model": self._model_name,
        }
        if self._resolved_model_name != self._model_name:
            base_details["resolved_model"] = self._resolved_model_name

        if self._model_factory is not None:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=True,
                latency_ms=latency_ms,
                message=(
                    f"faster-whisper engine ready (injected factory, model={self._model_name})."
                ),
                details={**base_details, "injected": True},
            )

        spec = importlib.util.find_spec("faster_whisper")
        if spec is None:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_WHISPER_NOT_INSTALLED",
                message=(
                    "Optional dependency 'faster-whisper' is not installed. "
                    "Install it with: uv pip install 'kotosub[whisper]'"
                ),
                details=base_details,
            )

        try:
            _import_faster_whisper()
        except AsrError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_WHISPER_RUNTIME",
                message=exc.message,
                details=base_details,
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        return HealthCheckResult(
            ok=True,
            latency_ms=latency_ms,
            message=f"faster-whisper package available (model={self._model_name}).",
            details=base_details,
        )
