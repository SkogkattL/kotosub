"""HTTP ASR adapter supporting OpenAI Whisper (`verbose_json`) and Qwen3-ASR endpoints.

Supports injectable `httpx.Client` or `httpx.BaseTransport` (`httpx.MockTransport`) for 100%
offline deterministic testing.
"""

from __future__ import annotations

import contextlib
import math
import os
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Final, Literal

import httpx

from kotosub.adapters.base import HealthCheckResult
from kotosub.config import AsrConfig
from kotosub.models import AsrError, Cue, StemKind, WordTimestamp

_MIME_BY_SUFFIX: Final[dict[str, str]] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}


def _clamp_prob(value: float) -> float:
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return min(1.0, max(0.0, value))


def _parse_ms_pair(item: Mapping[str, Any], *, context: str) -> tuple[int, int]:
    if "start_ms" in item and "end_ms" in item:
        try:
            start_ms = round(float(item["start_ms"]))
            end_ms = round(float(item["end_ms"]))
        except (TypeError, ValueError) as exc:
            raise AsrError(f"Malformed millisecond timestamps in ASR {context}: {exc}") from exc
    elif "start" in item and "end" in item:
        try:
            start_ms = round(float(item["start"]) * 1000.0)
            end_ms = round(float(item["end"]) * 1000.0)
        except (TypeError, ValueError) as exc:
            raise AsrError(f"Malformed second timestamps in ASR {context}: {exc}") from exc
    else:
        raise AsrError(f"Missing start/end timestamps in ASR {context}.")

    start_ms = max(0, start_ms)
    end_ms = max(start_ms, end_ms)
    return start_ms, end_ms


def _parse_word_item(raw: Any) -> WordTimestamp | None:
    if not isinstance(raw, Mapping):
        return None
    raw_word = raw.get("word") if "word" in raw else raw.get("text")
    if raw_word is None:
        return None
    word_str = str(raw_word)
    if not word_str:
        return None

    start_ms, end_ms = _parse_ms_pair(raw, context="word")

    confidence: float | None = None
    for key in ("confidence", "probability", "score"):
        val = raw.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                confidence = _clamp_prob(float(val))
            except (TypeError, ValueError):
                confidence = None
            break

    return WordTimestamp(
        word=word_str,
        start_ms=start_ms,
        end_ms=end_ms,
        confidence=confidence,
    )


def _parse_segment_confidence(
    seg: Mapping[str, Any],
    words: tuple[WordTimestamp, ...],
) -> float | None:
    raw_conf = seg.get("confidence")
    if raw_conf is not None and not isinstance(raw_conf, bool):
        try:
            return _clamp_prob(float(raw_conf))
        except (TypeError, ValueError):
            pass

    raw_logprob = seg.get("avg_logprob")
    if raw_logprob is not None and not isinstance(raw_logprob, bool):
        try:
            return _clamp_prob(math.exp(float(raw_logprob)))
        except (TypeError, ValueError, OverflowError):
            pass

    word_confs = [w.confidence for w in words if w.confidence is not None]
    if word_confs:
        return _clamp_prob(sum(word_confs) / len(word_confs))
    return None


def _parse_asr_response_payload(payload: Any) -> tuple[Cue, ...]:
    if not isinstance(payload, Mapping):
        raise AsrError("Malformed ASR JSON response: expected a JSON object.")

    raw_top_words = payload.get("words")
    top_words: list[WordTimestamp] = []
    if isinstance(raw_top_words, list):
        for entry in raw_top_words:
            parsed_word = _parse_word_item(entry)
            if parsed_word is not None:
                top_words.append(parsed_word)

    raw_segments: Any = None
    for list_key in ("segments", "cues", "utterances"):
        candidate = payload.get(list_key)
        if isinstance(candidate, list):
            raw_segments = candidate
            break

    if raw_segments is None:
        raw_text = payload.get("text")
        if isinstance(raw_text, str):
            cleaned_text = raw_text.strip()
            if not cleaned_text:
                return ()
            raw_dur = payload.get("duration")
            if raw_dur is not None and not isinstance(raw_dur, bool):
                try:
                    end_ms = max(0, round(float(raw_dur) * 1000.0))
                except (TypeError, ValueError):
                    end_ms = top_words[-1].end_ms if top_words else 0
            else:
                end_ms = top_words[-1].end_ms if top_words else 0
            start_ms = top_words[0].start_ms if top_words else 0
            end_ms = max(start_ms, end_ms)
            word_tuple = tuple(top_words)
            return (
                Cue(
                    cue_id=1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    raw_text=cleaned_text,
                    words=word_tuple,
                    confidence=_parse_segment_confidence(payload, word_tuple),
                    stem_kind=StemKind.DIALOGUE,
                ),
            )
        raise AsrError(
            "Malformed ASR JSON response: missing `segments`, `cues`, `utterances`, or `text`."
        )

    used_top_word_indices: set[int] = set()
    cues: list[Cue] = []

    for seg in raw_segments:
        if not isinstance(seg, Mapping):
            raise AsrError("Malformed ASR JSON response: segment entry must be an object.")
        start_ms, end_ms = _parse_ms_pair(seg, context="segment")
        raw_text = str(seg.get("text", "")).strip()
        if not raw_text:
            continue

        seg_words_list: list[WordTimestamp] = []
        raw_seg_words = seg.get("words")
        if isinstance(raw_seg_words, list) and raw_seg_words:
            for entry in raw_seg_words:
                parsed_word = _parse_word_item(entry)
                if parsed_word is not None:
                    seg_words_list.append(parsed_word)
        elif top_words:
            for idx, word in enumerate(top_words):
                if idx in used_top_word_indices:
                    continue
                midpoint = (word.start_ms + word.end_ms) / 2.0
                if start_ms <= midpoint <= end_ms:
                    seg_words_list.append(word)
                    used_top_word_indices.add(idx)

        word_tuple = tuple(seg_words_list)
        confidence = _parse_segment_confidence(seg, word_tuple)
        raw_speaker = seg.get("speaker_id") or seg.get("speaker")
        speaker_id = (
            str(raw_speaker).strip()
            if isinstance(raw_speaker, str) and raw_speaker.strip()
            else None
        )

        cues.append(
            Cue(
                cue_id=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                raw_text=raw_text,
                words=word_tuple,
                confidence=confidence,
                speaker_id=speaker_id,
                stem_kind=StemKind.DIALOGUE,
            )
        )

    return tuple(cues)


class HttpAsrClient:
    """OpenAI Whisper & Qwen3-ASR compatible HTTP client implementing `AsrEngine`."""

    def __init__(
        self,
        config: AsrConfig | None = None,
        *,
        endpoint: str | None = None,
        model: str | None = None,
        backend: Literal["openai-http", "qwen3-asr-http"] | None = None,
        api_key_env: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        base_cfg = config if config is not None else AsrConfig()
        resolved_backend: str = backend if backend is not None else base_cfg.backend
        if resolved_backend not in ("openai-http", "qwen3-asr-http"):
            resolved_backend = "openai-http"

        self._backend: str = resolved_backend
        self._model: str = model if model is not None else base_cfg.model
        raw_endpoint = endpoint if endpoint is not None else base_cfg.endpoint
        self._endpoint: str = raw_endpoint.rstrip("/")
        self._api_key_env: str = api_key_env if api_key_env is not None else base_cfg.api_key_env
        self._explicit_api_key: str | None = api_key
        self._timeout_s: float = timeout_s
        self._client: httpx.Client | None = client
        self._transport: httpx.BaseTransport | None = transport
        self._env: Mapping[str, str] | None = env

    @property
    def name(self) -> str:
        return self._backend

    @property
    def model_name(self) -> str:
        return self._model

    def _auth_headers(self) -> dict[str, str]:
        token = self._explicit_api_key
        if token is None and self._api_key_env.strip():
            source_env = self._env if self._env is not None else os.environ
            token = source_env.get(self._api_key_env.strip())
        if token and token.strip():
            return {"Authorization": f"Bearer {token.strip()}"}
        return {}

    @contextlib.contextmanager
    def _http_client(self) -> Iterator[httpx.Client]:
        if self._client is not None:
            yield self._client
            return
        with httpx.Client(transport=self._transport, timeout=self._timeout_s) as ephemeral:
            yield ephemeral

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "ja",
        word_timestamps: bool = True,
        vad_threshold: float | None = None,
    ) -> tuple[Cue, ...]:
        if not audio_path.is_file():
            raise AsrError(f"Audio file not found for ASR transcription: {audio_path}")

        url = f"{self._endpoint}/audio/transcriptions"
        form_data: dict[str, Any] = {
            "model": self._model,
            "language": language,
            "response_format": "verbose_json",
        }
        if word_timestamps:
            form_data["timestamp_granularities[]"] = ["segment", "word"]
        if vad_threshold is not None:
            form_data["vad_threshold"] = f"{vad_threshold:.4g}"

        mime = _MIME_BY_SUFFIX.get(audio_path.suffix.lower(), "application/octet-stream")

        try:
            audio_bytes = audio_path.read_bytes()
        except OSError as exc:
            raise AsrError(f"Failed to read audio file {audio_path}: {exc}") from exc

        try:
            with self._http_client() as client:
                response = client.post(
                    url,
                    headers=self._auth_headers(),
                    data=form_data,
                    files={"file": (audio_path.name, audio_bytes, mime)},
                )
        except httpx.TimeoutException as exc:
            raise AsrError(
                f"ASR endpoint timed out after {self._timeout_s}s ({url}): {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise AsrError(f"Failed to reach ASR endpoint ({url}): {exc}") from exc

        if not (200 <= response.status_code < 300):
            snippet = response.text[:300].strip()
            raise AsrError(
                f"ASR endpoint ({url}) returned HTTP {response.status_code}: {snippet}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise AsrError(
                f"ASR endpoint ({url}) returned non-JSON payload: {exc}"
            ) from exc

        return _parse_asr_response_payload(payload)

    def health_check(self) -> HealthCheckResult:
        start = time.perf_counter()
        url = f"{self._endpoint}/models"

        try:
            with self._http_client() as client:
                response = client.get(url, headers=self._auth_headers())
        except httpx.TimeoutException as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_ASR_TIMEOUT",
                message=f"ASR health check timed out ({url}): {exc}",
                details={
                    "backend": self._backend,
                    "endpoint": self._endpoint,
                    "model": self._model,
                },
            )
        except httpx.HTTPError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_ASR_UNREACHABLE",
                message=f"ASR endpoint unreachable ({url}): {exc}",
                details={
                    "backend": self._backend,
                    "endpoint": self._endpoint,
                    "model": self._model,
                },
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        if response.status_code in (401, 403):
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code="ERR_ASR_AUTH",
                message=f"ASR endpoint rejected credentials (HTTP {response.status_code}).",
                details={
                    "backend": self._backend,
                    "endpoint": self._endpoint,
                    "model": self._model,
                    "status_code": response.status_code,
                },
            )

        if not (200 <= response.status_code < 300):
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                error_code=f"ERR_ASR_HTTP_{response.status_code}",
                message=(
                    f"ASR health check failed with HTTP {response.status_code}: "
                    f"{response.text[:200].strip()}"
                ),
                details={
                    "backend": self._backend,
                    "endpoint": self._endpoint,
                    "model": self._model,
                    "status_code": response.status_code,
                },
            )

        model_listed = False
        try:
            data = response.json()
            if isinstance(data, Mapping) and isinstance(data.get("data"), list):
                model_ids = {
                    str(entry.get("id"))
                    for entry in data["data"]
                    if isinstance(entry, Mapping) and entry.get("id") is not None
                }
                model_listed = self._model in model_ids
        except ValueError:
            pass

        return HealthCheckResult(
            ok=True,
            latency_ms=latency_ms,
            message=f"ASR endpoint reachable ({self._endpoint}, model={self._model}).",
            details={
                "backend": self._backend,
                "endpoint": self._endpoint,
                "model": self._model,
                "model_listed": model_listed,
            },
        )
