"""Immutable content-hashed ASR transcript disk cache (`.kotosub_cache/*.asr.json`)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from kotosub.adapters.base import AsrEngine
from kotosub.config import AsrConfig, KotosubConfig
from kotosub.models import (
    AsrError,
    BinauralMode,
    IngestError,
    MediaInfo,
    OperatingMode,
    TranscriptCache,
)

_UNSAFE_STEM_RE: Final[re.Pattern[str]] = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_SHORT_KEY_LEN: Final[int] = 16


def compute_media_hash(path: Path, *, chunk_size: int = 65536) -> str:
    """Compute a streaming SHA-256 hex digest of a media file."""
    if not path.is_file():
        raise IngestError(f"Cannot compute media hash; file not found: {path}")

    hasher = hashlib.sha256()
    try:
        with path.open("rb") as fp:
            while True:
                chunk = fp.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)
    except OSError as exc:
        raise IngestError(f"Failed to read media file for hashing ({path}): {exc}") from exc

    return hasher.hexdigest()


def compute_asr_cache_key(
    *,
    media_hash: str,
    separator_mode: str,
    asr_config: AsrConfig,
    operating_mode: OperatingMode = OperatingMode.VIDEO,
    binaural_mode: BinauralMode = BinauralMode.MONO_MIX,
    sample_rate: int = 16000,
    separator_cmd: str = "",
    whisper_audio_filter: str = "",
) -> str:
    """Compute a deterministic SHA-256 ASR cache key from media content and ASR settings."""
    effective_sep_cmd = separator_cmd.strip() if separator_mode != "none" else ""
    effective_whisper_filter = (
        whisper_audio_filter.strip() if operating_mode == OperatingMode.ASMR else ""
    )
    payload = {
        "media_hash": media_hash,
        "separator_mode": separator_mode,
        "separator_cmd": effective_sep_cmd,
        "sample_rate": sample_rate,
        "operating_mode": operating_mode.value,
        "binaural_mode": binaural_mode.value,
        "whisper_audio_filter": effective_whisper_filter,
        "asr": {
            "backend": asr_config.backend,
            "model": asr_config.model,
            "language": asr_config.language,
            "word_timestamps": asr_config.word_timestamps,
            "vad_threshold": asr_config.vad_threshold,
        },
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _sanitize_stem(stem: str) -> str:
    cleaned = _UNSAFE_STEM_RE.sub("_", stem.strip())[:64].strip(". ")
    return cleaned or "track"


class AsrCacheManager:
    """Manages reading and atomic writing of immutable `*.asr.json` transcripts."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    def cache_path_for(self, cache_key: str, *, stem: str | None = None) -> Path:
        """Return the canonical `*.asr.json` cache file path for `cache_key`."""
        short_key = cache_key[:_SHORT_KEY_LEN]
        if stem is not None and stem.strip():
            safe_stem = _sanitize_stem(stem)
            return self.cache_dir / f"{safe_stem}.{short_key}.asr.json"
        return self.cache_dir / f"{short_key}.asr.json"

    @staticmethod
    def load_file(path: Path) -> TranscriptCache:
        """Load and validate an explicit `*.asr.json` file (e.g., for `retranslate`)."""
        if not path.is_file():
            raise AsrError(f"ASR cache file not found: {path}")

        try:
            raw_json = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise AsrError(f"Failed to read ASR cache file {path}: {exc}") from exc

        try:
            return TranscriptCache.model_validate_json(raw_json)
        except (ValidationError, ValueError) as exc:
            raise AsrError(f"Invalid ASR cache schema in {path}: {exc}") from exc

    def load(self, cache_key: str) -> TranscriptCache | None:
        """Look up a cached transcript by exact `cache_key`, regardless of stem prefix."""
        if not self.cache_dir.is_dir():
            return None

        short_key = cache_key[:_SHORT_KEY_LEN]
        candidates: list[Path] = []
        direct = self.cache_path_for(cache_key)
        if direct.is_file():
            candidates.append(direct)

        for match in sorted(self.cache_dir.glob(f"*{short_key}.asr.json")):
            if match.is_file() and match != direct:
                candidates.append(match)

        for candidate in candidates:
            try:
                transcript = self.load_file(candidate)
            except AsrError:
                continue
            if transcript.cache_key == cache_key:
                return transcript

        return None

    def save(self, transcript: TranscriptCache, *, stem: str | None = None) -> Path:
        """Atomically persist `transcript` as JSON inside `cache_dir`."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_path_for(transcript.cache_key, stem=stem)
        serialized = transcript.model_dump_json(indent=2)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=".tmp_kotosub_",
                suffix=".asr.json",
                delete=False,
            ) as tmp_file:
                tmp_file.write(serialized)
                tmp_file.flush()
                tmp_path = Path(tmp_file.name)
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            raise AsrError(f"Failed to save ASR cache to {target}: {exc}") from exc
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

        return target

    def get_or_transcribe(
        self,
        *,
        media_path: Path,
        audio_path: Path,
        engine: AsrEngine,
        config: KotosubConfig,
        media_info: MediaInfo | None = None,
        force_asr: bool = False,
    ) -> tuple[TranscriptCache, bool]:
        """Return `(transcript, was_cached)`, reusing disk cache unless `force_asr=True`."""
        media_hash = compute_media_hash(media_path)
        effective_binaural = (
            config.asmr.binaural_mode
            if config.defaults.mode == OperatingMode.ASMR
            else BinauralMode.MONO_MIX
        )
        cache_key = compute_asr_cache_key(
            media_hash=media_hash,
            separator_mode=config.ingest.separator.value,
            asr_config=config.asr,
            operating_mode=config.defaults.mode,
            binaural_mode=effective_binaural,
            sample_rate=config.ingest.sample_rate,
            separator_cmd=config.ingest.separator_cmd,
            whisper_audio_filter=config.asmr.whisper_audio_filter,
        )

        if not force_asr:
            cached = self.load(cache_key)
            if cached is not None:
                return cached, True

        cues = engine.transcribe(
            audio_path,
            language=config.asr.language,
            word_timestamps=config.asr.word_timestamps,
            vad_threshold=config.asr.vad_threshold,
        )

        transcript = TranscriptCache(
            cache_key=cache_key,
            media_hash=media_hash,
            source_path=str(media_path),
            separator_mode=config.ingest.separator.value,
            asr_backend=engine.name,
            asr_model=engine.model_name,
            language=config.asr.language,
            media_info=media_info,
            cues=tuple(cues),
        )
        self.save(transcript, stem=media_path.stem)
        return transcript, False
