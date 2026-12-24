"""OpenAI-compatible REST LLM client (local + frontier) and strict JSON response parser."""

from __future__ import annotations

import copy
import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Literal, Self

import httpx
from pydantic import ValidationError, field_validator

from kotosub.adapters.base import HealthCheckResult, LlmMessage, LlmResponse
from kotosub.config import FrontierLlmConfig, LocalLlmConfig
from kotosub.models import FrozenModel, LlmError

_THINK_TAG_RE = re.compile(
    r"</?\s*(?:think|thought)\b[^>]*>|<\|thought\|>|<\|channel>thought\b|<channel\|>",
    re.IGNORECASE,
)
_CLOSED_THINK_BLOCK_RE = re.compile(
    r"<(?P<tag>think|thought)\b[^>]*>.*?</\s*(?P=tag)\s*>"
    r"|<\|thought\|>.*?<\|thought\|>"
    r"|<\|channel>thought\b.*?<channel\|>",
    re.IGNORECASE | re.DOTALL,
)
_LEADING_THINK_BLOCK_RE = re.compile(
    r"^\s*(?:"
    r"<(?P<tag>think|thought)\b[^>]*>.*?</\s*(?P=tag)\s*>"
    r"|<\|thought\|>.*?<\|thought\|>"
    r"|<\|channel>thought\b.*?<channel\|>"
    r")\s*",
    re.IGNORECASE | re.DOTALL,
)
_CODE_FENCE_RE = re.compile(
    r"```(?:json(?=\s))?\s*(.*?)\s*```",
    re.IGNORECASE | re.DOTALL,
)
_RESPONSE_CONTAINER_KEYS: tuple[str, ...] = ("translations", "cues", "items")

TRANSLATION_JSON_SCHEMA_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "kotosub_translations",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "translations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "text": {"type": "string"},
                        },
                        "required": ["id", "text"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["translations"],
            "additionalProperties": False,
        },
    },
}


def build_translation_json_schema(expected_count: int | None = None) -> dict[str, Any]:
    """Build OpenAI/llama.cpp `response_format` schema locking `{translations: [{id, text}]}`."""
    schema = copy.deepcopy(TRANSLATION_JSON_SCHEMA_RESPONSE_FORMAT)
    if expected_count is not None and expected_count > 0:
        translations_prop = schema["json_schema"]["schema"]["properties"]["translations"]
        translations_prop["minItems"] = expected_count
        translations_prop["maxItems"] = expected_count
    return schema


def _infer_expected_cue_count(messages: Sequence[LlmMessage]) -> int | None:
    """Infer exact cue count from kotosub's serialized user payload when present."""
    if not messages:
        return None
    content = messages[-1].content
    sep_idx = content.find("\n\n{")
    if sep_idx == -1:
        return None
    try:
        decoded = json.loads(content[sep_idx + 2 :])
    except ValueError:
        return None
    if not isinstance(decoded, dict):
        return None
    cues = decoded.get("cues")
    if (
        isinstance(cues, list)
        and cues
        and all(isinstance(item, dict) and isinstance(item.get("id"), int) for item in cues)
    ):
        return len(cues)
    return None


def detect_thinking_tags(content: str) -> bool:
    """Return True if `content` contains `<think>`, `<thought>`, or Gemma 4 thought tags."""
    return _THINK_TAG_RE.search(content) is not None


class ParsedCueItem(FrozenModel):
    """Strict `{id, text}` cue item parsed from an LLM JSON response.

    Inherits from `FrozenModel` (`extra="forbid"`), rejecting hallucinated
    timestamp fields (such as `start_ms` or `end_ms`) or unknown keys.
    """

    id: int
    text: str

    @field_validator("id", mode="before")
    @classmethod
    def _validate_strict_int(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Expected integer 'id', got {type(value).__name__}.")
        return value

    @field_validator("text", mode="before")
    @classmethod
    def _validate_strict_str(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"Expected string 'text', got {type(value).__name__}.")
        return value


class ParsedBatchResponse(FrozenModel):
    """Structured result of parsing a translation batch JSON payload."""

    items: tuple[ParsedCueItem, ...] = ()
    has_thinking_tags: bool = False
    parse_error: str | None = None
    duplicate_ids: tuple[int, ...] = ()


def _strip_leading_think_blocks(text: str) -> str:
    stripped = text
    while True:
        updated = _LEADING_THINK_BLOCK_RE.sub("", stripped, count=1)
        if updated == stripped:
            return stripped.strip()
        stripped = updated


def _unwrap_markdown_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match is not None:
        return match.group(1).strip()
    return stripped


def extract_translation_json(content: str) -> ParsedBatchResponse:
    """Strictly extract `{id, text}` items from raw LLM output without raising.

    Detects `<think>` / `</think>` tag leakage, strips optional leading thinking
    blocks and markdown ```json ... ``` fences, accepts `{"translations": [...]}`,
    `{"cues": [...]}`, `{"items": [...]}`, or a bare JSON array `[...]`, validates
    strict integer `id` (rejecting booleans) and string `text`, rejects extra
    keys (e.g. hallucinated timestamps), and records duplicate IDs cleanly.
    """
    has_thinking = detect_thinking_tags(content)
    cleaned = content.strip()
    if has_thinking:
        without_leading = _strip_leading_think_blocks(cleaned)
        cleaned = without_leading
        # If there are trailing/interleaved closed think blocks outside JSON,
        # attempt parsing without them only if leading-strip alone is not JSON.
        if not cleaned or not (
            cleaned.startswith("{") or cleaned.startswith("[") or "```" in cleaned
        ):
            cleaned = _CLOSED_THINK_BLOCK_RE.sub("", content).strip()

    candidate = _unwrap_markdown_fence(cleaned)
    if not candidate:
        error_msg = (
            "LLM response contained <think> tags and no JSON payload."
            if has_thinking
            else "LLM response is empty."
        )
        return ParsedBatchResponse(
            items=(),
            has_thinking_tags=has_thinking,
            parse_error=error_msg,
        )

    try:
        decoded: Any = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return ParsedBatchResponse(
            items=(),
            has_thinking_tags=has_thinking,
            parse_error=f"Invalid JSON payload: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
        )

    raw_items: Any
    if isinstance(decoded, list):
        raw_items = decoded
    elif isinstance(decoded, dict):
        matched_key = next((key for key in _RESPONSE_CONTAINER_KEYS if key in decoded), None)
        if matched_key is None:
            expected_keys = ", ".join(repr(k) for k in _RESPONSE_CONTAINER_KEYS)
            return ParsedBatchResponse(
                items=(),
                has_thinking_tags=has_thinking,
                parse_error=f"JSON object missing expected array key ({expected_keys}).",
            )
        raw_items = decoded[matched_key]
        if not isinstance(raw_items, list):
            return ParsedBatchResponse(
                items=(),
                has_thinking_tags=has_thinking,
                parse_error=(
                    f"JSON key {matched_key!r} must be a list, got {type(raw_items).__name__}."
                ),
            )
    else:
        return ParsedBatchResponse(
            items=(),
            has_thinking_tags=has_thinking,
            parse_error=f"Expected JSON object or array, got {type(decoded).__name__}.",
        )

    parsed_items: list[ParsedCueItem] = []
    seen_ids: set[int] = set()
    duplicate_ids: list[int] = []

    for index, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, dict):
            return ParsedBatchResponse(
                items=(),
                has_thinking_tags=has_thinking,
                parse_error=(
                    f"Item at index {index} must be a JSON object, got {type(raw_item).__name__}."
                ),
            )
        try:
            item = ParsedCueItem.model_validate(raw_item)
        except ValidationError as exc:
            first_error = exc.errors()[0]
            loc = ".".join(str(part) for part in first_error.get("loc", ()))
            msg = str(first_error.get("msg", "validation error"))
            detail = f"{loc}: {msg}" if loc else msg
            return ParsedBatchResponse(
                items=(),
                has_thinking_tags=has_thinking,
                parse_error=f"Item at index {index} failed schema validation ({detail}).",
            )

        if item.id in seen_ids:
            if item.id not in duplicate_ids:
                duplicate_ids.append(item.id)
        else:
            seen_ids.add(item.id)
        parsed_items.append(item)

    return ParsedBatchResponse(
        items=tuple(parsed_items),
        has_thinking_tags=has_thinking,
        parse_error=None,
        duplicate_ids=tuple(duplicate_ids),
    )


def _deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge_dicts(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _safe_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


class OpenAiLlmClient:
    """OpenAI-compatible REST adapter implementing the `LlmClient` Protocol.

    Supports local servers (`llama-server`, Ollama `/v1`, vLLM, LM Studio) as well
    as remote frontier endpoints, with injectable `httpx.Client` or `httpx.BaseTransport`
    for 100% offline deterministic testing.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "",
        api_key: str | None = None,
        temperature: float = 0.2,
        timeout_s: float = 120.0,
        extra_body: Mapping[str, Any] | None = None,
        name: str = "openai-compatible",
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key_env = api_key_env.strip()
        self._api_key = api_key
        self._temperature = temperature
        self._timeout_s = timeout_s
        self._extra_body: dict[str, Any] = copy.deepcopy(dict(extra_body)) if extra_body else {}
        self._name = name
        self._env = env
        self._client = client
        self._transport = transport
        self._owns_client = client is None
        self._json_response_mode: Literal[
            "json_schema_bounded", "json_schema", "json_object", "none"
        ] = "json_schema_bounded"

    @classmethod
    def from_local_config(
        cls,
        cfg: LocalLlmConfig,
        *,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        env: Mapping[str, str] | None = None,
        name: str = "local-openai",
    ) -> Self:
        """Construct an `OpenAiLlmClient` from `[llm.local]` configuration."""
        return cls(
            base_url=cfg.base_url,
            model=cfg.model,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            timeout_s=cfg.timeout_s,
            extra_body=cfg.extra_body,
            name=name,
            client=client,
            transport=transport,
            env=env,
        )

    @classmethod
    def from_frontier_config(
        cls,
        cfg: FrontierLlmConfig,
        *,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        env: Mapping[str, str] | None = None,
        name: str = "frontier-openai",
    ) -> Self:
        """Construct an `OpenAiLlmClient` from `[llm.frontier]` configuration."""
        return cls(
            base_url=cfg.base_url,
            model=cfg.model,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            timeout_s=cfg.timeout_s,
            extra_body=cfg.extra_body,
            name=name,
            client=client,
            transport=transport,
            env=env,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    def _get_http_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self._timeout_s,
                transport=self._transport,
            )
        return self._client

    def close(self) -> None:
        """Close the underlying `httpx.Client` if owned by this instance."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _resolve_api_key(self) -> tuple[str | None, str | None]:
        """Return `(api_key, missing_env_var_name)`."""
        if self._api_key is not None and self._api_key.strip():
            return self._api_key.strip(), None
        if not self._api_key_env:
            return None, None
        source_env: Mapping[str, str] = os.environ if self._env is None else self._env
        value = source_env.get(self._api_key_env, "").strip()
        if not value:
            return None, self._api_key_env
        return value, None

    def _build_headers(self, api_key: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def complete(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float | None = None,
        json_mode: bool = True,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        """Send a chat completion request to `POST {base_url}/chat/completions`."""
        api_key, missing_env = self._resolve_api_key()
        if missing_env is not None:
            raise LlmError(
                f"LLM API key environment variable {missing_env!r} is not set or empty "
                f"(client={self._name}, model={self._model})."
            )

        base_payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": msg.role, "content": msg.content} for msg in messages],
            "temperature": self._temperature if temperature is None else temperature,
        }

        merged_extra = (
            _deep_merge_dicts(self._extra_body, extra_body)
            if extra_body
            else copy.deepcopy(self._extra_body)
        )
        explicit_response_format = "response_format" in merged_extra
        expected_cue_count = (
            _infer_expected_cue_count(messages)
            if json_mode and not explicit_response_format
            else None
        )

        modes_to_try: list[Literal["json_schema_bounded", "json_schema", "json_object", "none"]]
        if not json_mode or explicit_response_format:
            modes_to_try = ["none"]
        elif self._json_response_mode == "json_schema_bounded":
            if expected_cue_count is not None:
                modes_to_try = ["json_schema_bounded", "json_schema", "json_object", "none"]
            else:
                modes_to_try = ["json_schema", "json_object", "none"]
        elif self._json_response_mode == "json_schema":
            modes_to_try = ["json_schema", "json_object", "none"]
        elif self._json_response_mode == "json_object":
            modes_to_try = ["json_object", "none"]
        else:
            modes_to_try = ["none"]

        url = f"{self._base_url}/chat/completions"
        http_client = self._get_http_client()
        response: httpx.Response | None = None
        latency_ms = 0

        for idx, rf_mode in enumerate(modes_to_try):
            payload = copy.deepcopy(base_payload)
            if json_mode and not explicit_response_format:
                if rf_mode == "json_schema_bounded":
                    payload["response_format"] = build_translation_json_schema(expected_cue_count)
                elif rf_mode == "json_schema":
                    payload["response_format"] = copy.deepcopy(
                        TRANSLATION_JSON_SCHEMA_RESPONSE_FORMAT
                    )
                elif rf_mode == "json_object":
                    payload["response_format"] = {"type": "json_object"}

            if merged_extra:
                payload = _deep_merge_dicts(payload, merged_extra)

            start = time.perf_counter()
            try:
                response = http_client.post(
                    url,
                    headers=self._build_headers(api_key),
                    json=payload,
                    timeout=self._timeout_s,
                )
            except httpx.TimeoutException as exc:
                raise LlmError(
                    f"LLM request timed out after {self._timeout_s}s at {url}: {exc}"
                ) from exc
            except httpx.HTTPError as exc:
                raise LlmError(f"LLM request failed to reach {url}: {exc}") from exc

            latency_ms = int((time.perf_counter() - start) * 1000)

            has_fallback = idx + 1 < len(modes_to_try)
            if has_fallback and response.status_code in (400, 422, 501):
                lower_body = response.text.lower()
                if rf_mode in ("json_schema_bounded", "json_schema") or any(
                    tok in lower_body
                    for tok in ("response_format", "json_object", "json_schema", "schema")
                ):
                    self._json_response_mode = modes_to_try[idx + 1]
                    continue
            break

        assert response is not None

        if response.status_code in (401, 403):
            snippet = response.text.strip()[:240]
            raise LlmError(
                f"LLM authentication failed (HTTP {response.status_code}) at {url}: {snippet}"
            )
        if response.status_code >= 400:
            snippet = response.text.strip()[:240]
            raise LlmError(
                f"LLM endpoint {url} returned HTTP {response.status_code}: {snippet}"
            )

        try:
            data: Any = response.json()
        except ValueError as exc:
            raise LlmError(f"LLM endpoint {url} returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise LlmError(
                f"LLM endpoint {url} returned unexpected JSON root type: {type(data).__name__}."
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LlmError(f"LLM response from {url} is missing non-empty 'choices'.")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise LlmError(f"LLM response from {url} has malformed choices[0].")

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise LlmError(
                f"LLM response from {url} is missing string choices[0].message.content."
            )

        raw_content = message.get("content")
        raw_reasoning = message.get("reasoning_content")
        if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
            raw_reasoning = message.get("reasoning")

        if isinstance(raw_content, str):
            if (
                not raw_content.strip()
                and isinstance(raw_reasoning, str)
                and raw_reasoning.strip()
            ):
                content = f"<think>{raw_reasoning}</think>"
            else:
                content = raw_content
        elif isinstance(raw_reasoning, str) and raw_reasoning.strip():
            content = f"<think>{raw_reasoning}</think>"
        else:
            raise LlmError(
                f"LLM response from {url} is missing string choices[0].message.content."
            )
        response_model = data.get("model")
        model_str = (
            response_model
            if isinstance(response_model, str) and response_model
            else self._model
        )
        finish_reason_raw = first_choice.get("finish_reason")
        finish_reason = finish_reason_raw if isinstance(finish_reason_raw, str) else None

        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        usage = data.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = _safe_non_negative_int(usage.get("prompt_tokens"))
            completion_tokens = _safe_non_negative_int(usage.get("completion_tokens"))

        return LlmResponse(
            content=content,
            model=model_str,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_finish_reason=finish_reason,
        )

    def health_check(self) -> HealthCheckResult:
        """Probe `GET {base_url}/models` and report reachability, auth, and latency."""
        api_key, missing_env = self._resolve_api_key()
        if missing_env is not None:
            return HealthCheckResult(
                ok=False,
                latency_ms=0,
                message=f"Required API key environment variable {missing_env!r} is not set.",
                error_code="ERR_LLM_AUTH_MISSING",
                details={
                    "api_key_env": missing_env,
                    "base_url": self._base_url,
                    "model": self._model,
                },
            )

        url = f"{self._base_url}/models"
        http_client = self._get_http_client()
        start = time.perf_counter()
        try:
            response = http_client.get(
                url,
                headers=self._build_headers(api_key),
                timeout=self._timeout_s,
            )
        except httpx.TimeoutException as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                message=f"Health check timed out at {url}: {exc}",
                error_code="ERR_LLM_TIMEOUT",
                details={"base_url": self._base_url, "model": self._model},
            )
        except httpx.HTTPError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                message=f"Could not connect to LLM endpoint {url}: {exc}",
                error_code="ERR_LLM_UNREACHABLE",
                details={"base_url": self._base_url, "model": self._model},
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        if response.status_code in (401, 403):
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                message=f"Authentication failed (HTTP {response.status_code}) at {url}.",
                error_code="ERR_LLM_AUTH_FAILED",
                details={
                    "base_url": self._base_url,
                    "model": self._model,
                    "status_code": response.status_code,
                },
            )
        if response.status_code >= 400:
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                message=f"Health check returned HTTP {response.status_code} at {url}.",
                error_code="ERR_LLM_HTTP_ERROR",
                details={
                    "base_url": self._base_url,
                    "model": self._model,
                    "status_code": response.status_code,
                },
            )

        try:
            data: Any = response.json()
        except ValueError as exc:
            return HealthCheckResult(
                ok=False,
                latency_ms=latency_ms,
                message=f"Invalid JSON from {url}: {exc}",
                error_code="ERR_LLM_INVALID_RESPONSE",
                details={"base_url": self._base_url, "model": self._model},
            )

        models_count = 0
        model_listed = False
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            model_entries = data["data"]
            models_count = len(model_entries)
            model_listed = any(
                isinstance(entry, dict) and entry.get("id") == self._model
                for entry in model_entries
            )

        return HealthCheckResult(
            ok=True,
            latency_ms=latency_ms,
            message=f"LLM endpoint reachable at {url} ({models_count} model(s) listed).",
            details={
                "base_url": self._base_url,
                "model": self._model,
                "models_count": models_count,
                "model_listed": model_listed,
            },
        )
