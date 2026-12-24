"""Offline tests for OpenAiLlmClient, timestamp isolation, prompts, checkpoints, and batcher."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from kotosub.adapters.base import HealthCheckResult, LlmClient, LlmMessage, LlmResponse
from kotosub.adapters.llm_openai import (
    TRANSLATION_JSON_SCHEMA_RESPONSE_FORMAT,
    OpenAiLlmClient,
    build_translation_json_schema,
    detect_thinking_tags,
    extract_translation_json,
)
from kotosub.config import (
    DefaultsConfig,
    FrontierLlmConfig,
    KotosubConfig,
    LlmConfig,
    LocalLlmConfig,
    VerifyConfig,
)
from kotosub.events import EventEmitter
from kotosub.languages import TargetLang
from kotosub.models import (
    BindingEntry,
    Cue,
    ExitCode,
    FlagCode,
    LlmError,
    MergedBindings,
    WordTimestamp,
)
from kotosub.translate.batcher import translate_cues
from kotosub.translate.checkpoint import (
    BatchCheckpoint,
    CheckpointStore,
    compute_checkpoint_key,
    compute_cue_ids_hash,
)
from kotosub.translate.prompts import (
    ContextCueItem,
    build_translation_messages,
    compute_char_budget,
    locale_directive,
)


class ScriptedLlmClient:
    """Offline mock `LlmClient` recording all received messages and returning scripted replies."""

    def __init__(
        self,
        responses: Sequence[str | Exception],
        *,
        name: str = "mock-llm",
        model: str = "mock-model",
    ) -> None:
        self._responses = list(responses)
        self._name = name
        self._model = model
        self.calls: list[tuple[LlmMessage, ...]] = []
        self.extra_bodies: list[Mapping[str, Any] | None] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def model_name(self) -> str:
        return self._model

    def complete(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float | None = None,
        json_mode: bool = True,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        del temperature, json_mode
        self.calls.append(tuple(messages))
        self.extra_bodies.append(extra_body)
        if not self._responses:
            raise AssertionError(f"Unexpected extra call #{len(self.calls)} to {self._name}.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return LlmResponse(content=nxt, model=self._model, latency_ms=5)

    def health_check(self) -> HealthCheckResult:
        return HealthCheckResult(ok=True, latency_ms=1, message="mock ok")


def test_openai_client_extra_body_auth_health_and_errors() -> None:
    captured_requests: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = None
        if request.content:
            body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            (request.method, str(request.url), dict(request.headers), body)
        )
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "qwen3-14b-instruct"}]},
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": "qwen3-14b-instruct",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"translations":[{"id":1,"text":"你好"}]}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 11},
                },
            )
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(handler)
    local_cfg = LocalLlmConfig(
        base_url="http://127.0.0.1:8080/v1/",
        model="qwen3-14b-instruct",
        temperature=0.15,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    client = OpenAiLlmClient.from_local_config(local_cfg, transport=transport)
    assert isinstance(client, LlmClient)
    assert client.model_name == "qwen3-14b-instruct"

    health = client.health_check()
    assert health.ok is True
    assert health.details["model_listed"] is True
    assert health.details["models_count"] == 1

    resp = client.complete(
        (LlmMessage(role="user", content="hello"),),
        extra_body={"chat_template_kwargs": {"custom_flag": True}, "top_p": 0.9},
    )
    assert resp.content == '{"translations":[{"id":1,"text":"你好"}]}'
    assert resp.prompt_tokens == 42
    assert resp.completion_tokens == 11
    assert resp.raw_finish_reason == "stop"

    # Verify merged extra_body & no Authorization header for local server
    method, url, headers, payload = captured_requests[-1]
    assert method == "POST"
    assert url == "http://127.0.0.1:8080/v1/chat/completions"
    assert "authorization" not in {k.lower() for k in headers}
    assert payload is not None
    assert payload["response_format"] == TRANSLATION_JSON_SCHEMA_RESPONSE_FORMAT
    assert payload["temperature"] == 0.15
    assert payload["top_p"] == 0.9
    assert payload["chat_template_kwargs"] == {
        "enable_thinking": False,
        "custom_flag": True,
    }
    client.close()

    # Frontier auth header present vs missing env var
    frontier_cfg = FrontierLlmConfig(
        enabled=True,
        base_url="https://api.example.test/v1",
        api_key_env="KOTOSUB_TEST_KEY",
        model="gpt-5-mini",
    )
    missing_auth_client = OpenAiLlmClient.from_frontier_config(
        frontier_cfg, transport=transport, env={}
    )
    health_missing = missing_auth_client.health_check()
    assert health_missing.ok is False
    assert health_missing.error_code == "ERR_LLM_AUTH_MISSING"
    with pytest.raises(LlmError) as exc_info:
        missing_auth_client.complete((LlmMessage(role="user", content="hi"),))
    assert exc_info.value.exit_code == ExitCode.LLM_ERROR

    authed_client = OpenAiLlmClient.from_frontier_config(
        frontier_cfg,
        transport=transport,
        env={"KOTOSUB_TEST_KEY": "sk-secret-123"},
    )
    authed_client.complete((LlmMessage(role="user", content="hi"),))
    assert captured_requests[-1][2]["authorization"] == "Bearer sk-secret-123"
    authed_client.close()

    # HTTP 500 -> LlmError (exit 40) and health_check failure
    err_transport = httpx.MockTransport(
        lambda _req: httpx.Response(500, text="internal server error")
    )
    err_client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen3",
        transport=err_transport,
    )
    assert err_client.health_check().ok is False
    assert err_client.health_check().error_code == "ERR_LLM_HTTP_ERROR"
    with pytest.raises(LlmError) as exc_500:
        err_client.complete((LlmMessage(role="user", content="hi"),))
    assert exc_500.value.exit_code == ExitCode.LLM_ERROR
    err_client.close()

    # Timeout and connection errors map to clean HealthCheckResult & LlmError (exit 40)
    def raise_timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    def raise_connect(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    timeout_client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen3",
        transport=httpx.MockTransport(raise_timeout),
    )
    assert timeout_client.health_check().error_code == "ERR_LLM_TIMEOUT"
    with pytest.raises(LlmError) as exc_to:
        timeout_client.complete((LlmMessage(role="user", content="hi"),))
    assert exc_to.value.exit_code == ExitCode.LLM_ERROR
    timeout_client.close()

    connect_client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen3",
        transport=httpx.MockTransport(raise_connect),
    )
    assert connect_client.health_check().error_code == "ERR_LLM_UNREACHABLE"
    with pytest.raises(LlmError) as exc_conn:
        connect_client.complete((LlmMessage(role="user", content="hi"),))
    assert exc_conn.value.exit_code == ExitCode.LLM_ERROR
    connect_client.close()

    # HTTP 401 and invalid JSON responses
    unauth_client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen3",
        transport=httpx.MockTransport(lambda _req: httpx.Response(401, text="bad token")),
    )
    assert unauth_client.health_check().error_code == "ERR_LLM_AUTH_FAILED"
    with pytest.raises(LlmError):
        unauth_client.complete((LlmMessage(role="user", content="hi"),))
    unauth_client.close()

    bad_json_client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen3",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="not-json")),
    )
    assert bad_json_client.health_check().error_code == "ERR_LLM_INVALID_RESPONSE"
    with pytest.raises(LlmError):
        bad_json_client.complete((LlmMessage(role="user", content="hi"),))
    bad_json_client.close()


def test_extract_translation_json_strict_schema_fences_and_think_tags() -> None:
    # Standard translations object
    ok = extract_translation_json('{"translations": [{"id": 1, "text": "你好"}]}')
    assert ok.parse_error is None
    assert ok.has_thinking_tags is False
    assert len(ok.items) == 1
    assert ok.items[0].id == 1
    assert ok.items[0].text == "你好"

    # Markdown json fence + cues key (multiline and single-line)
    fenced = extract_translation_json(
        '```json\n{"cues": [{"id": 2, "text": "早上好"}]}\n```'
    )
    assert fenced.parse_error is None
    assert fenced.items[0].id == 2

    single_line_fenced = extract_translation_json(
        '```json {"translations":[{"id":1,"text":"你好"}]}```'
    )
    assert single_line_fenced.parse_error is None
    assert single_line_fenced.items[0].id == 1
    assert single_line_fenced.items[0].text == "你好"

    bare_single_line_fenced = extract_translation_json(
        '```{"translations":[{"id":4,"text":"谢谢"}]}```'
    )
    assert bare_single_line_fenced.parse_error is None
    assert bare_single_line_fenced.items[0].id == 4

    # Bare JSON array
    bare = extract_translation_json('[{"id": 3, "text": "晚安"}]')
    assert bare.parse_error is None
    assert bare.items[0].text == "晚安"

    # Qwen3 <think> tag leakage detected even when JSON follows
    with_think = extract_translation_json(
        '<think>Let me translate carefully.</think>\n{"translations": [{"id": 1, "text": "你好"}]}'
    )
    assert detect_thinking_tags("<THINK>abc</think>") is True
    assert with_think.has_thinking_tags is True
    assert with_think.parse_error is None
    assert with_think.items[0].text == "你好"

    # Unclosed <think> with no JSON -> parse error + has_thinking_tags
    broken_think = extract_translation_json("<think>still thinking without json")
    assert broken_think.has_thinking_tags is True
    assert broken_think.parse_error is not None

    # Rejects bool id, string id, non-string text, and hallucinated timestamp keys!
    assert extract_translation_json('{"translations":[{"id":true,"text":"x"}]}').parse_error
    assert extract_translation_json('{"translations":[{"id":"1","text":"x"}]}').parse_error
    assert extract_translation_json('{"translations":[{"id":1,"text":123}]}').parse_error
    extra_ts = extract_translation_json(
        '{"translations":[{"id":1,"text":"hi","start_ms":1000,"end_ms":2000}]}'
    )
    assert extra_ts.parse_error is not None
    assert "start_ms" in extra_ts.parse_error or "Extra" in extra_ts.parse_error

    # Records duplicate IDs without crashing
    dup = extract_translation_json(
        '{"items":[{"id":5,"text":"A"},{"id":5,"text":"B"},{"id":6,"text":"C"}]}'
    )
    assert dup.parse_error is None
    assert dup.duplicate_ids == (5,)
    assert len(dup.items) == 3


def test_timestamp_isolation_audit_in_prompts_and_http_payload() -> None:
    """Audit invariant: zero timestamps (`start_ms`, `end_ms`, timecodes) ever reach LLM."""
    cues = (
        Cue(
            cue_id=10,
            start_ms=123456,
            end_ms=126456,
            raw_text="星野ひかりが来た",
            normalized_text="星野光が来た",
            words=(WordTimestamp(word="星野光", start_ms=123456, end_ms=124456),),
            confidence=0.95,
            speaker_id="spk_a",
        ),
        Cue(
            cue_id=11,
            start_ms=789012,
            end_ms=791512,
            raw_text="学校へ行こう",
            confidence=0.90,
        ),
    )

    captured_http_bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        raw_body = request.content.decode("utf-8")
        captured_http_bodies.append(raw_body)
        return httpx.Response(
            200,
            json={
                "model": "qwen3-14b-instruct",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "translations": [
                                        {"id": 10, "text": "星野光来了"},
                                        {"id": 11, "text": "去学校吧"},
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen3-14b-instruct",
        transport=httpx.MockTransport(handler),
    )
    config = KotosubConfig()
    result = translate_cues(cues, config=config, local_client=client)
    client.close()

    assert len(captured_http_bodies) == 1
    body_text = captured_http_bodies[0]

    # Forbidden raw timestamps and formatted timecodes must NEVER appear in request payload
    for forbidden in (
        "start_ms",
        "end_ms",
        "duration_ms",
        "123456",
        "126456",
        "124456",
        "789012",
        "791512",
        "00:02:03",
        "02:03",
        "00:13:09",
    ):
        assert forbidden not in body_text, f"Forbidden timestamp leak detected: {forbidden!r}"

    # Verify duration-derived max_chars budgets ARE present and accurate
    decoded_request = json.loads(body_text)
    user_message_content = decoded_request["messages"][1]["content"]
    assert '"max_chars": 36' in user_message_content  # 3.0s * 12 cps = 36
    assert '"max_chars": 30' in user_message_content  # 2.5s * 12 cps = 30
    assert '"speaker": "spk_a"' in user_message_content

    # Locked timestamps and raw ASR fields on output cues remain 100% untouched
    assert result.cues[0].start_ms == 123456
    assert result.cues[0].end_ms == 126456
    assert result.cues[0].raw_text == "星野ひかりが来た"
    assert result.cues[0].normalized_text == "星野光が来た"
    assert result.cues[0].translated_text == "星野光来了"
    assert result.cues[0].words == cues[0].words
    assert result.cues[1].start_ms == 789012
    assert result.cues[1].end_ms == 791512


def test_prompts_char_budgets_locale_directives_active_bindings_and_context() -> None:
    verify_cfg = VerifyConfig(max_cps_zh=12.0, max_cps_en=20.0, max_cps_ja=10.0)
    assert compute_char_budget(2500, TargetLang.ZH_HANS, verify_cfg) == 30
    assert compute_char_budget(2000, TargetLang.EN, verify_cfg) == 40
    assert compute_char_budget(1500, TargetLang.JA, verify_cfg) == 15
    assert compute_char_budget(0, TargetLang.ZH_HANS, verify_cfg) == 1

    # Distinct locale directives
    d_hans = locale_directive(TargetLang.ZH_HANS)
    d_hant = locale_directive(TargetLang.ZH_HANT)
    d_hk = locale_directive(TargetLang.ZH_HK)
    d_en = locale_directive(TargetLang.EN)
    assert len({d_hans, d_hant, d_hk, d_en}) == 4
    assert "Simplified" in d_hans
    assert "Taiwan" in d_hant
    assert "Hong Kong" in d_hk
    assert "English" in d_en

    bindings = MergedBindings(
        entries=(
            BindingEntry(canonical="星野光", zh="星野光", en="Hikari Hoshino", note="Protagonist"),
            BindingEntry.model_validate(
                {
                    "canonical": "タクシー",
                    "zh-Hans": "出租车",
                    "zh-Hant": "計程車",
                    "zh-HK": "的士",
                }
            ),
            BindingEntry(canonical="未使用用語", zh="不会注入", en="Never Injected"),
        ),
        context_notes=("Hikari uses upbeat casual speech.",),
    )

    cues = (Cue(cue_id=1, start_ms=0, end_ms=2000, raw_text="タクシーに乗ろう"),)
    # 星野光 appears only in lookback context -> active slice MUST include both 星野光 and タクシー,
    # and MUST exclude 未使用用語!
    msgs = build_translation_messages(
        cues,
        target=TargetLang.ZH_HK,
        verify_config=verify_cfg,
        bindings=bindings,
        context_cues=(
            ContextCueItem(source="星野光が笑った", translated="星野光笑了", speaker="narrator"),
        ),
        retry_feedback=("cue 1 [ERR_BINDING_MISSING]: use 的士",),
    )
    assert len(msgs) == 2
    assert msgs[0].role == "system"
    assert "Hong Kong" in msgs[0].content
    user_text = msgs[1].content
    assert "星野光" in user_text
    assert "的士" in user_text
    assert "未使用用語" not in user_text
    assert "Hikari uses upbeat casual speech." in user_text
    assert "previous_context_readonly" in user_text
    assert "correction_feedback" in user_text


def test_checkpoint_store_roundtrip_invalidation_and_midrun_resume(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / ".kotosub_cache")
    cues_b1 = (
        Cue(cue_id=1, start_ms=0, end_ms=2500, raw_text="おはよう"),
        Cue(cue_id=2, start_ms=2500, end_ms=5000, raw_text="今日はいい天気だ"),
    )
    cues_b2 = (
        Cue(cue_id=3, start_ms=5000, end_ms=7500, raw_text="出かけよう"),
        Cue(cue_id=4, start_ms=7500, end_ms=10000, raw_text="楽しみだね"),
    )

    # Key invalidation across every dimension
    h1 = compute_cue_ids_hash(cues_b1)
    h1_changed_text = compute_cue_ids_hash(
        (cues_b1[0].model_copy(update={"normalized_text": "おはようございます"}), cues_b1[1])
    )
    assert h1 != h1_changed_text
    assert compute_cue_ids_hash([1, 2]) != compute_cue_ids_hash([1, 3])

    k_base = compute_checkpoint_key(h1, TargetLang.ZH_HANS, "hash_a", "qwen3-14b")
    assert k_base != compute_checkpoint_key(h1, TargetLang.ZH_HANT, "hash_a", "qwen3-14b")
    assert k_base != compute_checkpoint_key(h1, TargetLang.ZH_HANS, "hash_b", "qwen3-14b")
    assert k_base != compute_checkpoint_key(h1, TargetLang.ZH_HANS, "hash_a", "gemma4")
    assert k_base != compute_checkpoint_key(
        h1_changed_text, TargetLang.ZH_HANS, "hash_a", "qwen3-14b"
    )

    # Round-trip save/load preserves int keys and handles disabled + corrupt files safely
    ckpt = BatchCheckpoint(
        checkpoint_key=k_base,
        cue_ids_hash=h1,
        target_lang=TargetLang.ZH_HANS,
        binding_hash="hash_a",
        model="qwen3-14b",
        batch_index=0,
        translations={1: "早上好", 2: "今天天气真好"},
    )
    saved_path = store.save(ckpt)
    assert saved_path.is_file()
    loaded = store.load(k_base)
    assert loaded is not None
    assert loaded.translations == {1: "早上好", 2: "今天天气真好"}
    assert all(isinstance(k, int) for k in loaded.translations)
    assert store.load(k_base, enabled=False) is None

    # Corrupt file safely returns None
    corrupt_path = store.path_for_key("corrupt_key")
    corrupt_path.write_text("{broken json", encoding="utf-8")
    assert store.load("corrupt_key") is None

    # Mid-run crash simulation: batch 1 succeeds, batch 2 raises LlmError
    all_cues = (*cues_b1, *cues_b2)
    run_store = CheckpointStore(tmp_path / "resume_cache")
    cfg = KotosubConfig(
        llm=LlmConfig(
            local=LocalLlmConfig(
                model="qwen3-14b",
                batch_size=2,
                context_window=2,
                resume_checkpoints=True,
            ),
            frontier=FrontierLlmConfig(enabled=False),
        )
    )

    batch1_reply = json.dumps(
        {"translations": [{"id": 1, "text": "早上好"}, {"id": 2, "text": "今天天气真好"}]},
        ensure_ascii=False,
    )
    batch2_reply = json.dumps(
        {"translations": [{"id": 3, "text": "我们出门吧"}, {"id": 4, "text": "好期待呀"}]},
        ensure_ascii=False,
    )

    crash_client = ScriptedLlmClient(
        [batch1_reply, LlmError("simulated network disconnect")],
        model="qwen3-14b",
    )
    with pytest.raises(LlmError, match="simulated network disconnect"):
        translate_cues(
            all_cues,
            config=cfg,
            local_client=crash_client,
            checkpoint_store=run_store,
        )
    assert len(crash_client.calls) == 2

    # Resume run: batch 1 loaded from checkpoint (0 LLM calls), batch 2 translated fresh
    ndjson_stream = io.StringIO()
    emitter = EventEmitter(enabled=True, stream=ndjson_stream)
    resume_client = ScriptedLlmClient([batch2_reply], model="qwen3-14b")
    resumed_result = translate_cues(
        all_cues,
        config=cfg,
        local_client=resume_client,
        checkpoint_store=run_store,
        emitter=emitter,
    )

    assert len(resume_client.calls) == 1  # Only batch 2 called the LLM!
    # Context window carried resumed batch 1 translations into batch 2 prompt
    assert "早上好" in resume_client.calls[0][1].content
    assert "今天天气真好" in resume_client.calls[0][1].content

    assert resumed_result.total_batches == 2
    assert resumed_result.resumed_batches == 1
    assert resumed_result.flags == ()
    assert [c.translated_text for c in resumed_result.cues] == [
        "早上好",
        "今天天气真好",
        "我们出门吧",
        "好期待呀",
    ]

    events = [json.loads(line) for line in ndjson_stream.getvalue().strip().splitlines()]
    assert events == [
        {
            "event": "batch_done",
            "batch": 1,
            "total_batches": 2,
            "pass_rate": 1.0,
            "escalated": False,
            "resumed": True,
        },
        {
            "event": "batch_done",
            "batch": 2,
            "total_batches": 2,
            "pass_rate": 1.0,
            "escalated": False,
            "resumed": False,
        },
    ]

    # With resume_checkpoints=False, both batches call LLM fresh
    no_resume_cfg = cfg.model_copy(
        update={
            "llm": cfg.llm.model_copy(
                update={"local": cfg.llm.local.model_copy(update={"resume_checkpoints": False})}
            )
        }
    )
    fresh_client = ScriptedLlmClient([batch1_reply, batch2_reply], model="qwen3-14b")
    fresh_result = translate_cues(
        all_cues,
        config=no_resume_cfg,
        local_client=fresh_client,
        checkpoint_store=run_store,
    )
    assert len(fresh_client.calls) == 2
    assert fresh_result.resumed_batches == 0


def test_target_ja_bypasses_llm_completely() -> None:
    cues = (
        Cue(
            cue_id=1,
            start_ms=0,
            end_ms=3000,
            raw_text="ほしのひかりが来た",
            normalized_text="星野光が来た",
            confidence=0.95,
        ),
        Cue(
            cue_id=2,
            start_ms=3000,
            end_ms=6000,
            raw_text="こんにちは、元気ですか？",
            confidence=0.50,  # triggers WARN_LOW_ASR_CONFIDENCE
        ),
    )
    cfg = KotosubConfig(defaults=DefaultsConfig(target_lang=TargetLang.JA))

    # Passing local_client=None proves Stage 4 LLM is never invoked for -t ja
    result = translate_cues(cues, config=cfg, local_client=None, frontier_client=None)
    assert result.total_batches == 0
    assert result.resumed_batches == 0
    assert [c.translated_text for c in result.cues] == [
        "星野光が来た",
        "こんにちは、元気ですか？",
    ]
    # JP leak MUST be skipped; only low ASR confidence warning fires on cue 2
    assert [f.code for f in result.flags] == [FlagCode.WARN_LOW_ASR_CONFIDENCE.value]

    # Empty cue list returns clean empty result
    empty_res = translate_cues((), config=KotosubConfig(), local_client=None)
    assert empty_res.cues == ()
    assert empty_res.total_batches == 0
    assert empty_res.pass_rate == 1.0


def test_local_to_frontier_cue_and_batch_escalation_with_ndjson_events() -> None:
    bindings = MergedBindings(
        combined_hash="bindhash123",
        entries=(
            BindingEntry.model_validate(
                {"canonical": "タクシー", "zh-Hans": "出租车", "strict": True}
            ),
        ),
    )
    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=3000, raw_text="おはよう"),
        Cue(cue_id=2, start_ms=3000, end_ms=6000, raw_text="タクシーに乗ろう"),
        Cue(cue_id=3, start_ms=6000, end_ms=9000, raw_text="学校へ行こう"),
        Cue(cue_id=4, start_ms=9000, end_ms=12000, raw_text="また明日ね"),
    )
    cfg = KotosubConfig(
        llm=LlmConfig(
            local=LocalLlmConfig(batch_size=4),
            frontier=FrontierLlmConfig(
                enabled=True,
                batch_escalate_threshold=0.75,
                max_retries=1,
            ),
        )
    )

    # Scenario A: Per-cue escalation (1 of 4 cues fails strict binding -> pass_rate = 0.75 >= 0.75)
    local_one_bad = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "早上好"},
                        {"id": 2, "text": "我们坐计程车吧"},  # violates strict 出租车
                        {"id": 3, "text": "我们去学校吧"},
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="local",
    )
    frontier_fix_one = ScriptedLlmClient(
        [
            json.dumps(
                {"translations": [{"id": 2, "text": "我们坐出租车吧"}]},
                ensure_ascii=False,
            )
        ],
        name="frontier",
    )
    stream_a = io.StringIO()
    res_a = translate_cues(
        cues,
        config=cfg,
        bindings=bindings,
        local_client=local_one_bad,
        frontier_client=frontier_fix_one,
        emitter=EventEmitter(enabled=True, stream=stream_a),
    )
    assert len(frontier_fix_one.calls) == 1
    # Frontier prompt should contain ONLY cue 2 in `cues`
    assert '"id": 2' in frontier_fix_one.calls[0][1].content
    assert '"id": 1' not in frontier_fix_one.calls[0][1].content
    assert res_a.escalated_batches == 0
    assert res_a.escalated_cues == 1
    assert res_a.flags == ()
    assert res_a.pass_rate == 1.0
    assert res_a.cues[1].translated_text == "我们坐出租车吧"

    events_a = [json.loads(line) for line in stream_a.getvalue().strip().splitlines()]
    assert events_a[0] == {
        "event": "batch_escalated",
        "batch": 1,
        "reason": "flagged_cues",
        "pass_rate": 0.75,
        "cues": 1,
    }
    assert events_a[1]["event"] == "batch_done"
    assert events_a[1]["escalated"] is True
    assert events_a[1]["pass_rate"] == 1.0

    # Scenario B: Full-batch escalation with retry feedback (3 of 4 fail -> pass_rate = 0.25 < 0.75)
    local_mostly_bad = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "早上好ですね"},  # JP leak
                        {"id": 2, "text": "坐計程車"},  # Traditional + missing binding
                        {"id": 3, "text": "抱歉，我无法满足这个请求。"},  # LLM refusal
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="local",
    )
    frontier_retry_batch = ScriptedLlmClient(
        [
            # Attempt 1 still has 1 error (Traditional 學)
            json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "早上好"},
                        {"id": 2, "text": "我们坐出租车吧"},
                        {"id": 3, "text": "我们去學校吧"},
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            ),
            # Attempt 2 (retry with feedback) fixes all 4 cleanly
            json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "早上好"},
                        {"id": 2, "text": "我们坐出租车吧"},
                        {"id": 3, "text": "我们去学校吧"},
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            ),
        ],
        name="frontier",
    )
    stream_b = io.StringIO()
    res_b = translate_cues(
        cues,
        config=cfg,
        bindings=bindings,
        local_client=local_mostly_bad,
        frontier_client=frontier_retry_batch,
        emitter=EventEmitter(enabled=True, stream=stream_b),
    )
    assert len(frontier_retry_batch.calls) == 2
    assert "ERR_ZH_SCRIPT_PURITY" in frontier_retry_batch.calls[1][1].content
    assert res_b.escalated_batches == 1
    assert res_b.escalated_cues == 4
    assert res_b.flags == ()
    assert res_b.pass_rate == 1.0

    events_b = [json.loads(line) for line in stream_b.getvalue().strip().splitlines()]
    assert events_b[0] == {
        "event": "batch_escalated",
        "batch": 1,
        "reason": "pass_rate_below_threshold",
        "pass_rate": 0.25,
        "cues": 4,
    }
    assert events_b[1]["event"] == "batch_done"
    assert events_b[1]["escalated"] is True
    assert events_b[1]["pass_rate"] == 1.0

    # Scenario C: Frontier disabled retains local output and all verification flags
    no_frontier_cfg = cfg.model_copy(
        update={
            "llm": cfg.llm.model_copy(
                update={"frontier": FrontierLlmConfig(enabled=False)}
            )
        }
    )
    local_bad_retained = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "早上好"},
                        {"id": 2, "text": "我们坐计程车吧"},  # missing strict 出租车
                        {"id": 3, "text": "我们去学校吧"},
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="local",
    )
    unused_frontier = ScriptedLlmClient([], name="frontier")
    res_c = translate_cues(
        cues,
        config=no_frontier_cfg,
        bindings=bindings,
        local_client=local_bad_retained,
        frontier_client=unused_frontier,
    )
    assert len(unused_frontier.calls) == 0
    assert res_c.escalated_batches == 0
    assert res_c.escalated_cues == 0
    assert res_c.cues[1].translated_text == "我们坐计程车吧"
    assert [f.code for f in res_c.flags] == [FlagCode.ERR_BINDING_MISSING.value]

    # Scenario D: Local parse error -> triggers full-batch frontier escalation and recovers
    local_garbage = ScriptedLlmClient(["not valid json at all"], name="local")
    frontier_recover = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "早上好"},
                        {"id": 2, "text": "我们坐出租车吧"},
                        {"id": 3, "text": "我们去学校吧"},
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="frontier",
    )
    res_d = translate_cues(
        cues,
        config=cfg,
        bindings=bindings,
        local_client=local_garbage,
        frontier_client=frontier_recover,
    )
    assert res_d.escalated_batches == 1
    assert res_d.flags == ()
    assert res_d.pass_rate == 1.0


def test_checkpoint_frontier_key_invalidation_and_no_poisoning(tmp_path: Path) -> None:
    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=3000, raw_text="おはよう"),
        Cue(cue_id=2, start_ms=3000, end_ms=6000, raw_text="もっと近くに来て"),
    )
    cue_hash = compute_cue_ids_hash(cues)

    # Frontier model participates in checkpoint key when provided
    key_local_only = compute_checkpoint_key(cue_hash, TargetLang.ZH_HANS, "", "qwen3-14b")
    key_frontier_a = compute_checkpoint_key(
        cue_hash, TargetLang.ZH_HANS, "", "qwen3-14b", frontier_model="gpt-5-mini"
    )
    key_frontier_b = compute_checkpoint_key(
        cue_hash, TargetLang.ZH_HANS, "", "qwen3-14b", frontier_model="claude-sonnet"
    )
    assert key_local_only != key_frontier_a
    assert key_frontier_a != key_frontier_b

    # Switching frontier.enabled invalidates prior local-only checkpoint
    store = CheckpointStore(tmp_path / "frontier_cache")
    local_only_cfg = KotosubConfig(
        llm=LlmConfig(
            local=LocalLlmConfig(model="qwen3-14b", batch_size=2, resume_checkpoints=True),
            frontier=FrontierLlmConfig(enabled=False, model="gpt-5-mini"),
        )
    )
    clean_reply = json.dumps(
        {"translations": [{"id": 1, "text": "早上好"}, {"id": 2, "text": "再靠近一点"}]},
        ensure_ascii=False,
    )
    res1 = translate_cues(
        cues,
        config=local_only_cfg,
        local_client=ScriptedLlmClient([clean_reply], model="qwen3-14b"),
        checkpoint_store=store,
    )
    assert res1.resumed_batches == 0

    frontier_on_cfg = local_only_cfg.model_copy(
        update={
            "llm": local_only_cfg.llm.model_copy(
                update={"frontier": FrontierLlmConfig(enabled=True, model="gpt-5-mini")}
            )
        }
    )
    client_after_toggle = ScriptedLlmClient([clean_reply], model="qwen3-14b")
    res2 = translate_cues(
        cues,
        config=frontier_on_cfg,
        local_client=client_after_toggle,
        frontier_client=ScriptedLlmClient([], model="gpt-5-mini"),
        checkpoint_store=store,
    )
    # Must NOT reuse local-only checkpoint after enabling frontier
    assert res2.resumed_batches == 0
    assert len(client_after_toggle.calls) == 1

    # Refusal / empty / thinking-tag-in-text / structural mismatch batches NEVER poison checkpoints
    poison_store = CheckpointStore(tmp_path / "poison_cache")
    poison_replies = [
        # LLM refusal
        json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "早上好"},
                    {"id": 2, "text": "抱歉，我无法满足这个请求。"},
                ]
            },
            ensure_ascii=False,
        ),
        # Empty translation
        json.dumps(
            {"translations": [{"id": 1, "text": "早上好"}, {"id": 2, "text": "   "}]},
            ensure_ascii=False,
        ),
        # Leaked <think> inside item.text
        json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "早上好"},
                    {"id": 2, "text": "<think>hmm</think>再靠近一点"},
                ]
            },
            ensure_ascii=False,
        ),
        # Unexpected structural ID
        json.dumps(
            {
                "translations": [
                    {"id": 1, "text": "早上好"},
                    {"id": 2, "text": "再靠近一点"},
                    {"id": 99, "text": "多余"},
                ]
            },
            ensure_ascii=False,
        ),
    ]
    for bad_reply in poison_replies:
        translate_cues(
            cues,
            config=local_only_cfg,
            local_client=ScriptedLlmClient([bad_reply], model="qwen3-14b"),
            checkpoint_store=poison_store,
        )
        assert poison_store.load(key_local_only) is None


def test_cps_escalation_retry_feedback_strict_timestamp_duration_isolation() -> None:
    cues = (
        Cue(cue_id=1, start_ms=10000, end_ms=12000, raw_text="おはよう"),
        Cue(cue_id=2, start_ms=12000, end_ms=12000, raw_text="あ"),
        Cue(cue_id=3, start_ms=12000, end_ms=15000, raw_text="学校へ行こう"),
        Cue(cue_id=4, start_ms=15000, end_ms=18000, raw_text="また明日"),
    )
    cfg = KotosubConfig(
        llm=LlmConfig(
            local=LocalLlmConfig(batch_size=4),
            frontier=FrontierLlmConfig(
                enabled=True,
                batch_escalate_threshold=0.75,
                max_retries=0,
            ),
        )
    )
    # Cues 1 and 2 both violate CPS (2/4 fail -> pass_rate 0.50 < 0.75 -> batch escalation)
    local_too_long = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {
                            "id": 1,
                            "text": "早上好呀今天真是太棒太美好了我非常开心见到你真的特别高兴",
                        },
                        {"id": 2, "text": "啊这"},
                        {"id": 3, "text": "去学校吧"},
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="local",
    )

    captured_frontier_bodies: list[str] = []

    def frontier_handler(request: httpx.Request) -> httpx.Response:
        captured_frontier_bodies.append(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "gpt-5-mini",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "translations": [
                                        {"id": 1, "text": "早上好"},
                                        {"id": 2, "text": "啊"},
                                        {"id": 3, "text": "去学校吧"},
                                        {"id": 4, "text": "明天见"},
                                    ]
                                },
                                ensure_ascii=False,
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    frontier_client = OpenAiLlmClient(
        base_url="https://api.example.test/v1",
        model="gpt-5-mini",
        api_key="sk-test",
        transport=httpx.MockTransport(frontier_handler),
    )
    translate_cues(
        cues,
        config=cfg,
        local_client=local_too_long,
        frontier_client=frontier_client,
    )
    frontier_client.close()

    assert len(captured_frontier_bodies) == 1
    frontier_body = captured_frontier_bodies[0]

    # Strict timestamp/duration isolation audit on the frontier HTTP payload
    for forbidden in (
        "2.00s",
        "2.0s",
        "0ms",
        "2000",
        "10000",
        "12000",
        "15000",
        "18000",
        "start_ms",
        "end_ms",
        "duration_ms",
        "00:00",
    ):
        assert forbidden not in frontier_body, (
            f"Forbidden duration/timestamp leak in frontier retry feedback: {forbidden!r}"
        )

    decoded = json.loads(frontier_body)
    user_content = decoded["messages"][1]["content"]
    assert "ERR_CPS_EXCEEDED" in user_content
    assert "at most 24 characters" in user_content
    assert "at most 1 characters" in user_content


def test_structural_unexpected_id_escalation_and_missing_cue_per_cue_recovery() -> None:
    cfg = KotosubConfig(
        llm=LlmConfig(
            local=LocalLlmConfig(batch_size=4),
            frontier=FrontierLlmConfig(
                enabled=True,
                batch_escalate_threshold=0.75,
                max_retries=1,
            ),
        )
    )

    # 1. Batch with real cue_id=0 and unexpected id=-1 triggers full-batch structural escalation
    cues_zero = (
        Cue(cue_id=0, start_ms=0, end_ms=3000, raw_text="おはよう"),
        Cue(cue_id=1, start_ms=3000, end_ms=6000, raw_text="元気？"),
    )
    local_extra_neg = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {"id": 0, "text": "早上好"},
                        {"id": 1, "text": "还好吗"},
                        {"id": -1, "text": "幽灵台词"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="local",
    )
    frontier_clean_zero = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {"id": 0, "text": "早上好"},
                        {"id": 1, "text": "还好吗"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="frontier",
    )
    stream_struct = io.StringIO()
    res_struct = translate_cues(
        cues_zero,
        config=cfg,
        local_client=local_extra_neg,
        frontier_client=frontier_clean_zero,
        emitter=EventEmitter(enabled=True, stream=stream_struct),
    )
    assert res_struct.escalated_batches == 1
    assert res_struct.flags == ()
    assert res_struct.pass_rate == 1.0
    struct_events = [json.loads(line) for line in stream_struct.getvalue().strip().splitlines()]
    assert struct_events[0]["event"] == "batch_escalated"
    assert struct_events[0]["reason"] == "structural_error"

    # 2. Per-cue missing cue recovery: rejects frontier duplicate/unexpected IDs on attempt 1,
    #    then accepts a valid non-empty translation with minor CPS flag on attempt 2 rather
    #    than leaving translated_text=None!
    cues_four = (
        Cue(cue_id=1, start_ms=0, end_ms=3000, raw_text="おはよう"),
        Cue(cue_id=2, start_ms=3000, end_ms=4000, raw_text="ありがとう"),  # 1.0s -> ceiling 13.8
        Cue(cue_id=3, start_ms=4000, end_ms=7000, raw_text="学校へ行こう"),
        Cue(cue_id=4, start_ms=7000, end_ms=10000, raw_text="また明日"),
    )
    local_missing_cue2 = ScriptedLlmClient(
        [
            json.dumps(
                {
                    "translations": [
                        {"id": 1, "text": "早上好"},
                        {"id": 3, "text": "去学校吧"},
                        {"id": 4, "text": "明天见"},
                    ]
                },
                ensure_ascii=False,
            )
        ],
        name="local",
    )
    frontier_bad_then_long = ScriptedLlmClient(
        [
            # Attempt 1: frontier hallucinates unexpected ID 99 alongside cue 2 -> rejected!
            json.dumps(
                {
                    "translations": [
                        {"id": 2, "text": "错误附带"},
                        {"id": 99, "text": "不该存在"},
                    ]
                },
                ensure_ascii=False,
            ),
            # Attempt 2: valid ID 2, slightly over CPS (15 chars / 1.0s) -> still accepted!
            json.dumps(
                {
                    "translations": [
                        {"id": 2, "text": "非常非常感谢你一直以来的大力帮助"},
                    ]
                },
                ensure_ascii=False,
            ),
        ],
        name="frontier",
    )
    res_missing = translate_cues(
        cues_four,
        config=cfg,
        local_client=local_missing_cue2,
        frontier_client=frontier_bad_then_long,
    )
    assert len(frontier_bad_then_long.calls) == 2
    assert res_missing.escalated_batches == 0
    assert res_missing.escalated_cues == 1
    assert res_missing.cues[1].translated_text == "非常非常感谢你一直以来的大力帮助"
    assert [f.code for f in res_missing.flags] == [FlagCode.ERR_CPS_EXCEEDED.value]


def test_openai_client_json_schema_fallback_and_reasoning_content() -> None:
    seen_rf: list[Any] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rf = body.get("response_format")
        seen_rf.append(rf)
        if isinstance(rf, dict) and rf.get("type") == "json_schema":
            return httpx.Response(400, text="response_format json_schema unsupported")
        if isinstance(rf, dict) and rf.get("type") == "json_object":
            return httpx.Response(
                200,
                json={
                    "model": "legacy-server",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"translations":[{"id":1,"text":"你好"}]}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(500, text="unexpected")

    client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="legacy-server",
        transport=httpx.MockTransport(fallback_handler),
    )
    resp1 = client.complete((LlmMessage(role="user", content="hi"),))
    assert resp1.content == '{"translations":[{"id":1,"text":"你好"}]}'
    assert len(seen_rf) == 2
    assert seen_rf[0]["type"] == "json_schema"
    assert seen_rf[1] == {"type": "json_object"}

    # Subsequent request remembers json_object without paying another HTTP 400
    resp2 = client.complete((LlmMessage(role="user", content="hi again"),))
    assert resp2.content == '{"translations":[{"id":1,"text":"你好"}]}'
    assert len(seen_rf) == 3
    assert seen_rf[2] == {"type": "json_object"}
    client.close()

    # Empty content + non-empty reasoning_content surfaces as thinking tag leak
    reasoning_client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="qwen3-thinking",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "model": "qwen3-thinking",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Let me analyze the translation...",
                            },
                            "finish_reason": "length",
                        }
                    ],
                },
            )
        ),
    )
    r_resp = reasoning_client.complete((LlmMessage(role="user", content="hi"),))
    parsed_r = extract_translation_json(r_resp.content)
    assert parsed_r.has_thinking_tags is True
    assert parsed_r.parse_error is not None
    reasoning_client.close()


def test_detect_and_strip_gemma4_thought_tags_and_script_reinforced_prompts() -> None:
    gemma_channel = (
        '<|channel>thought\nplanning...\n<channel|>'
        '{"translations":[{"id":1,"text":"早安"}]}'
    )
    assert detect_thinking_tags(gemma_channel) is True
    parsed_channel = extract_translation_json(gemma_channel)
    assert parsed_channel.has_thinking_tags is True
    assert parsed_channel.parse_error is None
    assert [(i.id, i.text) for i in parsed_channel.items] == [(1, "早安")]

    gemma_token = '<|thought|>internal<|thought|>{"translations":[{"id":2,"text":"晚安"}]}'
    assert detect_thinking_tags(gemma_token) is True
    parsed_token = extract_translation_json(gemma_token)
    assert parsed_token.has_thinking_tags is True
    assert [(i.id, i.text) for i in parsed_token.items] == [(2, "晚安")]

    assert "純繁體字" in locale_directive(TargetLang.ZH_HANT)
    assert "純繁體字" in locale_directive(TargetLang.ZH_HK)
    assert "简体中文" in locale_directive(TargetLang.ZH_HANS)

    sample_cue = Cue(cue_id=1, start_ms=0, end_ms=3000, raw_text="おはよう。")
    sys_msg, user_msg = build_translation_messages(
        (sample_cue,), target=TargetLang.ZH_HANT, verify_config=VerifyConfig()
    )
    assert "hiragana and katakana" in sys_msg.content.lower()
    assert "純繁體中文" in user_msg.content


def test_openai_client_bounded_min_max_items_schema_and_downgrade() -> None:
    bounded_schema = build_translation_json_schema(expected_count=3)
    trans_prop = bounded_schema["json_schema"]["schema"]["properties"]["translations"]
    assert trans_prop["minItems"] == 3
    assert trans_prop["maxItems"] == 3

    seen_rf: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rf = body.get("response_format")
        seen_rf.append(rf)
        # Reject bounded minItems/maxItems first, accept generic json_schema on retry
        if (
            isinstance(rf, dict)
            and rf.get("type") == "json_schema"
            and "minItems" in rf["json_schema"]["schema"]["properties"]["translations"]
        ):
            return httpx.Response(400, text="minItems unsupported in strict json_schema")
        return httpx.Response(
            200,
            json={
                "model": "strict-server",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                '{"translations":['
                                '{"id":1,"text":"你好"},'
                                '{"id":2,"text":"再见"}]}'
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    cues = (
        Cue(cue_id=1, start_ms=0, end_ms=2000, raw_text="こんにちは。"),
        Cue(cue_id=2, start_ms=2000, end_ms=4000, raw_text="さようなら。"),
    )
    msgs = build_translation_messages(
        cues, target=TargetLang.ZH_HANS, verify_config=VerifyConfig()
    )
    client = OpenAiLlmClient(
        base_url="http://127.0.0.1:8080/v1",
        model="strict-server",
        transport=httpx.MockTransport(handler),
    )
    resp = client.complete(msgs)
    assert '"id":2' in resp.content
    assert len(seen_rf) == 2
    assert seen_rf[0]["json_schema"]["schema"]["properties"]["translations"]["minItems"] == 2
    assert "minItems" not in seen_rf[1]["json_schema"]["schema"]["properties"]["translations"]
    client.close()
