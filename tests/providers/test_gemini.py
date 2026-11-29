"""
Tests for simpletool.providers.gemini (GeminiProvider — google-genai SDK).
Covers tool-call history ID/role preservation (M2.1 Fix A) and client ownership (M2.1 Fix B).
"""
import asyncio
from types import SimpleNamespace

import pytest

from simpletool.providers.errors import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderResponseError,
    UnsupportedProviderFeatureError,
)
from simpletool.providers.gemini import GeminiProvider
from simpletool.providers.models import ChatMessage, ChatRequest, ToolCall, ToolDefinition


class _FakeAuthError(Exception):
    status_code = 403


class _FakeQuotaError(Exception):
    status_code = 429


def _sample_tool_def() -> ToolDefinition:
    return ToolDefinition(
        name="get_price",
        description="Get item price",
        parameters={"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]},
    )


def test_gemini_sync_mapping_preserves_ids_tool_role_and_disables_auto_calling():
    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                model_version="gemini-test-1",
                candidates=[
                    SimpleNamespace(
                        finish_reason="STOP",
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(text="Looking up prices...", function_call=None),
                                SimpleNamespace(text=None, function_call=SimpleNamespace(id=None, name="get_price", args={"sku": "A1"})),
                                SimpleNamespace(text=None, function_call=SimpleNamespace(id="gem_2", name="get_price", args={"sku": "B2"})),
                            ]
                        ),
                    )
                ],
                usage_metadata=SimpleNamespace(prompt_token_count=14, candidates_token_count=9, total_token_count=23),
            )

    provider = GeminiProvider(client=SimpleNamespace(models=FakeModels()))
    req = ChatRequest(
        model="gemini-test",
        messages=[
            ChatMessage(role="system", content="Be precise."),
            ChatMessage(role="user", content="Prices for A1 and B2"),
            ChatMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(id="call_a", name="get_price", arguments={"sku": "A1"}),
                    ToolCall(id="call_b", name="get_price", arguments={"sku": "B2"}),
                ],
            ),
            ChatMessage(role="tool", content='{"price": 10}', tool_call_id="call_a"),
            ChatMessage(role="tool", content='{"price": 20}', tool_call_id="call_b", tool_name="get_price"),
        ],
        tools=[_sample_tool_def()],
        tool_choice="auto",
        temperature=0.1,
        max_output_tokens=300,
    )

    resp = provider.generate(req)
    assert captured["config"]["automatic_function_calling"] == {"disable": True}
    assert captured["config"]["system_instruction"] == "Be precise."
    assert captured["config"]["tools"][0]["function_declarations"][0]["name"] == "get_price"
    assert captured["config"]["tool_config"]["function_calling_config"]["mode"] == "AUTO"

    # Assistant function_call parts preserve original IDs for same tool name
    model_turn = captured["contents"][1]
    assert model_turn["role"] == "model"
    assert model_turn["parts"][0]["function_call"] == {"id": "call_a", "name": "get_price", "args": {"sku": "A1"}}
    assert model_turn["parts"][1]["function_call"] == {"id": "call_b", "name": "get_price", "args": {"sku": "B2"}}

    # Tool result turn uses role='tool', preserves IDs, names, payloads, and deterministic order
    tool_turn = captured["contents"][2]
    assert tool_turn["role"] == "tool"
    assert len(tool_turn["parts"]) == 2
    assert tool_turn["parts"][0]["function_response"] == {"id": "call_a", "name": "get_price", "response": {"price": 10}}
    assert tool_turn["parts"][1]["function_response"] == {"id": "call_b", "name": "get_price", "response": {"price": 20}}

    assert resp.provider == "gemini"
    assert resp.content == "Looking up prices..."
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].id.startswith("gemini_call_")
    assert resp.tool_calls[1].id == "gem_2"
    assert resp.finish_reason == "tool_calls"
    assert resp.usage is not None and resp.usage.total_tokens == 23


def test_gemini_generated_internal_id_survives_full_roundtrip():
    calls = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append(contents)
            if len(calls) == 1:
                return SimpleNamespace(
                    model_version="gemini-test",
                    candidates=[
                        SimpleNamespace(
                            finish_reason="STOP",
                            content=SimpleNamespace(
                                parts=[SimpleNamespace(text=None, function_call=SimpleNamespace(id=None, name="get_price", args={"sku": "Z9"}))]
                            ),
                        )
                    ],
                )
            return SimpleNamespace(
                model_version="gemini-test",
                candidates=[
                    SimpleNamespace(
                        finish_reason="STOP",
                        content=SimpleNamespace(parts=[SimpleNamespace(text="Price is $9", function_call=None)]),
                    )
                ],
            )

    provider = GeminiProvider(client=SimpleNamespace(models=FakeModels()))
    history = [ChatMessage(role="user", content="Price of Z9?")]
    r1 = provider.generate(ChatRequest(model="gemini-test", messages=history, tools=[_sample_tool_def()]))
    generated_id = r1.tool_calls[0].id
    assert generated_id.startswith("gemini_call_")

    history.append(ChatMessage(role="assistant", tool_calls=r1.tool_calls))
    history.append(ChatMessage(role="tool", content='{"price": 9}', tool_call_id=generated_id, tool_name="get_price"))
    r2 = provider.generate(ChatRequest(model="gemini-test", messages=history, tools=[_sample_tool_def()]))
    assert r2.content == "Price is $9"

    # Both model function_call and tool function_response carry the exact generated_id
    second_contents = calls[1]
    assert second_contents[1]["parts"][0]["function_call"]["id"] == generated_id
    assert second_contents[2]["role"] == "tool"
    assert second_contents[2]["parts"][0]["function_response"]["id"] == generated_id


@pytest.mark.asyncio
async def test_gemini_client_ownership_injected_and_internal_lifecycle(monkeypatch):
    def make_tracked_client():
        counters = {"sync_close": 0, "aio_aclose": 0}

        class FakeAioModels:
            async def generate_content(self, *, model, contents, config):
                return SimpleNamespace(
                    model_version="gemini-test",
                    candidates=[SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[SimpleNamespace(text="async ok", function_call=None)]))],
                )

        class FakeModels:
            def generate_content(self, *, model, contents, config):
                return SimpleNamespace(
                    model_version="gemini-test",
                    candidates=[SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[SimpleNamespace(text="sync ok", function_call=None)]))],
                )

        async def _aclose():
            counters["aio_aclose"] += 1

        def _close():
            counters["sync_close"] += 1

        client = SimpleNamespace(
            models=FakeModels(),
            close=_close,
            aio=SimpleNamespace(models=FakeAioModels(), aclose=_aclose),
        )
        return client, counters

    req = ChatRequest(model="gemini-test", messages=[ChatMessage(role="user", content="hi")])

    # 1 & 2) Caller-injected sync client used for BOTH generate() and agenerate() must NEVER be closed
    inj_sync, c_inj_sync = make_tracked_client()
    p1 = GeminiProvider(client=inj_sync)
    assert p1.generate(req).content == "sync ok"
    assert (await p1.agenerate(req)).content == "async ok"
    p1.close()
    await p1.aclose()
    p1.close()
    await p1.aclose()
    assert c_inj_sync == {"sync_close": 0, "aio_aclose": 0}

    # 3) Caller-injected async client must NEVER be closed
    inj_async, c_inj_async = make_tracked_client()
    p2 = GeminiProvider(async_client=inj_async)
    assert (await p2.agenerate(req)).content == "async ok"
    await p2.aclose()
    await p2.aclose()
    assert c_inj_async == {"sync_close": 0, "aio_aclose": 0}

    # 4, 5, 6) Internally created default client IS closed once (idempotent) for mixed sync/async usage
    internal_client, c_internal = make_tracked_client()
    p3 = GeminiProvider()
    monkeypatch.setattr(p3, "_import_sdk", lambda: SimpleNamespace(Client=lambda **kw: internal_client))
    assert p3.generate(req).content == "sync ok"
    assert (await p3.agenerate(req)).content == "async ok"
    p3.close()
    p3.close()
    await p3.aclose()
    await p3.aclose()
    assert c_internal == {"sync_close": 1, "aio_aclose": 1}

    # 7) Cleanup failure still clears ownership/closed state so retries don't double-close
    fail_calls = []

    def failing_close():
        fail_calls.append(1)
        raise RuntimeError("close failed")

    bad_client = SimpleNamespace(models=internal_client.models, close=failing_close)
    p4 = GeminiProvider()
    monkeypatch.setattr(p4, "_import_sdk", lambda: SimpleNamespace(Client=lambda **kw: bad_client))
    p4.generate(req)
    with pytest.raises(RuntimeError, match="close failed"):
        p4.close()
    # Second close is idempotent no-op
    p4.close()
    assert len(fail_calls) == 1


@pytest.mark.asyncio
async def test_gemini_async_generation_and_cancellation():
    class FakeAioModels:
        async def generate_content(self, *, model, contents, config):
            return SimpleNamespace(
                model_version="gemini-test-async",
                candidates=[
                    SimpleNamespace(
                        finish_reason="MAX_TOKENS",
                        content=SimpleNamespace(parts=[SimpleNamespace(text="Partial", function_call=None)]),
                    )
                ],
                usage_metadata=SimpleNamespace(prompt_token_count=8, candidates_token_count=20, total_token_count=28),
            )

    provider = GeminiProvider(async_client=SimpleNamespace(aio=SimpleNamespace(models=FakeAioModels())))
    resp = await provider.agenerate(ChatRequest(model="gemini-test", messages=[ChatMessage(role="user", content="hi")]))
    assert resp.content == "Partial"
    assert resp.finish_reason == "length"

    class SlowAioModels:
        async def generate_content(self, **kwargs):
            await asyncio.sleep(5)

    slow_p = GeminiProvider(async_client=SimpleNamespace(aio=SimpleNamespace(models=SlowAioModels())))
    task = asyncio.create_task(slow_p.agenerate(ChatRequest(model="gemini-test", messages=[ChatMessage(role="user", content="hi")])))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_gemini_errors_missing_tool_name_malformed_and_override_guard():
    req = ChatRequest(model="gemini-test", messages=[ChatMessage(role="user", content="hi")])

    for exc, expected_cls in (
        (_FakeAuthError("forbidden"), ProviderAuthenticationError),
        (_FakeQuotaError("quota exceeded"), ProviderRateLimitError),
        (ConnectionError("unreachable"), ProviderConnectionError),
    ):
        class ErrModels:
            def __init__(self, e):
                self._e = e

            def generate_content(self, **kwargs):
                raise self._e

        p = GeminiProvider(client=SimpleNamespace(models=ErrModels(exc)))
        with pytest.raises(expected_cls):
            p.generate(req)

    p_noop = GeminiProvider(client=SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: None)))
    with pytest.raises(ProviderConfigurationError, match="tool_name"):
        p_noop.generate(
            ChatRequest(
                model="gemini-test",
                messages=[ChatMessage(role="tool", content="ok", tool_call_id="orphan_id")],
            )
        )

    with pytest.raises(ProviderResponseError):
        p_noop.generate(req)

    with pytest.raises(UnsupportedProviderFeatureError):
        p_noop.generate(
            ChatRequest(
                model="gemini-test",
                messages=[ChatMessage(role="user", content="hi")],
                provider_options={"automatic_function_calling": {"disable": False}},
            )
        )
