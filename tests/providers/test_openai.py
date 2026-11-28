"""
Tests for simpletool.providers.openai (OpenAIProvider — Responses API).
"""
import asyncio
from types import SimpleNamespace

import pytest

from simpletool.providers.errors import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderResponseError,
    UnsupportedProviderFeatureError,
)
from simpletool.providers.models import ChatMessage, ChatRequest, ToolCall, ToolDefinition
from simpletool.providers.openai import OpenAIProvider


class _FakeAuthError(Exception):
    status_code = 401


class _FakeRateLimitError(Exception):
    status_code = 429


def _sample_tool_def() -> ToolDefinition:
    return ToolDefinition(
        name="lookup",
        description="Look up a key",
        parameters={"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    )


def test_openai_sync_mapping_tool_calls_history_usage_and_finish_reason():
    captured = {}

    class FakeResponses:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                model="gpt-test",
                status="completed",
                output=[
                    SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="Checking...")]),
                    SimpleNamespace(type="function_call", call_id="fc_1", name="lookup", arguments='{"key": "a"}'),
                    SimpleNamespace(type="function_call", call_id="fc_2", name="lookup", arguments='{"key": "b"}'),
                ],
                usage=SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30),
            )

    fake_client = SimpleNamespace(responses=FakeResponses(), closed=False, close=lambda: None)
    provider = OpenAIProvider(client=fake_client)

    req = ChatRequest(
        model="gpt-test",
        messages=[
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Find a and b"),
            ChatMessage(role="assistant", tool_calls=[ToolCall(id="prev_1", name="lookup", arguments={"key": "z"})]),
            ChatMessage(role="tool", content='[{"type":"text","text":"ok"}]', tool_call_id="prev_1", tool_name="lookup"),
        ],
        tools=[_sample_tool_def()],
        tool_choice="auto",
        temperature=0.2,
        max_output_tokens=256,
        provider_options={"store": False},
    )

    resp = provider.generate(req)
    assert captured["instructions"] == "Be concise."
    assert captured["store"] is False
    assert captured["tools"][0]["type"] == "function"
    assert any(i.get("type") == "function_call" and i["call_id"] == "prev_1" for i in captured["input"])
    assert any(i.get("type") == "function_call_output" and i["call_id"] == "prev_1" for i in captured["input"])

    assert resp.provider == "openai"
    assert resp.content == "Checking..."
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].id == "fc_1"
    assert resp.tool_calls[0].arguments == {"key": "a"}
    assert resp.tool_calls[1].id == "fc_2"
    assert resp.finish_reason == "tool_calls"
    assert resp.usage is not None and resp.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_openai_async_generation_and_cancellation():
    class FakeAsyncResponses:
        async def create(self, **kwargs):
            return SimpleNamespace(
                model="gpt-test",
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="Truncated")])],
                usage=SimpleNamespace(input_tokens=5, output_tokens=5, total_tokens=10),
            )

    provider = OpenAIProvider(async_client=SimpleNamespace(responses=FakeAsyncResponses()))
    resp = await provider.agenerate(ChatRequest(model="gpt-test", messages=[ChatMessage(role="user", content="hi")]))
    assert resp.content == "Truncated"
    assert resp.finish_reason == "length"

    # Cancellation propagates without being swallowed
    class SlowAsyncResponses:
        async def create(self, **kwargs):
            await asyncio.sleep(5)

    slow_provider = OpenAIProvider(async_client=SimpleNamespace(responses=SlowAsyncResponses()))
    task = asyncio.create_task(
        slow_provider.agenerate(ChatRequest(model="gpt-test", messages=[ChatMessage(role="user", content="hi")]))
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_openai_error_normalization_malformed_unsupported_and_close():
    req = ChatRequest(model="gpt-test", messages=[ChatMessage(role="user", content="hi")])

    # Auth, rate limit, connection errors
    for exc, expected_cls in (
        (_FakeAuthError("bad key"), ProviderAuthenticationError),
        (_FakeRateLimitError("too many requests"), ProviderRateLimitError),
        (ConnectionError("network down"), ProviderConnectionError),
    ):
        class ErrResp:
            def __init__(self, e):
                self._e = e

            def create(self, **kwargs):
                raise self._e

        p = OpenAIProvider(client=SimpleNamespace(responses=ErrResp(exc)))
        with pytest.raises(expected_cls):
            p.generate(req)

    # Malformed JSON arguments in function_call
    bad_resp = SimpleNamespace(
        model="gpt-test",
        status="completed",
        output=[SimpleNamespace(type="function_call", call_id="c1", name="lookup", arguments="{bad json")],
    )
    p_bad = OpenAIProvider(client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: bad_resp)))
    with pytest.raises(ProviderResponseError):
        p_bad.generate(req)

    # Unsupported tool_choice='required' without tools
    with pytest.raises(UnsupportedProviderFeatureError):
        p_bad.generate(ChatRequest(model="gpt-test", messages=[ChatMessage(role="user", content="hi")], tool_choice="required"))

    # Injected client is NOT closed by provider.close()
    closed_calls = []
    injected = SimpleNamespace(close=lambda: closed_calls.append(1))
    p_inj = OpenAIProvider(client=injected)
    p_inj.close()
    p_inj.close()
    assert closed_calls == []
