"""
Tests for simpletool.providers.anthropic (AnthropicProvider — Messages API).
"""
import asyncio
from types import SimpleNamespace

import pytest

from simpletool.providers.anthropic import AnthropicProvider
from simpletool.providers.errors import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderResponseError,
    UnsupportedProviderFeatureError,
)
from simpletool.providers.models import ChatMessage, ChatRequest, ToolCall, ToolDefinition


class _FakeAuthError(Exception):
    status_code = 401


class _FakeRateLimitError(Exception):
    status_code = 429


def _sample_tool_def() -> ToolDefinition:
    return ToolDefinition(
        name="search",
        description="Search documents",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
    )


def test_anthropic_sync_mapping_text_and_multiple_tool_uses():
    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                model="claude-test",
                stop_reason="tool_use",
                content=[
                    SimpleNamespace(type="text", text="Let me search both."),
                    SimpleNamespace(type="tool_use", id="toolu_1", name="search", input={"q": "alpha"}),
                    SimpleNamespace(type="tool_use", id="toolu_2", name="search", input={"q": "beta"}),
                ],
                usage=SimpleNamespace(input_tokens=18, output_tokens=12),
            )

    provider = AnthropicProvider(client=SimpleNamespace(messages=FakeMessages()))
    req = ChatRequest(
        model="claude-test",
        messages=[
            ChatMessage(role="system", content="System prompt"),
            ChatMessage(role="user", content="Search alpha and beta"),
            ChatMessage(role="assistant", content="Running", tool_calls=[ToolCall(id="t0", name="search", arguments={"q": "old"})]),
            ChatMessage(role="tool", content="res1", tool_call_id="t0", tool_name="search"),
            ChatMessage(role="tool", content="res2", tool_call_id="t0b", tool_name="search"),
        ],
        tools=[_sample_tool_def()],
        tool_choice="required",
        temperature=0.3,
        max_output_tokens=512,
    )

    resp = provider.generate(req)
    assert captured["system"] == "System prompt"
    assert captured["max_tokens"] == 512
    assert captured["tool_choice"] == {"type": "any"}
    assert captured["tools"][0]["input_schema"]["type"] == "object"
    # Consecutive tool results merged into a single user message
    assert captured["messages"][-1]["role"] == "user"
    assert len(captured["messages"][-1]["content"]) == 2

    assert resp.provider == "anthropic"
    assert resp.content == "Let me search both."
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].id == "toolu_1"
    assert resp.tool_calls[1].arguments == {"q": "beta"}
    assert resp.finish_reason == "tool_calls"
    assert resp.usage is not None and resp.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_anthropic_async_generation_and_cancellation():
    class FakeAsyncMessages:
        async def create(self, **kwargs):
            return SimpleNamespace(
                model="claude-test",
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="All done.")],
                usage=SimpleNamespace(input_tokens=10, output_tokens=4),
            )

    provider = AnthropicProvider(async_client=SimpleNamespace(messages=FakeAsyncMessages()))
    resp = await provider.agenerate(ChatRequest(model="claude-test", messages=[ChatMessage(role="user", content="hi")]))
    assert resp.content == "All done."
    assert resp.finish_reason == "stop"

    class SlowAsyncMessages:
        async def create(self, **kwargs):
            await asyncio.sleep(5)

    slow_p = AnthropicProvider(async_client=SimpleNamespace(messages=SlowAsyncMessages()))
    task = asyncio.create_task(slow_p.agenerate(ChatRequest(model="claude-test", messages=[ChatMessage(role="user", content="hi")])))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_anthropic_errors_malformed_unsupported_and_close():
    req = ChatRequest(model="claude-test", messages=[ChatMessage(role="user", content="hi")])

    for exc, expected_cls in (
        (_FakeAuthError("invalid key"), ProviderAuthenticationError),
        (_FakeRateLimitError("rate limited"), ProviderRateLimitError),
        (TimeoutError("timed out"), ProviderConnectionError),
    ):
        class ErrMsgs:
            def __init__(self, e):
                self._e = e

            def create(self, **kwargs):
                raise self._e

        p = AnthropicProvider(client=SimpleNamespace(messages=ErrMsgs(exc)))
        with pytest.raises(expected_cls):
            p.generate(req)

    # Malformed response missing content list
    p_bad = AnthropicProvider(client=SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(content=None))))
    with pytest.raises(ProviderResponseError):
        p_bad.generate(req)

    # Unsupported tool_choice='required' without tools
    with pytest.raises(UnsupportedProviderFeatureError):
        p_bad.generate(ChatRequest(model="claude-test", messages=[ChatMessage(role="user", content="hi")], tool_choice="required"))

    # Caller-injected client not closed
    closed = []
    p_inj = AnthropicProvider(client=SimpleNamespace(close=lambda: closed.append(1)))
    p_inj.close()
    assert closed == []
