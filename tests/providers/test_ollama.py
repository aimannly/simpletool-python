"""
Tests for simpletool.providers.ollama (OllamaProvider — official Ollama SDK).
"""
import asyncio
from types import SimpleNamespace

import pytest

from simpletool.providers.errors import (
    ProviderAPIError,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderResponseError,
    UnsupportedProviderFeatureError,
)
from simpletool.providers.models import ChatMessage, ChatRequest, ToolCall, ToolDefinition
from simpletool.providers.ollama import OllamaProvider


class _FakeStatusError(Exception):
    def __init__(self, msg: str, status_code: int):
        super().__init__(msg)
        self.status_code = status_code


def _sample_tool_def() -> ToolDefinition:
    return ToolDefinition(
        name="calc",
        description="Calculate expression",
        parameters={"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]},
    )


def test_ollama_sync_mapping_tool_calls_history_and_usage():
    captured = {}

    class FakeClient:
        def chat(self, **kwargs):
            captured.update(kwargs)
            return {
                "model": "llama-test",
                "done_reason": "stop",
                "prompt_eval_count": 22,
                "eval_count": 11,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "calc", "arguments": {"expr": "2+2"}}},
                        {"id": "ol_2", "function": {"name": "calc", "arguments": '{"expr": "3+3"}'}},
                    ],
                },
            }

    provider = OllamaProvider(host="http://localhost:11434", client=FakeClient())
    req = ChatRequest(
        model="llama-test",
        messages=[
            ChatMessage(role="system", content="Use calc."),
            ChatMessage(role="user", content="Compute 2+2 and 3+3"),
            ChatMessage(role="assistant", tool_calls=[ToolCall(id="c0", name="calc", arguments={"expr": "1+1"})]),
            ChatMessage(role="tool", content="2", tool_call_id="c0", tool_name="calc"),
        ],
        tools=[_sample_tool_def()],
        tool_choice="auto",
        temperature=0.0,
        max_output_tokens=128,
    )

    resp = provider.generate(req)
    assert captured["stream"] is False
    assert captured["options"] == {"temperature": 0.0, "num_predict": 128}
    assert captured["tools"][0]["function"]["name"] == "calc"
    assert captured["messages"][-1]["role"] == "tool"
    assert captured["messages"][-1]["tool_name"] == "calc"

    assert resp.provider == "ollama"
    assert resp.content is None
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].id.startswith("ollama_call_")
    assert resp.tool_calls[0].arguments == {"expr": "2+2"}
    assert resp.tool_calls[1].id == "ol_2"
    assert resp.tool_calls[1].arguments == {"expr": "3+3"}
    assert resp.finish_reason == "tool_calls"
    assert resp.usage is not None and resp.usage.total_tokens == 33


@pytest.mark.asyncio
async def test_ollama_async_generation_tool_choice_none_and_cancellation():
    captured = {}

    class FakeAsyncClient:
        async def chat(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                model="llama-test",
                done_reason="stop",
                prompt_eval_count=7,
                eval_count=3,
                message=SimpleNamespace(role="assistant", content="Hello from Ollama!", tool_calls=None),
            )

    provider = OllamaProvider(async_client=FakeAsyncClient())
    req = ChatRequest(
        model="llama-test",
        messages=[ChatMessage(role="user", content="hi")],
        tools=[_sample_tool_def()],
        tool_choice="none",
    )
    resp = await provider.agenerate(req)
    assert "tools" not in captured
    assert resp.content == "Hello from Ollama!"
    assert resp.finish_reason == "stop"

    # Cancellation propagates
    class SlowAsyncClient:
        async def chat(self, **kwargs):
            await asyncio.sleep(5)

    slow_p = OllamaProvider(async_client=SlowAsyncClient())
    task = asyncio.create_task(slow_p.agenerate(ChatRequest(model="llama-test", messages=[ChatMessage(role="user", content="hi")])))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_ollama_errors_model_not_found_unsupported_required_and_close():
    req = ChatRequest(model="missing-model", messages=[ChatMessage(role="user", content="hi")])

    # Model not found (404), auth (401), rate limit (429), connection error
    for exc, expected_cls in (
        (_FakeStatusError("model 'missing-model' not found", 404), ProviderAPIError),
        (_FakeStatusError("unauthorized", 401), ProviderAuthenticationError),
        (_FakeStatusError("rate limit", 429), ProviderRateLimitError),
        (ConnectionError("connection refused"), ProviderConnectionError),
    ):
        class ErrClient:
            def __init__(self, e):
                self._e = e

            def chat(self, **kwargs):
                raise self._e

        p = OllamaProvider(client=ErrClient(exc))
        with pytest.raises(expected_cls):
            p.generate(req)

    # Unsupported tool_choice='required' rejected explicitly
    p_ok = OllamaProvider(client=SimpleNamespace(chat=lambda **kw: {"message": {"content": "ok"}}))
    with pytest.raises(UnsupportedProviderFeatureError, match="tool_choice='required'"):
        p_ok.generate(
            ChatRequest(
                model="llama-test",
                messages=[ChatMessage(role="user", content="hi")],
                tools=[_sample_tool_def()],
                tool_choice="required",
            )
        )

    # Malformed response missing 'message'
    p_bad = OllamaProvider(client=SimpleNamespace(chat=lambda **kw: {}))
    with pytest.raises(ProviderResponseError):
        p_bad.generate(req)

    # Caller-injected client is NOT closed
    closed = []
    p_inj = OllamaProvider(client=SimpleNamespace(close=lambda: closed.append(1)))
    p_inj.close()
    assert closed == []
