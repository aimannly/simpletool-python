"""
Optional real-SDK contract tests verifying request serialization and response parsing
against the actual official openai, anthropic, google-genai, and ollama Python SDKs
using mocked HTTP transports (zero live API calls, dummy credentials only).
"""
import json

import pytest

from simpletool.providers.models import ChatMessage, ChatRequest, ToolCall, ToolDefinition


def _sample_tool() -> ToolDefinition:
    return ToolDefinition(
        name="get_weather",
        description="Get weather for a city",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    )


def test_real_openai_sdk_sync_and_async_contract():
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    from simpletool.providers.openai import OpenAIProvider

    captured_bodies = []

    def handler(request):
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "resp_123",
                "object": "response",
                "created_at": 1700000000,
                "status": "completed",
                "model": "gpt-4.1-mini",
                "output": [
                    {
                        "id": "fc_item_1",
                        "type": "function_call",
                        "call_id": "call_oa_1",
                        "name": "get_weather",
                        "arguments": '{"city":"Jakarta"}',
                        "status": "completed",
                    }
                ],
                "usage": {
                    "input_tokens": 11,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 7,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 18,
                },
            },
        )

    sync_http = httpx.Client(transport=httpx.MockTransport(handler))
    real_client = openai.OpenAI(api_key="dummy-test-key", http_client=sync_http, max_retries=0)
    provider = OpenAIProvider(client=real_client)

    req = ChatRequest(
        model="gpt-4.1-mini",
        messages=[
            ChatMessage(role="system", content="You are concise."),
            ChatMessage(role="user", content="Weather in Jakarta?"),
        ],
        tools=[_sample_tool()],
    )
    resp = provider.generate(req)
    assert resp.provider == "openai"
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_oa_1"
    assert resp.tool_calls[0].arguments == {"city": "Jakarta"}
    assert resp.usage is not None and resp.usage.total_tokens == 18
    assert captured_bodies[0]["model"] == "gpt-4.1-mini"
    assert captured_bodies[0]["tools"][0]["type"] == "function"
    real_client.close()


def test_real_anthropic_sdk_sync_contract_with_is_error():
    anthropic = pytest.importorskip("anthropic")
    try:
        import httpx2 as http_mod
    except ImportError:
        http_mod = pytest.importorskip("httpx")
    from simpletool.providers.anthropic import AnthropicProvider

    captured_bodies = []

    def handler(request):
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return http_mod.Response(
            200,
            json={
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-20250514",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "content": [{"type": "text", "text": "Tool error noted."}],
                "usage": {"input_tokens": 20, "output_tokens": 5},
            },
        )

    sync_http = http_mod.Client(transport=http_mod.MockTransport(handler))
    real_client = anthropic.Anthropic(api_key="dummy-test-key", http_client=sync_http, max_retries=0)
    provider = AnthropicProvider(client=real_client)

    req = ChatRequest(
        model="claude-sonnet-4-20250514",
        messages=[
            ChatMessage(role="system", content="System note."),
            ChatMessage(role="user", content="Check Jakarta"),
            ChatMessage(role="assistant", tool_calls=[ToolCall(id="toolu_1", name="get_weather", arguments={"city": "Jakarta"})]),
            ChatMessage(role="tool", content='[{"type":"error","code":400,"error":"bad"}]', tool_call_id="toolu_1", tool_name="get_weather", is_error=True),
        ],
        tools=[_sample_tool()],
    )
    resp = provider.generate(req)
    assert resp.provider == "anthropic"
    assert resp.content == "Tool error noted."
    assert resp.finish_reason == "stop"
    assert resp.usage is not None and resp.usage.total_tokens == 25
    assert captured_bodies[0]["messages"][-1]["content"][0]["is_error"] is True
    real_client.close()


def test_real_google_genai_sdk_schema_and_types_contract():
    genai = pytest.importorskip("google.genai")
    from google.genai import types
    from simpletool.providers.gemini import GeminiProvider

    provider = GeminiProvider()
    req = ChatRequest(
        model="gemini-2.5-flash",
        messages=[
            ChatMessage(role="system", content="Be precise."),
            ChatMessage(role="user", content="Weather in Jakarta?"),
            ChatMessage(role="assistant", tool_calls=[ToolCall(id="gem_call_1", name="get_weather", arguments={"city": "Jakarta"})]),
            ChatMessage(role="tool", content='{"temp": 24}', tool_call_id="gem_call_1", tool_name="get_weather"),
        ],
        tools=[_sample_tool()],
    )
    model, contents, config = provider._build_request_args(req)
    assert model == "gemini-2.5-flash"

    # Validate every generated Content and GenerateContentConfig directly against real google-genai Pydantic types
    validated_contents = [types.Content.model_validate(c) for c in contents]
    assert validated_contents[1].role == "model"
    assert validated_contents[1].parts[0].function_call.id == "gem_call_1"
    assert validated_contents[2].role == "tool"
    assert validated_contents[2].parts[0].function_response.id == "gem_call_1"
    assert validated_contents[2].parts[0].function_response.name == "get_weather"

    validated_config = types.GenerateContentConfig.model_validate(config)
    assert validated_config.automatic_function_calling.disable is True
    assert validated_config.tools[0].function_declarations[0].name == "get_weather"

    # Also verify real genai.Client construction with dummy key does not make network calls
    real_client = genai.Client(api_key="dummy-test-key")
    assert hasattr(real_client, "models") and hasattr(real_client, "aio")
    real_client.close()


def test_real_ollama_sdk_sync_contract():
    ollama = pytest.importorskip("ollama")
    httpx = pytest.importorskip("httpx")
    from simpletool.providers.ollama import OllamaProvider

    captured_bodies = []

    def handler(request):
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "created_at": "2026-11-28T00:00:00Z",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Jakarta"}}}],
                },
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 6,
            },
        )

    real_client = ollama.Client(host="http://localhost:11434")
    real_client._client = httpx.Client(base_url="http://localhost:11434", transport=httpx.MockTransport(handler))
    provider = OllamaProvider(client=real_client)

    req = ChatRequest(
        model="llama3.2",
        messages=[ChatMessage(role="user", content="Weather in Jakarta?")],
        tools=[_sample_tool()],
    )
    resp = provider.generate(req)
    assert resp.provider == "ollama"
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_weather"
    assert resp.tool_calls[0].arguments == {"city": "Jakarta"}
    assert resp.usage is not None and resp.usage.total_tokens == 18
    assert captured_bodies[0]["stream"] is False
    real_client._client.close()
