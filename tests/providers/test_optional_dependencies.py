"""
Tests for optional provider SDK dependencies and full mocked sync/async round-trips.
"""
from types import SimpleNamespace
from typing import Sequence

import pytest
from pydantic import Field

import simpletool
from simpletool import (
    AsyncSimpleTool,
    SimpleInputModel,
    SimpleTool,
    TextContent,
    ToolExecutor,
    ToolRegistry,
)
from simpletool.providers import (
    ChatMessage,
    ChatRequest,
    ProviderDependencyError,
    ToolCallDispatcher,
    base as provider_base,
)
from simpletool.providers.anthropic import AnthropicProvider
from simpletool.providers.gemini import GeminiProvider
from simpletool.providers.ollama import OllamaProvider
from simpletool.providers.openai import OpenAIProvider


@pytest.mark.parametrize(
    "provider_cls,blocked_mod,expected_extra",
    [
        (OpenAIProvider, "openai", "openai"),
        (AnthropicProvider, "anthropic", "anthropic"),
        (GeminiProvider, "google.genai", "gemini"),
        (OllamaProvider, "ollama", "ollama"),
    ],
)
def test_missing_optional_sdk_raises_provider_dependency_error(monkeypatch, provider_cls, blocked_mod, expected_extra):
    real_import_module = provider_base.importlib.import_module

    def fake_import_module(name, package=None):
        if name == blocked_mod or name.startswith(blocked_mod + "."):
            raise ModuleNotFoundError(f"Simulated missing package: {name}")
        return real_import_module(name, package)

    monkeypatch.setattr(provider_base.importlib, "import_module", fake_import_module)

    # Constructing the provider does not fail at init (lazy client creation)
    provider = provider_cls()
    req = ChatRequest(model="test-model", messages=[ChatMessage(role="user", content="hello")])

    with pytest.raises(ProviderDependencyError) as exc_info:
        provider.generate(req)
    assert expected_extra in str(exc_info.value)
    assert f"simpletool[{expected_extra}]" in str(exc_info.value)


def test_base_imports_do_not_require_provider_sdks():
    assert hasattr(simpletool, "SimpleTool")
    assert hasattr(simpletool, "ToolRegistry")
    assert hasattr(simpletool, "ToolExecutor")


class _GreetInput(SimpleInputModel):
    name: str = Field(description="Person to greet")


class _SyncGreetTool(SimpleTool):
    name = "greet"
    description = "Greet a person"
    input_model = _GreetInput

    def run(self, arguments: _GreetInput) -> Sequence[TextContent]:
        return [TextContent(text=f"Hello, {arguments.name}!")]


class _AsyncGreetTool(AsyncSimpleTool):
    name = "greet_async"
    description = "Asynchronously greet a person"
    input_model = _GreetInput

    async def run(self, arguments: _GreetInput) -> Sequence[TextContent]:
        return [TextContent(text=f"Hello async, {arguments.name}!")]


def test_full_mocked_sync_roundtrip_with_openai_and_dispatcher():
    registry = ToolRegistry()
    registry.register(_SyncGreetTool())
    dispatcher = ToolCallDispatcher(registry=registry, executor=ToolExecutor(registry))
    defs = dispatcher.get_tool_definitions()

    calls = []

    class FakeResponses:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return SimpleNamespace(
                    model="gpt-test",
                    status="completed",
                    output=[
                        SimpleNamespace(
                            type="function_call",
                            call_id="call_greet_1",
                            name="greet",
                            arguments='{"name": "Ada"}',
                        )
                    ],
                    usage=SimpleNamespace(input_tokens=12, output_tokens=8, total_tokens=20),
                )
            return SimpleNamespace(
                model="gpt-test",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="Greeting sent: Hello, Ada!")],
                    )
                ],
                usage=SimpleNamespace(input_tokens=25, output_tokens=6, total_tokens=31),
            )

    provider = OpenAIProvider(client=SimpleNamespace(responses=FakeResponses()))

    history = [ChatMessage(role="user", content="Please greet Ada")]
    first_resp = provider.generate(ChatRequest(model="gpt-test", messages=history, tools=defs))
    assert first_resp.finish_reason == "tool_calls"
    assert len(first_resp.tool_calls) == 1

    tool_result = dispatcher.execute(first_resp.tool_calls[0], allowed_tools=defs)
    assert tool_result.is_error is False

    history.append(ChatMessage(role="assistant", content=first_resp.content, tool_calls=first_resp.tool_calls))
    history.append(tool_result.to_message())

    final_resp = provider.generate(ChatRequest(model="gpt-test", messages=history, tools=defs))
    assert final_resp.finish_reason == "stop"
    assert final_resp.content == "Greeting sent: Hello, Ada!"
    assert len(calls) == 2
    assert any(item.get("type") == "function_call_output" for item in calls[1]["input"])


@pytest.mark.asyncio
async def test_full_mocked_async_roundtrip_with_anthropic_and_dispatcher():
    registry = ToolRegistry()
    registry.register(_AsyncGreetTool())
    dispatcher = ToolCallDispatcher(registry=registry, executor=ToolExecutor(registry))
    defs = dispatcher.get_tool_definitions()

    calls = []

    class FakeAsyncMessages:
        async def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return SimpleNamespace(
                    model="claude-test",
                    stop_reason="tool_use",
                    content=[
                        SimpleNamespace(
                            type="tool_use",
                            id="toolu_1",
                            name="greet_async",
                            input={"name": "Grace"},
                        )
                    ],
                    usage=SimpleNamespace(input_tokens=15, output_tokens=9),
                )
            return SimpleNamespace(
                model="claude-test",
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="Done: Hello async, Grace!")],
                usage=SimpleNamespace(input_tokens=30, output_tokens=7),
            )

    provider = AnthropicProvider(async_client=SimpleNamespace(messages=FakeAsyncMessages()))

    history = [ChatMessage(role="user", content="Greet Grace")]
    first_resp = await provider.agenerate(ChatRequest(model="claude-test", messages=history, tools=defs))
    assert first_resp.finish_reason == "tool_calls"

    tool_result = await dispatcher.execute_async(first_resp.tool_calls[0], allowed_tools=defs)
    assert tool_result.is_error is False

    history.append(ChatMessage(role="assistant", content=first_resp.content, tool_calls=first_resp.tool_calls))
    history.append(tool_result.to_message())

    final_resp = await provider.agenerate(ChatRequest(model="claude-test", messages=history, tools=defs))
    assert final_resp.finish_reason == "stop"
    assert final_resp.content == "Done: Hello async, Grace!"
    assert len(calls) == 2
