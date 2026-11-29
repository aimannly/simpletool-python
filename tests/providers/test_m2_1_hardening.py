"""
Regression tests for Fix C (is_error propagation), Fix D (README Python examples),
and JSON Schema compatibility across all four provider adapters.
"""
import asyncio
import enum
import pathlib
import re
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Union

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError

from simpletool import (
    SimpleInputModel,
    SimpleTool,
    TextContent,
    ToolExecutor,
    ToolRegistry,
)
from simpletool.providers import (
    ChatMessage,
    ChatRequest,
    ToolCall,
    ToolCallDispatcher,
    create_tool_definitions,
)
from simpletool.providers.anthropic import AnthropicProvider
from simpletool.providers.gemini import GeminiProvider
from simpletool.providers.ollama import OllamaProvider
from simpletool.providers.openai import OpenAIProvider


# ---------------------------------------------------------------------------
# Fix C: Error Result Propagation Tests
# ---------------------------------------------------------------------------

class _StrictIntInput(SimpleInputModel):
    count: int = Field(description="An integer count")


class _StrictIntTool(SimpleTool):
    name = "strict_int"
    description = "Requires an integer count"
    input_model = _StrictIntInput

    def run(self, arguments: _StrictIntInput) -> Sequence[TextContent]:
        return [TextContent(text=str(arguments.count))]


def test_chat_message_is_error_validation_and_anthropic_mapping():
    # is_error is rejected on non-tool roles
    for role in ("system", "user", "assistant"):
        with pytest.raises(PydanticValidationError, match="is_error"):
            ChatMessage(role=role, content="hello", is_error=True)  # type: ignore[arg-type]

    # Dispatcher preserves is_error=False on success and is_error=True on ErrorContent
    registry = ToolRegistry()
    registry.register(_StrictIntTool())
    dispatcher = ToolCallDispatcher(registry=registry, executor=ToolExecutor(registry))
    defs = dispatcher.get_tool_definitions()

    ok_res = dispatcher.execute(ToolCall(id="c_ok", name="strict_int", arguments={"count": 5}), allowed_tools=defs)
    assert ok_res.is_error is False
    ok_msg = ok_res.to_message()
    assert ok_msg.is_error is False

    err_res = dispatcher.execute(ToolCall(id="c_err", name="strict_int", arguments={"count": "bad"}), allowed_tools=defs)
    assert err_res.is_error is True
    err_msg = err_res.to_message()
    assert err_msg.is_error is True

    # Anthropic maps is_error=True onto tool_result and omits it on normal tool_result
    captured = {}

    class FakeAnthropicMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                model="claude-test",
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="Handled")],
                usage=SimpleNamespace(input_tokens=5, output_tokens=3),
            )

    anth = AnthropicProvider(client=SimpleNamespace(messages=FakeAnthropicMessages()))
    anth.generate(
        ChatRequest(
            model="claude-test",
            messages=[
                ChatMessage(role="user", content="Run twice"),
                ChatMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(id="c_ok", name="strict_int", arguments={"count": 5}),
                        ToolCall(id="c_err", name="strict_int", arguments={"count": "bad"}),
                    ],
                ),
                ok_msg,
                err_msg,
            ],
            tools=defs,
        )
    )
    tool_blocks = captured["messages"][-1]["content"]
    assert tool_blocks[0]["tool_use_id"] == "c_ok"
    assert "is_error" not in tool_blocks[0]
    assert tool_blocks[1]["tool_use_id"] == "c_err"
    assert tool_blocks[1]["is_error"] is True

    # Other providers remain backward-compatible with is_error=True ChatMessages
    oa_payload = OpenAIProvider()._build_payload(
        ChatRequest(model="gpt-test", messages=[ChatMessage(role="user", content="x"), err_msg])
    )
    assert oa_payload["input"][-1]["type"] == "function_call_output"

    ol_payload = OllamaProvider()._build_payload(
        ChatRequest(model="llama-test", messages=[ChatMessage(role="user", content="x"), err_msg])
    )
    assert ol_payload["messages"][-1]["role"] == "tool"

    _, gem_contents, _ = GeminiProvider()._build_request_args(
        ChatRequest(model="gemini-test", messages=[ChatMessage(role="user", content="x"), err_msg])
    )
    assert gem_contents[-1]["role"] == "tool"
    assert gem_contents[-1]["parts"][0]["function_response"]["id"] == "c_err"


# ---------------------------------------------------------------------------
# JSON Schema Compatibility Matrix Across All 4 Providers
# ---------------------------------------------------------------------------

class _Priority(str, enum.Enum):
    LOW = "low"
    HIGH = "high"


class _TagItem(BaseModel):
    label: str = Field(description="Tag label")
    weight: float = Field(default=1.0, description="Tag weight")


class _ComplexSchemaInput(SimpleInputModel):
    model_config = ConfigDict(extra="allow")

    title: str = Field(description="Required scalar title")
    notes: Optional[str] = Field(default=None, description="Optional scalar notes")
    priority: _Priority = Field(default=_Priority.LOW, description="Enum priority")
    tags: List[_TagItem] = Field(default_factory=list, description="List of nested Pydantic models")
    identifier: Union[str, int] = Field(description="Union / anyOf field")
    extra_map: Dict[str, str] = Field(default_factory=dict, description="Nested object map")


class _ComplexSchemaTool(SimpleTool):
    name = "complex_schema_tool"
    description = "Tool exercising rich Pydantic v2 JSON Schema features"
    input_model = _ComplexSchemaInput

    def run(self, arguments: _ComplexSchemaInput) -> Sequence[TextContent]:
        return [TextContent(text=arguments.title)]


def test_rich_pydantic_schema_compatibility_across_all_providers():
    registry = ToolRegistry()
    tool = _ComplexSchemaTool()
    original_schema = dict(tool.input_schema)
    registry.register(tool)

    defs = create_tool_definitions(registry)
    assert len(defs) == 1
    params = defs[0].parameters
    assert params["type"] == "object"
    assert "$defs" in params  # Nested Pydantic model + Enum definitions
    assert "anyOf" in params["properties"]["identifier"]
    assert params.get("additionalProperties") is True

    req = ChatRequest(
        model="test-model",
        messages=[ChatMessage(role="user", content="test")],
        tools=defs,
    )

    oa_payload = OpenAIProvider()._build_payload(req)
    assert oa_payload["tools"][0]["parameters"] == params

    anth_payload = AnthropicProvider()._build_payload(req)
    assert anth_payload["tools"][0]["input_schema"] == params

    _, _, gem_config = GeminiProvider()._build_request_args(req)
    assert gem_config["tools"][0]["function_declarations"][0]["parameters"] == params

    ol_payload = OllamaProvider()._build_payload(req)
    assert ol_payload["tools"][0]["function"]["parameters"] == params

    # Registered tool schema was never mutated
    assert tool.input_schema == original_schema


# ---------------------------------------------------------------------------
# Fix D: README.md Python Code Block Compilation & Execution Validation
# ---------------------------------------------------------------------------

def test_readme_python_blocks_compile_and_core_examples_execute():
    readme_path = pathlib.Path(__file__).resolve().parents[2] / "README.md"
    text = readme_path.read_text(encoding="utf-8")

    # Verify restored M0/M1 sections exist
    for heading in (
        "## Basic Synchronous Usage",
        "## Basic Asynchronous Usage",
        "## Core Architecture Integration (M1)",
        "## Input and Output Validation",
        "## JSON Schema Generation",
        "## Error Handling and Cancellation",
        "## Environment Variable Handling",
        "## AI Provider Adapters (M2)",
        "## Current Scope & Limitations",
        "## Running Tests",
        "## License",
    ):
        assert heading in text, f"Missing expected README section: {heading}"

    python_blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(python_blocks) >= 10, "Expected at least 10 Python code blocks in README.md"

    # Every Python code block in README must compile cleanly
    for idx, block in enumerate(python_blocks, 1):
        compile(block, f"README.md#block-{idx}", "exec")

    # Execute the standalone non-network M0/M1 blocks directly
    for idx, block in enumerate(python_blocks, 1):
        if any(tok in block for tok in ("OpenAIProvider()", "GeminiProvider()", "OllamaProvider(")):
            continue
        ns: dict = {"__name__": "__main__"}
        exec(compile(block, f"README.md#exec-block-{idx}", "exec"), ns)

    # Also execute the M2 sync & async provider examples with mocked clients
    sync_m2_block = [b for b in python_blocks if "def run_sync_example" in b][0]
    ns_sync: dict = {}
    exec(compile(sync_m2_block, "README.md#m2-sync", "exec"), ns_sync)

    fake_oa_calls = []

    class FakeOAClient:
        def __init__(self):
            self.responses = SimpleNamespace(create=self._create)
            self.closed = 0

        def _create(self, **kwargs):
            fake_oa_calls.append(kwargs)
            if len(fake_oa_calls) == 1:
                return SimpleNamespace(
                    model="gpt-4.1-mini",
                    status="completed",
                    output=[SimpleNamespace(type="function_call", call_id="c1", name="get_weather", arguments='{"city": "Jakarta"}')],
                )
            return SimpleNamespace(
                model="gpt-4.1-mini",
                status="completed",
                output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="Sunny, 24C in Jakarta")])],
            )

        def close(self):
            self.closed += 1

    ns_sync["OpenAIProvider"] = lambda: OpenAIProvider(client=FakeOAClient())
    ns_sync["run_sync_example"]()
    assert len(fake_oa_calls) == 2

    async_m2_block = [b for b in python_blocks if "AsyncLookupTool" in b][0]
    ns_async: dict = {"__name__": "readme_test"}
    exec(compile(async_m2_block, "README.md#m2-async", "exec"), ns_async)

    fake_gem_calls = []

    class FakeGemAioModels:
        async def generate_content(self, *, model, contents, config):
            fake_gem_calls.append(contents)
            if len(fake_gem_calls) == 1:
                return SimpleNamespace(
                    model_version="gemini-2.5-flash",
                    candidates=[SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[SimpleNamespace(text=None, function_call=SimpleNamespace(id="g1", name="lookup_value", args={"key": "alpha"}))]))],
                )
            return SimpleNamespace(
                model_version="gemini-2.5-flash",
                candidates=[SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[SimpleNamespace(text="Found value_for_alpha", function_call=None)]))],
            )

    ns_async["GeminiProvider"] = lambda: GeminiProvider(async_client=SimpleNamespace(aio=SimpleNamespace(models=FakeGemAioModels())))
    asyncio.run(ns_async["main"]())
    assert len(fake_gem_calls) == 2
