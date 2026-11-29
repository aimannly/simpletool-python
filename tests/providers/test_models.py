"""
Tests for simpletool.providers.models (normalized provider data models).
"""
import pytest
from pydantic import ValidationError as PydanticValidationError

from simpletool.providers.errors import ProviderResponseError, sanitize_error_message
from simpletool.providers.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    parse_tool_arguments,
)


def test_chat_message_valid_roles_and_associations():
    sys_msg = ChatMessage(role="system", content="You are helpful.")
    user_msg = ChatMessage(role="user", content="Hello")
    tc = ToolCall(id="call_1", name="echo", arguments={"text": "hi"})
    asst_msg = ChatMessage(role="assistant", content="Calling echo", tool_calls=[tc])
    asst_only_calls = ChatMessage(role="assistant", tool_calls=[tc])
    tool_msg = ChatMessage(role="tool", content='[{"type":"text","text":"hi"}]', tool_call_id="call_1", tool_name="echo")

    assert sys_msg.role == "system"
    assert user_msg.content == "Hello"
    assert len(asst_msg.tool_calls) == 1
    assert asst_only_calls.content is None
    assert tool_msg.tool_call_id == "call_1"
    assert tool_msg.tool_name == "echo"


def test_chat_message_invalid_roles_and_constraints():
    with pytest.raises(PydanticValidationError):
        ChatMessage(role="invalid_role", content="x")  # type: ignore[arg-type]

    # Tool result requires tool_call_id and content
    with pytest.raises(PydanticValidationError):
        ChatMessage(role="tool", content="ok")
    with pytest.raises(PydanticValidationError):
        ChatMessage(role="tool", tool_call_id="call_1")

    # Assistant requires content or tool_calls
    with pytest.raises(PydanticValidationError):
        ChatMessage(role="assistant")

    # User cannot attach tool_calls or tool_call_id
    tc = ToolCall(id="c1", name="t", arguments={})
    with pytest.raises(PydanticValidationError):
        ChatMessage(role="user", content="hi", tool_calls=[tc])
    with pytest.raises(PydanticValidationError):
        ChatMessage(role="user", content="hi", tool_call_id="c1")


def test_tool_call_and_parse_tool_arguments_safety():
    # Valid JSON string and mapping
    assert parse_tool_arguments('{"a": 1, "b": "two"}', provider="test", tool_name="t") == {"a": 1, "b": "two"}
    assert parse_tool_arguments({"a": 1}, provider="test", tool_name="t") == {"a": 1}
    assert parse_tool_arguments("", provider="test", tool_name="t") == {}
    assert parse_tool_arguments(None, provider="test", tool_name="t") == {}

    # Rejects malformed JSON, non-object JSON, and Python expressions (no eval!)
    for bad in ("{not json}", "[1, 2, 3]", '"just a string"', "__import__('os').system('echo nope')", 42):
        with pytest.raises(ProviderResponseError):
            parse_tool_arguments(bad, provider="test", tool_name="t")

    # Defensive copy on ToolCall.arguments
    src = {"nested": {"k": "v"}}
    tc = ToolCall(id="c1", name="echo", arguments=src)
    src["nested"]["k"] = "tampered"
    assert tc.arguments["nested"]["k"] == "v"

    # Non-mapping rejected
    with pytest.raises(PydanticValidationError):
        ToolCall(id="c1", name="echo", arguments=["bad"])  # type: ignore[arg-type]


def test_chat_request_validation_defensive_copies_and_credential_guard():
    tool_def = ToolDefinition(name="echo", description="Echoes text", parameters={"type": "object", "properties": {"x": {"type": "string"}}})
    opts = {"store": False, "nested": {"a": 1}}
    req = ChatRequest(
        model="test-model",
        messages=[ChatMessage(role="user", content="hi")],
        tools=[tool_def],
        provider_options=opts,
    )
    opts["nested"]["a"] = 999
    assert req.provider_options["nested"]["a"] == 1
    assert req.max_output_tokens == 1024

    # Empty model / empty messages rejected
    with pytest.raises(PydanticValidationError):
        ChatRequest(model="   ", messages=[ChatMessage(role="user", content="hi")])
    with pytest.raises(PydanticValidationError):
        ChatRequest(model="m", messages=[])

    # Credential keys forbidden in provider_options
    with pytest.raises(PydanticValidationError, match="Credential key"):
        ChatRequest(
            model="m",
            messages=[ChatMessage(role="user", content="hi")],
            provider_options={"api_key": "sk-secret1234567890"},
        )

    # Invalid ToolDefinition parameters rejected
    with pytest.raises(PydanticValidationError):
        ToolDefinition(name="bad", description="bad", parameters={"type": "array"})


def test_usage_response_and_secret_sanitization():
    usage = TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    resp = ChatResponse(provider="openai", model="m", content="done", finish_reason="stop", usage=usage)
    assert resp.usage is not None
    assert resp.usage.total_tokens == 15

    redacted = sanitize_error_message("Auth failed with Bearer abc.def.ghi and sk-1234567890abcdef")
    assert "abc.def.ghi" not in redacted
    assert "sk-1234567890abcdef" not in redacted
    assert "[REDACTED]" in redacted
