"""
Provider-independent request, response, message, tool, and usage models.
"""
from collections.abc import Mapping
import copy
import json
from typing import Any, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from simpletool.providers.errors import ProviderResponseError


ChatRole = Literal["system", "user", "assistant", "tool"]
ToolChoice = Literal["auto", "none", "required"]
FinishReason = Literal["stop", "tool_calls", "length", "content_filter", "error", "unknown"]

_FORBIDDEN_CREDENTIAL_KEYS = frozenset({
    "api_key",
    "apikey",
    "authorization",
    "x-api-key",
    "bearer_token",
    "access_token",
    "secret_key",
})


def parse_tool_arguments(raw_arguments: Any, *, provider: Optional[str] = None, tool_name: str = "") -> Dict[str, Any]:
    """
    Safely parse tool-call arguments into a plain JSON-object dict.

    Never evaluates strings as Python code. Rejects malformed JSON and non-object payloads.
    """
    if raw_arguments is None:
        return {}
    if isinstance(raw_arguments, Mapping):
        return copy.deepcopy(dict(raw_arguments))
    if isinstance(raw_arguments, str):
        stripped = raw_arguments.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ProviderResponseError(
                f"Malformed JSON arguments for tool '{tool_name}': {exc.msg}",
                provider=provider,
                details={"tool_name": tool_name},
            ) from exc
        if not isinstance(parsed, dict):
            raise ProviderResponseError(
                f"Tool '{tool_name}' arguments must decode to a JSON object, got {type(parsed).__name__}",
                provider=provider,
                details={"tool_name": tool_name},
            )
        return parsed
    raise ProviderResponseError(
        f"Tool '{tool_name}' arguments must be a JSON object or JSON string, got {type(raw_arguments).__name__}",
        provider=provider,
        details={"tool_name": tool_name},
    )


class ToolCall(BaseModel):
    """Normalized representation of a model-requested tool/function call."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1, description="Normalized call identifier")
    name: str = Field(..., min_length=1, description="Exact registered tool name")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="JSON-object tool arguments")

    @field_validator("id", "name")
    @classmethod
    def _validate_non_empty_str(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Must be a non-empty string")
        return value

    @field_validator("arguments", mode="before")
    @classmethod
    def _validate_arguments(cls, value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(f"ToolCall.arguments must be a mapping/object, got {type(value).__name__}")
        return copy.deepcopy(dict(value))


class ToolDefinition(BaseModel):
    """Provider-independent representation of a callable tool and its JSON Schema."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    parameters: Dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    @field_validator("name", "description")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Must be a non-empty string")
        return value

    @field_validator("parameters", mode="before")
    @classmethod
    def _validate_parameters(cls, value: Any) -> Dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("ToolDefinition.parameters must be a JSON Schema mapping")
        copied = copy.deepcopy(dict(value))
        schema_type = copied.get("type")
        if schema_type is not None and schema_type != "object":
            raise ValueError(f"ToolDefinition.parameters must have type='object', got {schema_type!r}")
        copied.setdefault("type", "object")
        copied.setdefault("properties", {})
        return copied


class ChatMessage(BaseModel):
    """Provider-independent chat message supporting text, tool calls, and tool results."""

    model_config = ConfigDict(frozen=True)

    role: ChatRole
    content: Optional[str] = None
    tool_calls: Tuple[ToolCall, ...] = Field(default=())
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    is_error: bool = False

    @field_validator("tool_calls", mode="before")
    @classmethod
    def _normalize_tool_calls(cls, value: Any) -> Tuple[Any, ...]:
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(value)
        raise ValueError("tool_calls must be a list or tuple of ToolCall objects")

    @model_validator(mode="after")
    def _validate_role_constraints(self) -> "ChatMessage":
        if self.role == "tool":
            if not self.tool_call_id or not self.tool_call_id.strip():
                raise ValueError("Tool result messages (role='tool') require a non-empty tool_call_id")
            if self.content is None:
                raise ValueError("Tool result messages (role='tool') require string content")
            if self.tool_calls:
                raise ValueError("Tool result messages cannot include tool_calls")
        elif self.role == "assistant":
            if self.content is None and not self.tool_calls:
                raise ValueError("Assistant messages require either content or tool_calls")
            if self.tool_call_id is not None:
                raise ValueError("Assistant messages cannot set tool_call_id")
            if self.is_error:
                raise ValueError("is_error is only valid on tool result messages (role='tool')")
        else:
            # system or user
            if self.content is None:
                raise ValueError(f"Messages with role='{self.role}' require string content")
            if self.tool_calls:
                raise ValueError(f"Messages with role='{self.role}' cannot include tool_calls")
            if self.tool_call_id is not None:
                raise ValueError(f"Messages with role='{self.role}' cannot set tool_call_id")
            if self.is_error:
                raise ValueError("is_error is only valid on tool result messages (role='tool')")
        return self


class ChatRequest(BaseModel):
    """Provider-independent chat generation request."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(..., min_length=1, description="Provider model identifier")
    messages: Tuple[ChatMessage, ...] = Field(..., min_length=1)
    tools: Tuple[ToolDefinition, ...] = Field(default=())
    tool_choice: ToolChoice = "auto"
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: Optional[int] = Field(default=1024, gt=0)
    provider_options: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("model must be a non-empty string")
        return value.strip()

    @field_validator("messages", mode="before")
    @classmethod
    def _normalize_messages(cls, value: Any) -> Tuple[Any, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise ValueError("messages must be a non-empty sequence of ChatMessage objects")
        return tuple(value)

    @field_validator("tools", mode="before")
    @classmethod
    def _normalize_tools(cls, value: Any) -> Tuple[Any, ...]:
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(value)
        raise ValueError("tools must be a sequence of ToolDefinition objects")

    @field_validator("provider_options", mode="before")
    @classmethod
    def _validate_provider_options(cls, value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("provider_options must be a mapping")
        copied = copy.deepcopy(dict(value))
        for key in copied:
            if str(key).strip().lower() in _FORBIDDEN_CREDENTIAL_KEYS:
                raise ValueError(
                    f"Credential key '{key}' must not be passed in ChatRequest.provider_options; "
                    "configure credentials on the provider client or via environment variables."
                )
        return copied


class TokenUsage(BaseModel):
    """Normalized token usage metrics (None when not reported by a provider)."""

    model_config = ConfigDict(frozen=True)

    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)


class ChatResponse(BaseModel):
    """Normalized provider-independent chat generation response."""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    content: Optional[str] = None
    tool_calls: Tuple[ToolCall, ...] = Field(default=())
    finish_reason: FinishReason = "unknown"
    usage: Optional[TokenUsage] = None

    @field_validator("tool_calls", mode="before")
    @classmethod
    def _normalize_tool_calls(cls, value: Any) -> Tuple[Any, ...]:
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(value)
        raise ValueError("tool_calls must be a sequence of ToolCall objects")


__all__ = [
    "ChatRole",
    "ToolChoice",
    "FinishReason",
    "ToolCall",
    "ToolDefinition",
    "ChatMessage",
    "ChatRequest",
    "TokenUsage",
    "ChatResponse",
    "parse_tool_arguments",
]
