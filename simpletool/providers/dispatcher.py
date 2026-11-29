"""
Safe, explicit dispatcher bridging normalized provider ToolCall objects to M1 ToolRegistry & ToolExecutor.
"""
import asyncio
from collections.abc import Mapping, Sequence
import json
from typing import Any, List, Optional, Set, Union

from pydantic import BaseModel, ConfigDict, Field

from simpletool.asyncio import SimpleTool as AsyncSimpleTool
from simpletool.errors import SimpleToolError, ToolNotFoundError, ValidationError
from simpletool.executor import ToolExecutor
from simpletool.providers.errors import ToolCallDispatchError
from simpletool.providers.models import ChatMessage, ToolCall, ToolDefinition
from simpletool.providers.schemas import create_tool_definitions
from simpletool.registry import ToolRegistry
from simpletool.types import Content, ErrorContent


class ToolExecutionResult(BaseModel):
    """Normalized result of executing one provider-requested ToolCall."""

    model_config = ConfigDict(frozen=True)

    tool_call_id: str = Field(..., min_length=1)
    tool_name: str = Field(..., min_length=1)
    content: str
    is_error: bool = False

    def to_message(self) -> ChatMessage:
        """Convert this execution result into a normalized role='tool' ChatMessage."""
        return ChatMessage(
            role="tool",
            content=self.content,
            tool_call_id=self.tool_call_id,
            tool_name=self.tool_name,
            is_error=self.is_error,
        )


def _serialize_tool_output(
    result: Any,
    *,
    tool_name: str,
    tool_call_id: str,
) -> tuple[str, bool]:
    """
    Serialize SimpleTool output content models into JSON text and detect ErrorContent items.

    Never falls back to repr(). Rejects unserializable outputs with ToolCallDispatchError.
    """
    if not isinstance(result, (list, tuple)):
        raise ToolCallDispatchError(
            f"Tool '{tool_name}' returned non-sequence output of type {type(result).__name__}",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            code=500,
        )

    serialized_items: List[Any] = []
    has_error = False

    for item in result:
        if isinstance(item, ErrorContent):
            has_error = True
        if isinstance(item, (Content, BaseModel)):
            serialized_items.append(item.model_dump(mode="json"))
        else:
            raise ToolCallDispatchError(
                f"Tool '{tool_name}' returned unserializable item of type {type(item).__name__}",
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                code=500,
            )

    try:
        payload = json.dumps(serialized_items, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ToolCallDispatchError(
            f"Failed to serialize output for tool '{tool_name}': {exc}",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            code=500,
        ) from exc

    return payload, has_error


class ToolCallDispatcher:
    """
    Explicit, allowlist-enforced dispatcher from provider ToolCall objects to M1 tools.

    Security model:
        Model outputs are untrusted. Every tool call must explicitly match a tool name
        advertised in ``allowed_tools`` for the current request AND remain registered
        in ``registry``. All executions flow through ``ToolExecutor``.
    """

    def __init__(self, registry: ToolRegistry, executor: ToolExecutor) -> None:
        if not isinstance(registry, ToolRegistry):
            raise ValidationError("registry", f"Expected ToolRegistry, got {type(registry).__name__}")
        if not isinstance(executor, ToolExecutor):
            raise ValidationError("executor", f"Expected ToolExecutor, got {type(executor).__name__}")
        self._registry = registry
        self._executor = executor

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def executor(self) -> ToolExecutor:
        return self._executor

    def get_tool_definitions(self, *, tool_names: Optional[Sequence[str]] = None) -> List[ToolDefinition]:
        """Return defensive ToolDefinition objects for registered tools."""
        return create_tool_definitions(self._registry, tool_names=tool_names)

    def _extract_allowed_names(
        self,
        allowed_tools: Sequence[Union[ToolDefinition, str]],
    ) -> Set[str]:
        if allowed_tools is None:
            raise ToolCallDispatchError(
                "Explicit 'allowed_tools' authorization list is required to dispatch tool calls",
                code=403,
            )
        names: Set[str] = set()
        for item in allowed_tools:
            if isinstance(item, ToolDefinition):
                names.add(item.name)
            elif isinstance(item, str) and item.strip():
                names.add(item)
            else:
                raise ToolCallDispatchError(
                    f"Invalid entry in allowed_tools: {type(item).__name__}",
                    code=400,
                )
        return names

    def _authorize_and_resolve(
        self,
        tool_call: ToolCall,
        allowed_tools: Sequence[Union[ToolDefinition, str]],
    ) -> Any:
        if not isinstance(tool_call, ToolCall):
            raise ToolCallDispatchError(
                f"Expected a ToolCall instance, got {type(tool_call).__name__}",
                code=400,
            )
        if not isinstance(tool_call.arguments, Mapping):
            raise ToolCallDispatchError(
                f"Tool '{tool_call.name}' arguments must be a mapping",
                tool_name=tool_call.name,
                tool_call_id=tool_call.id,
                code=400,
            )

        allowed_names = self._extract_allowed_names(allowed_tools)
        if tool_call.name not in allowed_names:
            raise ToolCallDispatchError(
                f"Tool '{tool_call.name}' is not authorized for this request",
                tool_name=tool_call.name,
                tool_call_id=tool_call.id,
                code=403,
            )

        try:
            return self._registry.get(tool_call.name)
        except ToolNotFoundError as exc:
            raise ToolCallDispatchError(
                f"Authorized tool '{tool_call.name}' is no longer registered",
                tool_name=tool_call.name,
                tool_call_id=tool_call.id,
                code=404,
            ) from exc

    def execute(
        self,
        tool_call: ToolCall,
        *,
        allowed_tools: Sequence[Union[ToolDefinition, str]],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> ToolExecutionResult:
        """Synchronously dispatch one authorized ToolCall through ToolExecutor.execute()."""
        tool = self._authorize_and_resolve(tool_call, allowed_tools)
        if isinstance(tool, AsyncSimpleTool):
            raise ToolCallDispatchError(
                f"Tool '{tool_call.name}' is asynchronous; use execute_async() instead",
                tool_name=tool_call.name,
                tool_call_id=tool_call.id,
                code=400,
            )

        try:
            raw_result = self._executor.execute(
                tool,
                dict(tool_call.arguments),
                metadata=metadata,
            )
        except SimpleToolError as exc:
            raise ToolCallDispatchError(
                f"Failed to execute tool '{tool_call.name}': {exc}",
                tool_name=tool_call.name,
                tool_call_id=tool_call.id,
                code=exc.code,
            ) from exc

        content_json, is_error = _serialize_tool_output(
            raw_result,
            tool_name=tool_call.name,
            tool_call_id=tool_call.id,
        )
        return ToolExecutionResult(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=content_json,
            is_error=is_error,
        )

    def execute_many(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        allowed_tools: Sequence[Union[ToolDefinition, str]],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> List[ToolExecutionResult]:
        """Synchronously execute multiple authorized tool calls sequentially in order."""
        return [
            self.execute(tc, allowed_tools=allowed_tools, metadata=metadata)
            for tc in tool_calls
        ]

    async def execute_async(
        self,
        tool_call: ToolCall,
        *,
        allowed_tools: Sequence[Union[ToolDefinition, str]],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> ToolExecutionResult:
        """
        Asynchronously dispatch one authorized ToolCall.

        - AsyncSimpleTool instances are awaited via ``ToolExecutor.execute_async()``.
        - Synchronous SimpleTool instances are offloaded to a worker thread via
          ``asyncio.to_thread()`` so the event loop is not blocked. Note that cancelling
          the awaiting coroutine cannot forcibly terminate a synchronous function already
          running inside a worker thread.
        """
        tool = self._authorize_and_resolve(tool_call, allowed_tools)

        try:
            if isinstance(tool, AsyncSimpleTool):
                raw_result = await self._executor.execute_async(
                    tool,
                    dict(tool_call.arguments),
                    metadata=metadata,
                )
            else:
                raw_result = await asyncio.to_thread(
                    self._executor.execute,
                    tool,
                    dict(tool_call.arguments),
                    metadata=metadata,
                )
        except SimpleToolError as exc:
            raise ToolCallDispatchError(
                f"Failed to execute tool '{tool_call.name}': {exc}",
                tool_name=tool_call.name,
                tool_call_id=tool_call.id,
                code=exc.code,
            ) from exc

        content_json, is_error = _serialize_tool_output(
            raw_result,
            tool_name=tool_call.name,
            tool_call_id=tool_call.id,
        )
        return ToolExecutionResult(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=content_json,
            is_error=is_error,
        )

    async def execute_many_async(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        allowed_tools: Sequence[Union[ToolDefinition, str]],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> List[ToolExecutionResult]:
        """Asynchronously execute multiple authorized tool calls sequentially in order."""
        results: List[ToolExecutionResult] = []
        for tc in tool_calls:
            results.append(await self.execute_async(tc, allowed_tools=allowed_tools, metadata=metadata))
        return results


__all__ = [
    "ToolExecutionResult",
    "ToolCallDispatcher",
]
