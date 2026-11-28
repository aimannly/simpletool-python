"""
Centralized synchronous and asynchronous tool executor with ExecutionContext binding.
"""
from collections.abc import Mapping
from typing import Any, Dict, Optional, Union

from simpletool.asyncio import SimpleTool as AsyncSimpleTool
from simpletool.context import (
    ExecutionContext,
    _bind_execution_context,
    get_current_execution_context,
)
from simpletool.errors import ValidationError
from simpletool.registry import ToolRegistry


class ToolExecutor:
    """
    Executes synchronous and asynchronous SimpleTool instances with ExecutionContext propagation.

    Resolves tool names through an optional ToolRegistry or accepts tool instances directly.
    Delegates execution to ``SimpleTool.__call__`` / ``AsyncSimpleTool.__call__`` so all
    existing input/output validation, timeout, and ErrorContent semantics are preserved.
    """

    def __init__(self, registry: Optional[ToolRegistry] = None) -> None:
        if registry is not None and not isinstance(registry, ToolRegistry):
            raise ValidationError(
                "registry",
                f"Expected a ToolRegistry instance or None, got {type(registry).__name__}",
            )
        self._registry = registry

    @property
    def registry(self) -> Optional[ToolRegistry]:
        """Return the configured ToolRegistry, or None."""
        return self._registry

    def _resolve_tool(self, tool_or_name: Union[str, Any]) -> Any:
        from simpletool import SimpleTool

        if isinstance(tool_or_name, str):
            if self._registry is None:
                raise ValidationError(
                    "registry",
                    f"Cannot resolve tool name '{tool_or_name}' without a configured ToolRegistry",
                )
            return self._registry.get(tool_or_name)

        if isinstance(tool_or_name, (SimpleTool, AsyncSimpleTool)):
            return tool_or_name

        raise ValidationError(
            "tool",
            f"Expected a tool name, SimpleTool, or AsyncSimpleTool instance, got {type(tool_or_name).__name__}",
        )

    def _create_context(
        self,
        tool_name: str,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> ExecutionContext:
        parent = get_current_execution_context()
        return ExecutionContext(
            tool_name=tool_name,
            metadata=metadata if metadata is not None else {},
            parent_execution_id=parent.execution_id if parent is not None else None,
        )

    def execute(
        self,
        tool_or_name: Union[str, Any],
        arguments: Dict[str, Any],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """
        Execute a synchronous SimpleTool by registered name or direct instance.

        Raises:
            ToolNotFoundError: If ``tool_or_name`` is a name not found in the registry.
            ValidationError: If no registry is configured for a name lookup, if the target
                is not a SimpleTool, or if an AsyncSimpleTool is passed to ``execute()``.
        """
        from simpletool import SimpleTool

        tool = self._resolve_tool(tool_or_name)
        if isinstance(tool, AsyncSimpleTool):
            raise ValidationError(
                "tool",
                f"Tool '{tool.name}' is asynchronous; use execute_async() instead",
            )
        if not isinstance(tool, SimpleTool):
            raise ValidationError(
                "tool",
                f"Expected a synchronous SimpleTool instance, got {type(tool).__name__}",
            )

        context = self._create_context(tool.name, metadata=metadata)
        with _bind_execution_context(context):
            return tool(arguments)

    async def execute_async(
        self,
        tool_or_name: Union[str, Any],
        arguments: Dict[str, Any],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """
        Execute an asynchronous AsyncSimpleTool by registered name or direct instance.

        Raises:
            ToolNotFoundError: If ``tool_or_name`` is a name not found in the registry.
            ValidationError: If no registry is configured for a name lookup, if the target
                is not an AsyncSimpleTool, or if a synchronous SimpleTool is passed to
                ``execute_async()``.
        """
        from simpletool import SimpleTool

        tool = self._resolve_tool(tool_or_name)
        if isinstance(tool, SimpleTool):
            raise ValidationError(
                "tool",
                f"Tool '{tool.name}' is synchronous; use execute() instead",
            )
        if not isinstance(tool, AsyncSimpleTool):
            raise ValidationError(
                "tool",
                f"Expected an asynchronous AsyncSimpleTool instance, got {type(tool).__name__}",
            )

        context = self._create_context(tool.name, metadata=metadata)
        with _bind_execution_context(context):
            return await tool(arguments)


__all__ = [
    "ToolExecutor",
]
