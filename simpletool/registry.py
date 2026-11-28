"""
Thread-safe tool registry for synchronous and asynchronous SimpleTool instances.
"""
import copy
import threading
from typing import Any, Dict, List, Union

from simpletool.asyncio import SimpleTool as AsyncSimpleTool
from simpletool.errors import DuplicateToolError, ToolNotFoundError, ValidationError


def _is_valid_tool_instance(tool: Any) -> bool:
    """Return True if tool is a SimpleTool or AsyncSimpleTool instance."""
    from simpletool import SimpleTool

    return isinstance(tool, (SimpleTool, AsyncSimpleTool))


class ToolRegistry:
    """
    Thread-safe registry for managing SimpleTool and AsyncSimpleTool instances by name.

    Locks protect registry mutations and snapshot reads only; locks are never held
    while executing user tool code.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tools: Dict[str, Any] = {}

    def register(self, tool: Any, *, replace: bool = False) -> None:
        """
        Register a SimpleTool or AsyncSimpleTool instance by its ``name`` attribute.

        Raises:
            ValidationError: If ``tool`` is not a valid SimpleTool/AsyncSimpleTool instance
                or does not have a valid non-empty string name.
            DuplicateToolError: If a tool with the same name is already registered and
                ``replace`` is False.
        """
        if not _is_valid_tool_instance(tool):
            raise ValidationError(
                "tool",
                f"Expected a SimpleTool or AsyncSimpleTool instance, got {type(tool).__name__}",
            )

        name = getattr(tool, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValidationError("name", "Tool must define a non-empty string 'name'")

        with self._lock:
            if name in self._tools and not replace:
                raise DuplicateToolError(name)
            self._tools[name] = tool

    def get(self, name: str) -> Any:
        """
        Retrieve a registered tool instance by exact name.

        Raises:
            ToolNotFoundError: If no tool is registered under ``name``.
        """
        if not isinstance(name, str):
            raise ToolNotFoundError(str(name))
        with self._lock:
            try:
                return self._tools[name]
            except KeyError as exc:
                raise ToolNotFoundError(name) from exc

    def unregister(self, name: str) -> Any:
        """
        Remove and return a registered tool instance by name.

        Raises:
            ToolNotFoundError: If no tool is registered under ``name``.
        """
        if not isinstance(name, str):
            raise ToolNotFoundError(str(name))
        with self._lock:
            try:
                return self._tools.pop(name)
            except KeyError as exc:
                raise ToolNotFoundError(name) from exc

    def contains(self, name: str) -> bool:
        """Return True if a tool is registered under ``name``, without raising."""
        if not isinstance(name, str):
            return False
        with self._lock:
            return name in self._tools

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.contains(name)

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)

    def list_tools(self) -> List[Any]:
        """Return a snapshot list of all registered tool instances."""
        with self._lock:
            return list(self._tools.values())

    def list_names(self) -> List[str]:
        """Return a snapshot list of all registered tool names."""
        with self._lock:
            return list(self._tools.keys())

    def list_info(self) -> List[Dict[str, Any]]:
        """
        Return defensive copies of ``tool.info`` metadata for all registered tools.

        The registry lock is released before reading tool metadata.
        """
        tools_snapshot = self.list_tools()
        return [copy.deepcopy(tool.info) for tool in tools_snapshot]

    def clear(self) -> None:
        """Remove all tool registrations without closing or destroying tool instances."""
        with self._lock:
            self._tools.clear()


ToolInstance = Union[Any]

__all__ = [
    "ToolRegistry",
]
