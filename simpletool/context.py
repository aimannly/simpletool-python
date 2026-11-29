"""
Execution context propagation for SimpleTool using contextvars.
"""
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Optional
import uuid


def _default_execution_id() -> str:
    return uuid.uuid4().hex


def _default_started_at() -> datetime:
    return datetime.now(timezone.utc)


def _default_metadata() -> Mapping[str, Any]:
    return MappingProxyType({})


@dataclass(frozen=True)
class ExecutionContext:
    """
    Immutable execution context bound during tool execution.

    Attributes:
        tool_name: Name of the currently executing tool.
        execution_id: Unique identifier for this execution.
        started_at: Timezone-aware UTC timestamp marking execution start.
        metadata: Read-only top-level mapping of caller-provided execution metadata.
        parent_execution_id: Optional execution_id of the enclosing execution.
    """
    tool_name: str
    execution_id: str = field(default_factory=_default_execution_id)
    started_at: datetime = field(default_factory=_default_started_at)
    metadata: Mapping[str, Any] = field(default_factory=_default_metadata)
    parent_execution_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(self.execution_id, str) or not self.execution_id.strip():
            raise ValueError("execution_id must be a non-empty string")
        if not isinstance(self.started_at, datetime) or self.started_at.tzinfo is None:
            raise ValueError("started_at must be a timezone-aware datetime")

        if self.metadata is None:
            frozen_meta: Mapping[str, Any] = MappingProxyType({})
        elif isinstance(self.metadata, Mapping):
            frozen_meta = MappingProxyType(dict(self.metadata))
        else:
            raise TypeError("metadata must be a mapping or None")

        object.__setattr__(self, "metadata", frozen_meta)


_CURRENT_EXECUTION_CONTEXT: ContextVar[Optional[ExecutionContext]] = ContextVar(
    "simpletool_current_execution_context",
    default=None,
)


def get_current_execution_context() -> Optional[ExecutionContext]:
    """Return the active ExecutionContext for the current task/thread, or None."""
    return _CURRENT_EXECUTION_CONTEXT.get()


@contextmanager
def _bind_execution_context(context: ExecutionContext) -> Iterator[ExecutionContext]:
    """Internal context manager that binds an ExecutionContext and always restores prior state."""
    if not isinstance(context, ExecutionContext):
        raise TypeError("context must be an ExecutionContext instance")
    token = _CURRENT_EXECUTION_CONTEXT.set(context)
    try:
        yield context
    finally:
        _CURRENT_EXECUTION_CONTEXT.reset(token)


__all__ = [
    "ExecutionContext",
    "get_current_execution_context",
]
