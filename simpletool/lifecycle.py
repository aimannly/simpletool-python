"""
Explicit deterministic lifecycle coordinator for SimpleTool and AsyncSimpleTool instances.
"""
from enum import Enum
import threading
from typing import Any

from simpletool.asyncio import SimpleTool as AsyncSimpleTool
from simpletool.errors import ToolLifecycleError, ValidationError


class LifecycleState(str, Enum):
    """Deterministic lifecycle states for a managed tool instance."""
    NEW = "NEW"
    STARTING = "STARTING"
    ACTIVE = "ACTIVE"
    STOPPING = "STOPPING"
    CLOSED = "CLOSED"
    FAILED = "FAILED"


class ToolLifecycle:
    """
    Explicit lifecycle coordinator wrapping a single SimpleTool or AsyncSimpleTool instance.

    Delegates actual resource initialization and cleanup to the tool's existing
    ``__enter__``/``__exit__`` (sync) or ``__aenter__``/``__aexit__`` (async) methods.
    """

    def __init__(self, tool: Any) -> None:
        from simpletool import SimpleTool

        if isinstance(tool, AsyncSimpleTool):
            self._is_async = True
        elif isinstance(tool, SimpleTool):
            self._is_async = False
        else:
            raise ValidationError(
                "tool",
                f"Expected a SimpleTool or AsyncSimpleTool instance, got {type(tool).__name__}",
            )

        self._tool = tool
        self._state = LifecycleState.NEW
        self._lock = threading.RLock()

    @property
    def tool(self) -> Any:
        """Return the managed tool instance."""
        return self._tool

    @property
    def state(self) -> LifecycleState:
        """Return the current LifecycleState."""
        with self._lock:
            return self._state

    @property
    def is_active(self) -> bool:
        """Return True if the lifecycle is currently ACTIVE."""
        return self.state is LifecycleState.ACTIVE

    def start(self) -> Any:
        """Start a synchronous tool lifecycle by entering its context manager."""
        if self._is_async:
            raise ToolLifecycleError(
                "Cannot call synchronous start() on an AsyncSimpleTool; use astart() or 'async with'",
                state=self.state.value,
            )

        with self._lock:
            if self._state is not LifecycleState.NEW:
                raise ToolLifecycleError(
                    f"Cannot start tool lifecycle from state '{self._state.value}'",
                    state=self._state.value,
                )
            self._state = LifecycleState.STARTING

        try:
            entered = self._tool.__enter__()
        except BaseException:
            with self._lock:
                self._state = LifecycleState.FAILED
            raise

        with self._lock:
            self._state = LifecycleState.ACTIVE
        return entered

    def shutdown(self, exc_type=None, exc_val=None, exc_tb=None) -> bool:
        """
        Shut down a synchronous tool lifecycle idempotently.

        Never suppresses user exceptions (always returns False).
        """
        if self._is_async:
            raise ToolLifecycleError(
                "Cannot call synchronous shutdown() on an AsyncSimpleTool; use ashutdown() or 'async with'",
                state=self.state.value,
            )

        with self._lock:
            if self._state is LifecycleState.CLOSED:
                return False
            if self._state in (LifecycleState.NEW, LifecycleState.FAILED):
                self._state = LifecycleState.CLOSED
                return False
            if self._state is not LifecycleState.ACTIVE:
                raise ToolLifecycleError(
                    f"Cannot shut down tool lifecycle from state '{self._state.value}'",
                    state=self._state.value,
                )
            self._state = LifecycleState.STOPPING

        try:
            self._tool.__exit__(exc_type, exc_val, exc_tb)
        except BaseException:
            with self._lock:
                self._state = LifecycleState.FAILED
            raise

        with self._lock:
            self._state = LifecycleState.CLOSED
        return False

    def __enter__(self) -> Any:
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        return self.shutdown(exc_type, exc_val, exc_tb)

    async def astart(self) -> Any:
        """Start an asynchronous tool lifecycle by entering its async context manager."""
        if not self._is_async:
            raise ToolLifecycleError(
                "Cannot call asynchronous astart() on a synchronous SimpleTool; use start() or 'with'",
                state=self.state.value,
            )

        with self._lock:
            if self._state is not LifecycleState.NEW:
                raise ToolLifecycleError(
                    f"Cannot start tool lifecycle from state '{self._state.value}'",
                    state=self._state.value,
                )
            self._state = LifecycleState.STARTING

        try:
            entered = await self._tool.__aenter__()
        except BaseException:
            with self._lock:
                self._state = LifecycleState.FAILED
            raise

        with self._lock:
            self._state = LifecycleState.ACTIVE
        return entered

    async def ashutdown(self, exc_type=None, exc_val=None, exc_tb=None) -> bool:
        """
        Shut down an asynchronous tool lifecycle idempotently.

        Preserves cancellation propagation and never suppresses user exceptions.
        """
        if not self._is_async:
            raise ToolLifecycleError(
                "Cannot call asynchronous ashutdown() on a synchronous SimpleTool; use shutdown() or 'with'",
                state=self.state.value,
            )

        with self._lock:
            if self._state is LifecycleState.CLOSED:
                return False
            if self._state in (LifecycleState.NEW, LifecycleState.FAILED):
                self._state = LifecycleState.CLOSED
                return False
            if self._state is not LifecycleState.ACTIVE:
                raise ToolLifecycleError(
                    f"Cannot shut down tool lifecycle from state '{self._state.value}'",
                    state=self._state.value,
                )
            self._state = LifecycleState.STOPPING

        try:
            await self._tool.__aexit__(exc_type, exc_val, exc_tb)
        except BaseException:
            with self._lock:
                self._state = LifecycleState.FAILED
            raise

        with self._lock:
            self._state = LifecycleState.CLOSED
        return False

    async def __aenter__(self) -> Any:
        return await self.astart()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        return await self.ashutdown(exc_type, exc_val, exc_tb)


__all__ = [
    "LifecycleState",
    "ToolLifecycle",
]
