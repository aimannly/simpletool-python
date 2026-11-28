"""
Tests for simpletool.lifecycle (ToolLifecycle and LifecycleState).
"""
import asyncio
from typing import Sequence

import pytest
from pydantic import Field

from simpletool import (
    AsyncSimpleTool,
    LifecycleState,
    SimpleInputModel,
    SimpleTool,
    TextContent,
    ToolLifecycle,
)
from simpletool.errors import ToolLifecycleError, ValidationError


class _LifecycleInput(SimpleInputModel):
    value: str = Field(description="Value")


class _SyncManagedTool(SimpleTool):
    name = "sync_managed"
    description = "Sync tool for lifecycle tests"
    input_model = _LifecycleInput

    def run(self, arguments: _LifecycleInput) -> Sequence[TextContent]:
        return [TextContent(text=arguments.value)]


class _AsyncManagedTool(AsyncSimpleTool):
    name = "async_managed"
    description = "Async tool for lifecycle tests"
    input_model = _LifecycleInput

    async def run(self, arguments: _LifecycleInput) -> Sequence[TextContent]:
        await asyncio.sleep(0)
        return [TextContent(text=arguments.value)]


class _CloseCounter:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


class _AsyncCloseCounter:
    def __init__(self):
        self.closed = 0

    async def aclose(self):
        self.closed += 1


def test_sync_lifecycle_start_shutdown_and_idempotency():
    tool = _SyncManagedTool()
    resource = _CloseCounter()
    lifecycle = ToolLifecycle(tool)

    assert lifecycle.state is LifecycleState.NEW
    assert lifecycle.is_active is False

    entered = lifecycle.start()
    assert entered is tool
    assert lifecycle.state is LifecycleState.ACTIVE
    assert lifecycle.is_active is True

    tool._register_resource(resource)

    # Shutdown closes resource once and transitions to CLOSED
    lifecycle.shutdown()
    assert lifecycle.state is LifecycleState.CLOSED
    assert lifecycle.is_active is False
    assert resource.closed == 1

    # Idempotent shutdown does not double-close
    lifecycle.shutdown()
    assert lifecycle.state is LifecycleState.CLOSED
    assert resource.closed == 1

    # Closed lifecycle must not restart
    with pytest.raises(ToolLifecycleError, match="CLOSED"):
        lifecycle.start()


def test_sync_lifecycle_context_manager_and_exception_propagation():
    tool = _SyncManagedTool()
    resource = _CloseCounter()
    lifecycle = ToolLifecycle(tool)

    with pytest.raises(ValueError, match="user error"):
        with lifecycle:
            assert lifecycle.state is LifecycleState.ACTIVE
            tool._register_resource(resource)
            raise ValueError("user error")

    assert lifecycle.state is LifecycleState.CLOSED
    assert resource.closed == 1


def test_sync_lifecycle_startup_and_shutdown_failures():
    class FailStartTool(_SyncManagedTool):
        name = "fail_start_sync"

        def __enter__(self):
            raise RuntimeError("start failed")

    lc_start = ToolLifecycle(FailStartTool())
    with pytest.raises(RuntimeError, match="start failed"):
        lc_start.start()
    assert lc_start.state is LifecycleState.FAILED

    # Shutdown from FAILED transitions safely to CLOSED
    lc_start.shutdown()
    assert lc_start.state is LifecycleState.CLOSED

    class FailExitTool(_SyncManagedTool):
        name = "fail_exit_sync"

        def __exit__(self, exc_type, exc_val, exc_tb):
            raise RuntimeError("exit failed")

    lc_exit = ToolLifecycle(FailExitTool())
    lc_exit.start()
    with pytest.raises(RuntimeError, match="exit failed"):
        lc_exit.shutdown()
    assert lc_exit.state is LifecycleState.FAILED


def test_invalid_lifecycle_inputs_and_mode_mismatches():
    with pytest.raises(ValidationError):
        ToolLifecycle("not_a_tool")

    sync_lc = ToolLifecycle(_SyncManagedTool())
    with pytest.raises(ToolLifecycleError, match="asynchronous"):
        asyncio.run(sync_lc.astart())
    with pytest.raises(ToolLifecycleError, match="asynchronous"):
        asyncio.run(sync_lc.ashutdown())

    async_lc = ToolLifecycle(_AsyncManagedTool())
    with pytest.raises(ToolLifecycleError, match="synchronous"):
        async_lc.start()
    with pytest.raises(ToolLifecycleError, match="synchronous"):
        async_lc.shutdown()


@pytest.mark.asyncio
async def test_async_lifecycle_start_shutdown_and_idempotency():
    tool = _AsyncManagedTool()
    resource = _AsyncCloseCounter()
    lifecycle = ToolLifecycle(tool)

    assert lifecycle.state is LifecycleState.NEW

    async with lifecycle as entered:
        assert entered is tool
        assert lifecycle.state is LifecycleState.ACTIVE
        await tool._register_resource(resource)

    assert lifecycle.state is LifecycleState.CLOSED
    assert resource.closed == 1

    # Idempotent ashutdown does not double-close
    await lifecycle.ashutdown()
    assert lifecycle.state is LifecycleState.CLOSED
    assert resource.closed == 1

    # Cannot restart after CLOSED
    with pytest.raises(ToolLifecycleError, match="CLOSED"):
        await lifecycle.astart()


@pytest.mark.asyncio
async def test_async_lifecycle_startup_shutdown_failure_and_cancellation():
    class FailAsyncStartTool(_AsyncManagedTool):
        name = "fail_start_async"

        async def __aenter__(self):
            raise RuntimeError("async start failed")

    lc_start = ToolLifecycle(FailAsyncStartTool())
    with pytest.raises(RuntimeError, match="async start failed"):
        await lc_start.astart()
    assert lc_start.state is LifecycleState.FAILED

    class FailAsyncExitTool(_AsyncManagedTool):
        name = "fail_exit_async"

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            raise RuntimeError("async exit failed")

    lc_exit = ToolLifecycle(FailAsyncExitTool())
    await lc_exit.astart()
    with pytest.raises(RuntimeError, match="async exit failed"):
        await lc_exit.ashutdown()
    assert lc_exit.state is LifecycleState.FAILED

    # Cancellation during active block propagates and closes resources cleanly
    cancel_tool = _AsyncManagedTool()
    cancel_res = _AsyncCloseCounter()
    cancel_lc = ToolLifecycle(cancel_tool)
    started = asyncio.Event()

    async def runner():
        async with cancel_lc:
            await cancel_tool._register_resource(cancel_res)
            started.set()
            await asyncio.sleep(5)

    task = asyncio.create_task(runner())
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancel_lc.state is LifecycleState.CLOSED
    assert cancel_res.closed == 1
