"""
Tests for simpletool.providers.dispatcher (ToolCallDispatcher and ToolExecutionResult).
"""
import asyncio
import json
import threading
from typing import Sequence

import pytest
from pydantic import Field

from simpletool import (
    AsyncSimpleTool,
    SimpleInputModel,
    SimpleTool,
    TextContent,
    ToolExecutor,
    ToolRegistry,
    get_current_execution_context,
)
from simpletool.providers.dispatcher import ToolCallDispatcher
from simpletool.providers.errors import ToolCallDispatchError
from simpletool.providers.models import ToolCall


class _AddInput(SimpleInputModel):
    a: int = Field(description="First integer")
    b: int = Field(description="Second integer")


class _SyncAddTool(SimpleTool):
    name = "add_sync"
    description = "Adds two integers synchronously"
    input_model = _AddInput

    def run(self, arguments: _AddInput) -> Sequence[TextContent]:
        ctx = get_current_execution_context()
        assert ctx is not None
        return [TextContent(text=f"{arguments.a + arguments.b}|thread={threading.get_ident()}")]


class _AsyncAddTool(AsyncSimpleTool):
    name = "add_async"
    description = "Adds two integers asynchronously"
    input_model = _AddInput

    async def run(self, arguments: _AddInput) -> Sequence[TextContent]:
        await asyncio.sleep(0)
        ctx = get_current_execution_context()
        assert ctx is not None
        return [TextContent(text=str(arguments.a + arguments.b))]


def test_dispatcher_authorization_unknown_and_sync_execution():
    registry = ToolRegistry()
    registry.register(_SyncAddTool())
    registry.register(_AsyncAddTool())
    executor = ToolExecutor(registry)
    dispatcher = ToolCallDispatcher(registry=registry, executor=executor)

    allowed = dispatcher.get_tool_definitions(tool_names=["add_sync"])
    assert [d.name for d in allowed] == ["add_sync"]

    # Authorized sync call succeeds and serializes to valid JSON
    call = ToolCall(id="call_1", name="add_sync", arguments={"a": 2, "b": 3})
    result = dispatcher.execute(call, allowed_tools=allowed)
    assert result.tool_call_id == "call_1"
    assert result.tool_name == "add_sync"
    assert result.is_error is False
    parsed = json.loads(result.content)
    assert parsed[0]["type"] == "text"
    assert parsed[0]["text"].startswith("5|")

    tool_msg = result.to_message()
    assert tool_msg.role == "tool"
    assert tool_msg.tool_call_id == "call_1"
    assert tool_msg.tool_name == "add_sync"

    # Unadvertised registered tool MUST be rejected (explicit authorization required)
    unauthorized = ToolCall(id="call_2", name="add_async", arguments={"a": 1, "b": 1})
    with pytest.raises(ToolCallDispatchError, match="not authorized") as exc_info:
        dispatcher.execute(unauthorized, allowed_tools=allowed)
    assert exc_info.value.code == 403

    # Unknown tool rejected even if name is in allowed_tools
    unknown = ToolCall(id="call_3", name="ghost_tool", arguments={})
    with pytest.raises(ToolCallDispatchError, match="no longer registered") as exc_info:
        dispatcher.execute(unknown, allowed_tools=["ghost_tool"])
    assert exc_info.value.code == 404


def test_dispatcher_invalid_arguments_produce_error_content_result():
    registry = ToolRegistry()
    registry.register(_SyncAddTool())
    dispatcher = ToolCallDispatcher(registry=registry, executor=ToolExecutor(registry))
    allowed = dispatcher.get_tool_definitions()

    bad_call = ToolCall(id="call_bad", name="add_sync", arguments={"a": "not_int", "b": 2})
    res = dispatcher.execute(bad_call, allowed_tools=allowed)
    assert res.is_error is True
    assert res.tool_call_id == "call_bad"
    parsed = json.loads(res.content)
    assert parsed[0]["type"] == "error"
    assert parsed[0]["code"] == 400


@pytest.mark.asyncio
async def test_dispatcher_async_runs_async_tools_and_offloads_sync_tools_to_worker_thread():
    registry = ToolRegistry()
    registry.register(_SyncAddTool())
    registry.register(_AsyncAddTool())
    dispatcher = ToolCallDispatcher(registry=registry, executor=ToolExecutor(registry))
    allowed = dispatcher.get_tool_definitions()

    loop_thread_id = threading.get_ident()

    # 1) Async tool runs directly on event loop
    c_async = ToolCall(id="c_a", name="add_async", arguments={"a": 10, "b": 20})
    r_async = await dispatcher.execute_async(c_async, allowed_tools=allowed)
    assert r_async.is_error is False
    assert json.loads(r_async.content)[0]["text"] == "30"

    # 2) Sync tool is offloaded to a worker thread via asyncio.to_thread
    c_sync = ToolCall(id="c_s", name="add_sync", arguments={"a": 4, "b": 6})
    r_sync = await dispatcher.execute_async(c_sync, allowed_tools=allowed)
    assert r_sync.is_error is False
    text = json.loads(r_sync.content)[0]["text"]
    assert text.startswith("10|thread=")
    worker_thread_id = int(text.split("thread=")[1])
    assert worker_thread_id != loop_thread_id

    # 3) Multiple calls execute sequentially preserving order and IDs
    batch = await dispatcher.execute_many_async([c_async, c_sync], allowed_tools=allowed)
    assert [r.tool_call_id for r in batch] == ["c_a", "c_s"]
