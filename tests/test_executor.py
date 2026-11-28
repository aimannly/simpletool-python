"""
Tests for simpletool.executor (ToolExecutor + ExecutionContext + ToolRegistry integration).
"""
import asyncio
from typing import Sequence

import pytest
from pydantic import Field

from simpletool import (
    AsyncSimpleTool,
    ErrorContent,
    SimpleInputModel,
    SimpleTool,
    TextContent,
    ToolExecutor,
    ToolLifecycle,
    ToolRegistry,
    get_current_execution_context,
)
from simpletool.errors import ToolNotFoundError, ValidationError


class _ExecInput(SimpleInputModel):
    message: str = Field(description="Message text")


class _ContextAwareSyncTool(SimpleTool):
    name = "ctx_sync_tool"
    description = "Reads ExecutionContext during sync execution"
    input_model = _ExecInput

    def run(self, arguments: _ExecInput) -> Sequence[TextContent]:
        ctx = get_current_execution_context()
        assert ctx is not None
        req_id = ctx.metadata.get("request_id", "none")
        parent = ctx.parent_execution_id or "root"
        return [TextContent(text=f"{ctx.tool_name}:{ctx.execution_id}:{parent}:{req_id}:{arguments.message}")]


class _ContextAwareAsyncTool(AsyncSimpleTool):
    name = "ctx_async_tool"
    description = "Reads ExecutionContext during async execution"
    input_model = _ExecInput

    async def run(self, arguments: _ExecInput) -> Sequence[TextContent]:
        ctx = get_current_execution_context()
        assert ctx is not None
        await asyncio.sleep(0.01)
        ctx_after = get_current_execution_context()
        assert ctx_after is ctx
        req_id = ctx.metadata.get("request_id", "none")
        parent = ctx.parent_execution_id or "root"
        return [TextContent(text=f"{ctx.tool_name}:{ctx.execution_id}:{parent}:{req_id}:{arguments.message}")]


class _FailingSyncTool(SimpleTool):
    name = "failing_sync_tool"
    description = "Raises an error inside run"
    input_model = _ExecInput

    def run(self, arguments: _ExecInput) -> Sequence[TextContent]:
        assert get_current_execution_context() is not None
        raise RuntimeError("tool failure")


def test_sync_execute_by_name_and_instance_with_context():
    registry = ToolRegistry()
    tool = _ContextAwareSyncTool()
    registry.register(tool)
    executor = ToolExecutor(registry)

    assert get_current_execution_context() is None

    # Execute by name
    res_name = executor.execute("ctx_sync_tool", {"message": "hello"}, metadata={"request_id": "req-1"})
    assert isinstance(res_name[0], TextContent)
    assert res_name[0].text.startswith("ctx_sync_tool:")
    assert ":root:req-1:hello" in res_name[0].text
    assert get_current_execution_context() is None

    # Execute by direct instance (even without a registry)
    direct_executor = ToolExecutor()
    res_inst = direct_executor.execute(tool, {"message": "direct"}, metadata={"request_id": "req-2"})
    assert isinstance(res_inst[0], TextContent)
    assert ":root:req-2:direct" in res_inst[0].text
    assert get_current_execution_context() is None


@pytest.mark.asyncio
async def test_async_execute_by_name_and_instance_with_context():
    registry = ToolRegistry()
    tool = _ContextAwareAsyncTool()
    registry.register(tool)
    executor = ToolExecutor(registry)

    res_name = await executor.execute_async("ctx_async_tool", {"message": "hi"}, metadata={"request_id": "areq-1"})
    assert isinstance(res_name[0], TextContent)
    assert res_name[0].text.startswith("ctx_async_tool:")
    assert ":root:areq-1:hi" in res_name[0].text
    assert get_current_execution_context() is None

    direct_executor = ToolExecutor()
    res_inst = await direct_executor.execute_async(tool, {"message": "adirect"})
    assert ":root:none:adirect" in res_inst[0].text
    assert get_current_execution_context() is None


def test_type_enforcement_unknown_tool_and_missing_registry():
    registry = ToolRegistry()
    sync_tool = _ContextAwareSyncTool()
    async_tool = _ContextAwareAsyncTool()
    registry.register(sync_tool)
    registry.register(async_tool)
    executor = ToolExecutor(registry)

    # Async tool rejected by execute()
    with pytest.raises(ValidationError, match="asynchronous"):
        executor.execute("ctx_async_tool", {"message": "x"})
    with pytest.raises(ValidationError, match="asynchronous"):
        executor.execute(async_tool, {"message": "x"})

    # Sync tool rejected by execute_async()
    with pytest.raises(ValidationError, match="synchronous"):
        asyncio.run(executor.execute_async("ctx_sync_tool", {"message": "x"}))
    with pytest.raises(ValidationError, match="synchronous"):
        asyncio.run(executor.execute_async(sync_tool, {"message": "x"}))

    # Unknown tool raises ToolNotFoundError
    with pytest.raises(ToolNotFoundError, match="does_not_exist"):
        executor.execute("does_not_exist", {"message": "x"})

    # Name lookup without registry raises ValidationError
    no_reg_executor = ToolExecutor()
    with pytest.raises(ValidationError, match="ToolRegistry"):
        no_reg_executor.execute("ctx_sync_tool", {"message": "x"})

    # Invalid registry object rejected
    with pytest.raises(ValidationError, match="ToolRegistry"):
        ToolExecutor(registry="not_a_registry")  # type: ignore[arg-type]


def test_context_reset_after_error_content_and_exceptions():
    registry = ToolRegistry()
    registry.register(_ContextAwareSyncTool())
    registry.register(_FailingSyncTool())
    executor = ToolExecutor(registry)

    # Input validation error -> ErrorContent(code=400), context reset
    bad_in = executor.execute("ctx_sync_tool", {})
    assert isinstance(bad_in[0], ErrorContent)
    assert bad_in[0].code == 400
    assert get_current_execution_context() is None

    # Runtime error inside run -> ErrorContent(code=500), context reset
    err_run = executor.execute("failing_sync_tool", {"message": "boom"})
    assert isinstance(err_run[0], ErrorContent)
    assert err_run[0].code == 500
    assert get_current_execution_context() is None


def test_nested_sync_execution_sets_parent_execution_id():
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    captured = {}

    class ChildTool(SimpleTool):
        name = "child_tool"
        description = "Child tool"
        input_model = _ExecInput

        def run(self, arguments: _ExecInput) -> Sequence[TextContent]:
            ctx = get_current_execution_context()
            assert ctx is not None
            captured["child_id"] = ctx.execution_id
            captured["child_parent"] = ctx.parent_execution_id
            return [TextContent(text=arguments.message)]

    class ParentTool(SimpleTool):
        name = "parent_tool"
        description = "Parent tool calling child via executor"
        input_model = _ExecInput

        def run(self, arguments: _ExecInput) -> Sequence[TextContent]:
            ctx = get_current_execution_context()
            assert ctx is not None
            captured["parent_id"] = ctx.execution_id
            captured["parent_parent"] = ctx.parent_execution_id
            return executor.execute("child_tool", {"message": arguments.message})

    registry.register(ChildTool())
    registry.register(ParentTool())

    res = executor.execute("parent_tool", {"message": "nested"})
    assert res[0].text == "nested"
    assert captured["parent_parent"] is None
    assert captured["child_parent"] == captured["parent_id"]
    assert captured["child_id"] != captured["parent_id"]
    assert get_current_execution_context() is None


@pytest.mark.asyncio
async def test_concurrent_async_executions_isolate_context():
    registry = ToolRegistry()
    registry.register(_ContextAwareAsyncTool())
    executor = ToolExecutor(registry)

    results = await asyncio.gather(
        executor.execute_async("ctx_async_tool", {"message": "m1"}, metadata={"request_id": "r1"}),
        executor.execute_async("ctx_async_tool", {"message": "m2"}, metadata={"request_id": "r2"}),
        executor.execute_async("ctx_async_tool", {"message": "m3"}, metadata={"request_id": "r3"}),
    )

    texts = [r[0].text for r in results]
    assert ":root:r1:m1" in texts[0]
    assert ":root:r2:m2" in texts[1]
    assert ":root:r3:m3" in texts[2]
    exec_ids = {t.split(":")[1] for t in texts}
    assert len(exec_ids) == 3
    assert get_current_execution_context() is None


def test_end_to_end_sync_and_async_integration_with_lifecycle():
    # Sync end-to-end
    sync_registry = ToolRegistry()
    sync_tool = _ContextAwareSyncTool()
    sync_registry.register(sync_tool)
    sync_executor = ToolExecutor(sync_registry)

    with ToolLifecycle(sync_tool) as managed:
        assert managed is sync_tool
        r1 = sync_executor.execute("ctx_sync_tool", {"message": "one"})
        r2 = sync_executor.execute("ctx_sync_tool", {"message": "two"})
        assert r1[0].text.endswith(":one")
        assert r2[0].text.endswith(":two")

    # Async end-to-end
    async def run_async_e2e():
        async_registry = ToolRegistry()
        async_tool = _ContextAwareAsyncTool()
        async_registry.register(async_tool)
        async_executor = ToolExecutor(async_registry)

        async with ToolLifecycle(async_tool) as managed_async:
            assert managed_async is async_tool
            ar1 = await async_executor.execute_async("ctx_async_tool", {"message": "a1"})
            ar2 = await async_executor.execute_async("ctx_async_tool", {"message": "a2"})
            assert ar1[0].text.endswith(":a1")
            assert ar2[0].text.endswith(":a2")

    asyncio.run(run_async_e2e())
