"""
Tests for simpletool.registry (ToolRegistry).
"""
import threading
from typing import Sequence

import pytest
from pydantic import Field

from simpletool import AsyncSimpleTool, SimpleInputModel, SimpleTool, TextContent
from simpletool.errors import DuplicateToolError, ToolNotFoundError, ValidationError
from simpletool.registry import ToolRegistry


class _RegistryInput(SimpleInputModel):
    value: str = Field(description="Input value")


class _SyncSampleTool(SimpleTool):
    name = "sync_sample"
    description = "Sync sample tool"
    input_model = _RegistryInput

    def run(self, arguments: _RegistryInput) -> Sequence[TextContent]:
        return [TextContent(text=arguments.value)]


class _AsyncSampleTool(AsyncSimpleTool):
    name = "async_sample"
    description = "Async sample tool"
    input_model = _RegistryInput

    async def run(self, arguments: _RegistryInput) -> Sequence[TextContent]:
        return [TextContent(text=arguments.value)]


def test_register_get_contains_unregister_sync_and_async():
    registry = ToolRegistry()
    sync_tool = _SyncSampleTool()
    async_tool = _AsyncSampleTool()

    assert registry.contains("sync_sample") is False
    assert "sync_sample" not in registry
    assert len(registry) == 0

    registry.register(sync_tool)
    registry.register(async_tool)

    assert len(registry) == 2
    assert registry.contains("sync_sample") is True
    assert "async_sample" in registry
    assert registry.get("sync_sample") is sync_tool
    assert registry.get("async_sample") is async_tool
    assert set(registry.list_names()) == {"sync_sample", "async_sample"}
    assert set(registry.list_tools()) == {sync_tool, async_tool}

    removed = registry.unregister("sync_sample")
    assert removed is sync_tool
    assert registry.contains("sync_sample") is False
    assert len(registry) == 1


def test_duplicate_registration_and_explicit_replace():
    registry = ToolRegistry()
    first = _SyncSampleTool()
    second = _SyncSampleTool()

    registry.register(first)
    with pytest.raises(DuplicateToolError, match="sync_sample") as exc_info:
        registry.register(second)
    assert exc_info.value.code == 409
    assert registry.get("sync_sample") is first

    # Explicit replacement succeeds
    registry.register(second, replace=True)
    assert registry.get("sync_sample") is second


def test_invalid_tool_and_unknown_lookup_errors():
    registry = ToolRegistry()

    # Non-tool objects and uninstantiated tool classes are rejected
    for invalid in (None, "not_a_tool", 42, _SyncSampleTool):
        with pytest.raises(ValidationError):
            registry.register(invalid)

    with pytest.raises(ToolNotFoundError, match="missing_tool") as exc_info:
        registry.get("missing_tool")
    assert exc_info.value.code == 404

    with pytest.raises(ToolNotFoundError, match="missing_tool"):
        registry.unregister("missing_tool")

    # contains() never raises even on non-string
    assert registry.contains("missing_tool") is False
    assert registry.contains(123) is False  # type: ignore[arg-type]


def test_list_info_defensive_copy_and_clear_preserves_instances():
    registry = ToolRegistry()
    sync_tool = _SyncSampleTool()
    registry.register(sync_tool)

    infos = registry.list_info()
    assert len(infos) == 1
    assert infos[0]["name"] == "sync_sample"

    # Mutating returned metadata must not mutate the tool's internal schema
    infos[0]["input_schema"]["properties"]["value"]["description"] = "TAMPERED"
    assert sync_tool.input_schema["properties"]["value"]["description"] == "Input value"

    # clear() removes registrations without destroying tool instances
    registry.clear()
    assert len(registry) == 0
    assert registry.list_names() == []
    assert sync_tool({"value": "still works"})[0].text == "still works"


def test_thread_safe_concurrent_registry_operations():
    registry = ToolRegistry()
    errors = []

    def make_tool(idx: int) -> SimpleTool:
        def fn(arguments: _RegistryInput) -> Sequence[TextContent]:
            return [TextContent(text=arguments.value)]

        return SimpleTool.create(f"tool_{idx}", f"Tool {idx}", _RegistryInput, fn)

    def worker(worker_id: int):
        try:
            for i in range(25):
                t = make_tool(worker_id * 100 + i)
                registry.register(t)
                assert registry.contains(t.name)
                assert registry.get(t.name) is t
                _ = registry.list_names()
                _ = registry.list_tools()
                registry.unregister(t.name)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == []
    assert len(registry) == 0
