"""
M0 Core Stabilization & M0.1 Verification regression test suite.

Covers sync/async execution, input/output validation, exception propagation,
JSON Schema compatibility, content types, resource lifecycle, cancellation,
timeout behavior, pickle serialization, environment variable safety, and
public API compatibility.
"""
import asyncio
import pickle
from typing import List, Optional, Sequence

import pytest
from pydantic import BaseModel, Field, ValidationError as PydanticValidationError

import simpletool
from simpletool import (
    AsyncSimpleTool,
    BoolContent,
    ErrorContent,
    SimpleInputModel,
    SimpleTool,
    TextContent,
)
from simpletool.errors import ValidationError
from simpletool.schema import NoTitleDescriptionJsonSchema


# ---------------------------------------------------------------------------
# Top-level models and tools (importable for pickle round-trip tests)
# ---------------------------------------------------------------------------

class EchoInput(SimpleInputModel):
    message: str = Field(description="The message to echo")
    repeat: int = Field(default=1, ge=1, description="Number of repetitions")


class NestedItem(BaseModel):
    label: str = Field(description="Item label")


class InheritedInput(EchoInput):
    tag: Optional[str] = Field(default=None, description="Optional tag")
    item: Optional[NestedItem] = Field(default=None, description="Optional nested item")


class PicklableSyncTool(SimpleTool):
    name = "picklable_sync_tool"
    description = "Sync tool used for execution and pickle regression tests"
    input_model = EchoInput

    def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        return [TextContent(text=arguments.message * arguments.repeat)]


class PicklableAsyncTool(AsyncSimpleTool):
    name = "picklable_async_tool"
    description = "Async tool used for execution and pickle regression tests"
    input_model = EchoInput

    async def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        await asyncio.sleep(0)
        return [TextContent(text=arguments.message * arguments.repeat)]


class BadOutputSyncTool(SimpleTool):
    name = "bad_output_sync_tool"
    description = "Sync tool with custom run returning invalid output"
    input_model = EchoInput

    def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        return ["not_a_content_instance"]  # type: ignore[list-item]


class BadOutputAsyncTool(AsyncSimpleTool):
    name = "bad_output_async_tool"
    description = "Async tool with custom run returning invalid output"
    input_model = EchoInput

    async def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        return ["not_a_content_instance"]  # type: ignore[list-item]


class RaisingSyncTool(SimpleTool):
    name = "raising_sync_tool"
    description = "Sync tool that raises a runtime error"
    input_model = EchoInput

    def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        raise RuntimeError("sync boom")


class RaisingAsyncTool(AsyncSimpleTool):
    name = "raising_async_tool"
    description = "Async tool that raises a runtime error"
    input_model = EchoInput

    async def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        raise RuntimeError("async boom")


class CancellableAsyncTool(AsyncSimpleTool):
    name = "cancellable_async_tool"
    description = "Async tool that sleeps so cancellation can be tested"
    input_model = EchoInput

    async def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        await asyncio.sleep(5)
        return [TextContent(text=arguments.message)]


class TimedAsyncTool(AsyncSimpleTool):
    name = "timed_async_tool"
    description = "Async tool that sleeps briefly for timeout testing"
    input_model = EchoInput

    async def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        await asyncio.sleep(0.1)
        return [TextContent(text=arguments.message)]


class FutureAsyncTool(AsyncSimpleTool):
    name = "future_async_tool"
    description = "Async tool returning a non-coroutine Future awaitable"
    input_model = EchoInput

    def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        fut = asyncio.get_running_loop().create_future()
        fut.set_result([TextContent(text=f"fut:{arguments.message}")])
        return fut  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 1. Core Sync & Async Execution + Validation + Exception Propagation
# ---------------------------------------------------------------------------

def test_sync_call_valid_and_invalid_input():
    tool = PicklableSyncTool()

    ok = tool({"message": "hi", "repeat": 2})
    assert len(ok) == 1
    assert isinstance(ok[0], TextContent)
    assert ok[0].text == "hihi"

    # Invalid input must be caught and returned as 400 ErrorContent (not raw PydanticValidationError)
    err = tool({"message": "hi", "repeat": "not_an_int"})
    assert len(err) == 1
    assert isinstance(err[0], ErrorContent)
    assert err[0].code == 400
    assert "Input validation error" in err[0].error

    # Missing required field
    missing = tool({})
    assert len(missing) == 1
    assert isinstance(missing[0], ErrorContent)
    assert missing[0].code == 400


@pytest.mark.asyncio
async def test_async_call_valid_and_invalid_input():
    tool = PicklableAsyncTool()

    ok = await tool({"message": "yo", "repeat": 3})
    assert len(ok) == 1
    assert isinstance(ok[0], TextContent)
    assert ok[0].text == "yoyoyo"

    # Invalid input must return 400 ErrorContent
    err = await tool({"message": "yo", "repeat": 0})
    assert len(err) == 1
    assert isinstance(err[0], ErrorContent)
    assert err[0].code == 400
    assert "Input validation error" in err[0].error


def test_sync_custom_run_cannot_bypass_output_validation():
    tool = BadOutputSyncTool()

    # Direct run() raises framework ValidationError
    with pytest.raises(ValidationError, match="Invalid output type"):
        tool.run(EchoInput(message="x"))

    # __call__() catches output ValidationError and returns 500 ErrorContent
    res = tool({"message": "x"})
    assert len(res) == 1
    assert isinstance(res[0], ErrorContent)
    assert res[0].code == 500
    assert "Output validation error" in res[0].error


@pytest.mark.asyncio
async def test_async_custom_run_cannot_bypass_output_validation():
    tool = BadOutputAsyncTool()

    with pytest.raises(ValidationError, match="Invalid output type"):
        await tool.run(EchoInput(message="x"))

    res = await tool({"message": "x"})
    assert len(res) == 1
    assert isinstance(res[0], ErrorContent)
    assert res[0].code == 500
    assert "Output validation error" in res[0].error


def test_sync_and_async_create_enforce_output_validation():
    def bad_sync_fn(arguments: EchoInput) -> List[TextContent]:
        return [123]  # type: ignore[list-item]

    sync_tool = SimpleTool.create("dyn_bad_sync", "Bad sync", EchoInput, bad_sync_fn)
    with pytest.raises(ValidationError, match="Invalid output type"):
        sync_tool.run(EchoInput(message="x"))

    async def bad_async_fn(arguments: EchoInput) -> List[TextContent]:
        return [123]  # type: ignore[list-item]

    async_tool = AsyncSimpleTool.create("dyn_bad_async", "Bad async", EchoInput, bad_async_fn, timeout=5.0)
    assert async_tool._timeout == 5.0
    with pytest.raises(ValidationError, match="Invalid output type"):
        asyncio.run(async_tool.run(EchoInput(message="x")))


def test_sync_and_async_exception_handling_parity():
    sync_tool = RaisingSyncTool()
    with pytest.raises(RuntimeError, match="sync boom"):
        sync_tool.run(EchoInput(message="x"))

    sync_res = sync_tool({"message": "x"})
    assert len(sync_res) == 1
    assert isinstance(sync_res[0], ErrorContent)
    assert sync_res[0].code == 500
    assert "sync boom" in sync_res[0].error

    async_tool = RaisingAsyncTool()
    with pytest.raises(RuntimeError, match="async boom"):
        asyncio.run(async_tool.run(EchoInput(message="x")))

    async_res = asyncio.run(async_tool({"message": "x"}))
    assert len(async_res) == 1
    assert isinstance(async_res[0], ErrorContent)
    assert async_res[0].code == 500
    assert "async boom" in async_res[0].error


def test_subclass_init_not_called_twice_and_missing_attrs_raise_validation_error():
    init_calls = []

    class ParentTool(SimpleTool):
        name = "parent_tool"
        description = "Parent tool"
        input_model = EchoInput

        def __init__(self):
            super().__init__()
            init_calls.append("parent")

        def run(self, arguments: EchoInput) -> Sequence[TextContent]:
            return [TextContent(text=arguments.message)]

    class ChildTool(ParentTool):
        name = "child_tool"
        description = "Child tool"

        def __init__(self):
            super().__init__()
            init_calls.append("child")

    child = ChildTool()
    assert init_calls == ["parent", "child"]
    assert child._process is not None

    # Missing name/description should raise ValidationError, not AttributeError
    with pytest.raises(ValidationError, match="name"):
        class NoNameTool(SimpleTool):
            description = "desc"
            input_model = EchoInput

            def run(self, arguments: EchoInput) -> Sequence[TextContent]:
                return []

    with pytest.raises(ValidationError, match="description"):
        class NoDescTool(SimpleTool):
            name = "no_desc"
            input_model = EchoInput

            def run(self, arguments: EchoInput) -> Sequence[TextContent]:
                return []


# ---------------------------------------------------------------------------
# 2. Pydantic v2, JSON Schema & Content Types
# ---------------------------------------------------------------------------

def test_pydantic_v2_schema_generator_and_descriptions():
    # SimpleInputModel preserves field descriptions by default
    schema = InheritedInput.model_json_schema()
    assert "title" not in schema
    assert schema["properties"]["message"]["description"] == "The message to echo"
    assert schema["properties"]["tag"]["description"] == "Optional tag"
    assert schema["properties"]["item"]["description"] == "Optional nested item"
    for prop in schema["properties"].values():
        assert "title" not in prop

    # NoTitleDescriptionJsonSchema works with Pydantic v2's schema_generator argument
    stripped = InheritedInput.model_json_schema(schema_generator=NoTitleDescriptionJsonSchema)
    assert "title" not in stripped
    assert "description" not in stripped
    for prop in stripped["properties"].values():
        assert "title" not in prop
        assert "description" not in prop
    if "$defs" in stripped:
        for def_schema in stripped["$defs"].values():
            assert "title" not in def_schema
            assert "description" not in def_schema

    # tool.to_json() uses NoTitleDescriptionJsonSchema without crashing (sync & async)
    for tool in (PicklableSyncTool(), PicklableAsyncTool()):
        tool_stripped = tool.to_json(InheritedInput, schema="no_title_description")
        assert "title" not in tool_stripped
        assert "description" not in tool_stripped["properties"]["message"]

        tool_full = tool.to_json(InheritedInput, schema="full")
        assert tool_full["properties"]["message"]["description"] == "The message to echo"


def test_non_mapping_input_produces_pydantic_validation_error():
    for bad_input in (123, None, ["a", "b"], "inputSchema", "plain string"):
        with pytest.raises(PydanticValidationError):
            EchoInput.model_validate(bad_input)

    # Also verify caller dict is not mutated in-place by _convert_camel_to_snake_names
    original = {"inputSchema": {"type": "object"}}
    converted = SimpleInputModel._convert_camel_to_snake_names(original)
    assert "inputSchema" in original
    assert converted == {"input_schema": {"type": "object"}}


def test_bool_content_type_canonical_and_legacy_compat():
    # Default type is now canonical "bool" (matching Content.type)
    b_default = BoolContent(bool=True)
    assert b_default.type == "bool"
    assert b_default.bool is True

    # Explicit type="bool" works
    b_explicit = BoolContent(type="bool", bool=False)
    assert b_explicit.type == "bool"
    assert b_explicit.bool is False

    # Legacy type="blob" remains accepted with DeprecationWarning
    with pytest.warns(DeprecationWarning, match="deprecated"):
        b_legacy = BoolContent(type="blob", bool=True)
    assert b_legacy.type == "blob"
    assert b_legacy.bool is True


def test_unparameterized_return_annotation_handled_gracefully():
    class UnparamTool(SimpleTool):
        name = "unparam_tool"
        description = "Returns unparameterized list"
        input_model = EchoInput

        def run(self, arguments: EchoInput) -> list:
            return [TextContent(text=arguments.message)]

    tool = UnparamTool()
    assert tool.output_schema is None
    res = tool({"message": "ok"})
    assert isinstance(res[0], TextContent)


# ---------------------------------------------------------------------------
# 3. Resource Lifecycle, Context Managers, Timeout & Cancellation
# ---------------------------------------------------------------------------

class _PlainCloseable:
    def __init__(self, log: List[str], label: str):
        self.log = log
        self.label = label
        self.closed = 0

    def close(self):
        self.closed += 1
        self.log.append(f"close:{self.label}")


class _SyncCMWithClose:
    def __init__(self, log: List[str], label: str):
        self.log = log
        self.label = label
        self.entered = 0
        self.closed = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.closed += 1
        self.log.append(f"exit:{self.label}")
        return False

    def close(self):
        self.closed += 1
        self.log.append(f"close:{self.label}")


class _AsyncCloseable:
    def __init__(self, log: List[str], label: str):
        self.log = log
        self.label = label
        self.closed = 0

    async def __aclose__(self):
        self.closed += 1
        self.log.append(f"aclose:{self.label}")


class _AsyncPublicAclose:
    def __init__(self, log: List[str], label: str):
        self.log = log
        self.label = label
        self.closed = 0

    async def aclose(self):
        self.closed += 1
        self.log.append(f"public_aclose:{self.label}")


class _AsyncCMWithAclose:
    def __init__(self, log: List[str], label: str):
        self.log = log
        self.label = label
        self.entered = 0
        self.closed = 0

    async def __aenter__(self):
        self.entered += 1
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.closed += 1
        self.log.append(f"aexit:{self.label}")
        return False

    async def __aclose__(self):
        self.closed += 1
        self.log.append(f"aclose:{self.label}")


def test_sync_resource_lifecycle_single_lifo_close_and_metadata_preserved():
    log: List[str] = []
    r1 = _PlainCloseable(log, "r1")
    r2 = _SyncCMWithClose(log, "r2")

    tool = PicklableSyncTool()
    original_input_schema = dict(tool.input_schema)
    original_output_schema = dict(tool.output_schema) if tool.output_schema else None

    with tool:
        tool._register_resource(r1)
        tool._register_resource(r2)
        tool._register_resource(r2)  # duplicate registration ignored

    # LIFO order, each closed exactly once
    assert r1.closed == 1
    assert r2.closed == 1
    assert log == ["exit:r2", "close:r1"]

    # Reusable metadata must survive cleanup() and context manager exit
    assert tool.input_schema == original_input_schema
    assert tool.output_schema == original_output_schema

    # Tool remains reusable in a second context manager block
    log2: List[str] = []
    r3 = _PlainCloseable(log2, "r3")
    with tool:
        tool._register_resource(r3)
        res = tool({"message": "again"})
        assert res[0].text == "again"
    assert r3.closed == 1


@pytest.mark.asyncio
async def test_async_resource_lifecycle_single_lifo_close_and_metadata_preserved():
    log: List[str] = []
    r1 = _PlainCloseable(log, "r1")
    r2 = _AsyncCloseable(log, "r2")
    r3 = _AsyncCMWithAclose(log, "r3")

    tool = PicklableAsyncTool()
    original_input_schema = dict(tool.input_schema)
    original_output_schema = dict(tool.output_schema) if tool.output_schema else None

    async with tool:
        await tool._register_resource(r1)
        await tool._register_resource(r2)
        await tool._register_resource(r3)
        await tool._register_resource(r3)  # duplicate registration ignored

    assert r1.closed == 1
    assert r2.closed == 1
    assert r3.closed == 1
    assert log == ["aexit:r3", "aclose:r2", "close:r1"]

    # Metadata survives __aexit__ / cleanup()
    assert tool.input_schema == original_input_schema
    assert tool.output_schema == original_output_schema

    # Repeated execution & context manager reuse works
    async with tool:
        res = await tool({"message": "repeat"})
        assert res[0].text == "repeat"


@pytest.mark.asyncio
async def test_async_timeout_and_disabled_timeout():
    # Timeout exceeded returns 408 ErrorContent
    t_short = TimedAsyncTool(timeout=0.02)
    res_to = await t_short({"message": "slow"})
    assert len(res_to) == 1
    assert isinstance(res_to[0], ErrorContent)
    assert res_to[0].code == 408
    assert "timed out" in res_to[0].error

    # timeout=0 disables timeout enforcement
    t_unlimited = TimedAsyncTool(timeout=0)
    res_ok = await t_unlimited({"message": "done"})
    assert len(res_ok) == 1
    assert isinstance(res_ok[0], TextContent)
    assert res_ok[0].text == "done"


@pytest.mark.asyncio
async def test_async_non_coroutine_future_awaitable():
    tool = FutureAsyncTool()
    res = await tool({"message": "ok"})
    assert len(res) == 1
    assert isinstance(res[0], TextContent)
    assert res[0].text == "fut:ok"


@pytest.mark.asyncio
async def test_async_manual_close_then_aexit_does_not_double_close():
    log: List[str] = []
    r1 = _AsyncPublicAclose(log, "pub")
    tool = PicklableAsyncTool()

    async with tool:
        await tool._register_resource(r1)
        await tool._close_all_resources()
        assert r1.closed == 1

    assert r1.closed == 1
    assert log == ["public_aclose:pub"]


@pytest.mark.asyncio
async def test_async_cleanup_exception_closes_remaining_and_preserves_primary_error():
    log: List[str] = []

    class FailingCM:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            log.append("fail_aexit")
            raise RuntimeError("cleanup failure")

    # 1) When no primary error occurred, cleanup error propagates after closing other resources
    tool1 = PicklableAsyncTool()
    good1 = _AsyncCMWithAclose(log, "good1")
    with pytest.raises(RuntimeError, match="cleanup failure"):
        async with tool1:
            await tool1._register_resource(good1)
            await tool1._register_resource(FailingCM())
    assert good1.closed == 1
    assert log == ["fail_aexit", "aexit:good1"]

    # 2) When a primary error occurred, cleanup error does not mask the primary exception
    log.clear()
    tool2 = PicklableAsyncTool()
    good2 = _AsyncCMWithAclose(log, "good2")
    with pytest.raises(ValueError, match="primary failure"):
        async with tool2:
            await tool2._register_resource(good2)
            await tool2._register_resource(FailingCM())
            raise ValueError("primary failure")
    assert good2.closed == 1
    assert log == ["fail_aexit", "aexit:good2"]


@pytest.mark.asyncio
async def test_async_cancellation_propagates_and_cleans_resources():
    log: List[str] = []
    r1 = _AsyncCMWithAclose(log, "cancel_res")
    tool = CancellableAsyncTool(timeout=10.0)

    async def runner():
        async with tool:
            await tool._register_resource(r1)
            await tool({"message": "wait"})

    task = asyncio.create_task(runner())
    await asyncio.sleep(0.05)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    # Resource was closed exactly once and tool state remains consistent
    assert r1.closed == 1
    assert tool._resources == []
    assert "message" in tool.input_schema["properties"]


@pytest.mark.asyncio
async def test_async_cancellation_during_cleanup_resets_state():
    cleanup_started = asyncio.Event()
    cleanup_cancelled = False

    class SlowCleanupCM:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            nonlocal cleanup_cancelled
            cleanup_started.set()
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cleanup_cancelled = True
                raise

    tool = PicklableAsyncTool()

    async def runner():
        async with tool:
            await tool._register_resource(SlowCleanupCM())

    task = asyncio.create_task(runner())
    await cleanup_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleanup_cancelled is True
    assert tool._resources == []


@pytest.mark.asyncio
async def test_async_context_manager_exception_propagates_with_cleanup():
    log: List[str] = []
    r1 = _AsyncCloseable(log, "err_res")
    tool = PicklableAsyncTool()

    with pytest.raises(ValueError, match="inner failure"):
        async with tool:
            await tool._register_resource(r1)
            raise ValueError("inner failure")

    assert r1.closed == 1


@pytest.mark.asyncio
async def test_async_weakref_callback_cleanup():
    tool = PicklableAsyncTool()

    def temp_cb():
        return None

    tool.add_callback(temp_cb)
    assert len(tool._callbacks) == 1
    del temp_cb
    tool._clean_callbacks()
    assert tool._callbacks == []


# ---------------------------------------------------------------------------
# 4. Pickle Serialization (No Global Class Metadata Mutation)
# ---------------------------------------------------------------------------

def test_pickle_roundtrip_sync_and_async_without_mutating_module():
    orig_sync_module = PicklableSyncTool.__module__
    orig_async_module = PicklableAsyncTool.__module__

    sync_tool = PicklableSyncTool()
    sync_bytes = pickle.dumps(sync_tool)
    assert PicklableSyncTool.__module__ == orig_sync_module

    restored_sync = pickle.loads(sync_bytes)
    assert restored_sync.name == sync_tool.name
    assert restored_sync.input_schema == sync_tool.input_schema
    assert restored_sync({"message": "pickled"})[0].text == "pickled"

    async_tool = PicklableAsyncTool(timeout=12.5)
    async_bytes = pickle.dumps(async_tool)
    assert PicklableAsyncTool.__module__ == orig_async_module

    restored_async = pickle.loads(async_bytes)
    assert restored_async.name == async_tool.name
    assert restored_async._timeout == 12.5
    assert asyncio.run(restored_async({"message": "apickled"}))[0].text == "apickled"


# ---------------------------------------------------------------------------
# 5. Environment Variable Safety (Sync & Async)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tool_cls", [PicklableSyncTool, PicklableAsyncTool])
def test_get_env_filtering_and_safety(monkeypatch, tool_cls):
    # Use synthetic test-only keys; never print real process environment values
    monkeypatch.setenv("SIMPLETOOL_TEST_PREFIX_A", "val_a")
    monkeypatch.setenv("SIMPLETOOL_TEST_API_KEY", "k1, k2")
    monkeypatch.setenv("UNRELATED_SECRET_SHOULD_NOT_LEAK", "do_not_expose")

    tool = tool_cls()

    # 1) Explicit prefix filter only returns matching keys
    prefixed = tool.get_env({}, prefix="SIMPLETOOL_TEST_")
    assert set(prefixed.keys()) == {"SIMPLETOOL_TEST_PREFIX_A", "SIMPLETOOL_TEST_API_KEY"}
    assert "UNRELATED_SECRET_SHOULD_NOT_LEAK" not in prefixed
    assert prefixed["SIMPLETOOL_TEST_API_KEY"] in {"k1", "k2"}

    # 2) Explicit allowed_keys filter
    allowed = tool.get_env({}, allowed_keys=["SIMPLETOOL_TEST_PREFIX_A"])
    assert allowed == {"SIMPLETOOL_TEST_PREFIX_A": "val_a"}

    # 3) include_os_environ=False never leaks process environment
    isolated = tool.get_env({"env": {"LOCAL_ONLY": "123"}}, include_os_environ=False)
    assert isolated == {"LOCAL_ONLY": "123"}

    # 4) Legacy unfiltered call emits DeprecationWarning (backward-compatible migration)
    with pytest.warns(DeprecationWarning, match="exposes all process environment variables"):
        legacy = tool.get_env({"env": {"SIMPLETOOL_TEST_PREFIX_A": "override"}})
    assert legacy["SIMPLETOOL_TEST_PREFIX_A"] == "override"

    # 5) Supports SimpleInputModel arguments safely (does not crash with AttributeError)
    model_res = tool.get_env(EchoInput(message="hi"), allowed_keys=["SIMPLETOOL_TEST_PREFIX_A"])
    assert model_res == {"SIMPLETOOL_TEST_PREFIX_A": "val_a"}


# ---------------------------------------------------------------------------
# 6. Public API Compatibility
# ---------------------------------------------------------------------------

def test_public_api_exports():
    expected = {
        "__version__",
        "SimpleTool",
        "AsyncSimpleTool",
        "Content",
        "TextContent",
        "ImageContent",
        "FileContent",
        "ResourceContent",
        "BoolContent",
        "ErrorContent",
        "get_valid_content_types",
        "validate_tool_output",
    }
    assert expected.issubset(set(simpletool.__all__))
    assert isinstance(simpletool.__version__, str) and simpletool.__version__
