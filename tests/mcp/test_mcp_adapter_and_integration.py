"""
Adapter, strict JSON Schema semantics, safe unregistration, rollback, ToolExecutor integration,
and real MCP SDK v2 (modern 2026-07-28 + legacy + stdio + httpx2) integration tests.
"""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import json
import sys
from types import SimpleNamespace
from typing import Sequence

from pydantic import Field
import pytest

from simpletool import (
    ErrorContent,
    SimpleInputModel,
    SimpleTool,
    TextContent,
    ToolExecutor,
    ToolRegistry,
    get_current_execution_context,
)
from simpletool.errors import DuplicateToolError
from simpletool.mcp import (
    MCPClient,
    MCPToolConversionError,
    MCPToolMetadata,
    StdioTransportConfig,
    StreamableHTTPTransportConfig,
    convert_mcp_tool,
    register_mcp_tools,
    unregister_mcp_tools,
)


class _LocalInput(SimpleInputModel):
    value: int = Field(..., description="A number")


class _LocalTool(SimpleTool):
    name = "local_calc"
    description = "Ordinary local tool"
    input_model = _LocalInput

    def run(self, arguments: _LocalInput) -> Sequence[TextContent]:
        return [TextContent(text=str(arguments.value * 2))]


class _SpoofedLocalTool(SimpleTool):
    """Ordinary local tool that sets misleading MCP-like attributes."""

    name = "spoofed_local"
    description = "Local tool with forged attributes"
    input_model = _LocalInput
    _is_mcp_adapter = True
    mcp_server_name = "server_one"
    mcp_tool_name = "spoofed_local"

    def run(self, arguments: _LocalInput) -> Sequence[TextContent]:
        return [TextContent(text=str(arguments.value))]


class _MockMCPSession:
    def __init__(self, tools, handler):
        self._tools = tools
        self._handler = handler
        self.calls = []

    async def initialize(self):
        return None

    async def list_tools(self):
        return SimpleNamespace(tools=self._tools, next_cursor=None)

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return await self._handler(name, arguments or {})


@pytest.mark.asyncio
async def test_register_execute_context_structured_and_error_results():
    tools = [
        SimpleNamespace(
            name="add",
            description="Add two integers",
            input_schema={
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "First number"},
                    "b": {"type": "integer", "description": "Second number"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        ),
        SimpleNamespace(
            name="fail_tool",
            description="Always returns MCP is_error=True",
            input_schema={"type": "object", "properties": {}},
        ),
    ]

    observed_contexts = []

    async def handler(name, args):
        observed_contexts.append(get_current_execution_context())
        if name == "add":
            total = args["a"] + args["b"]
            return SimpleNamespace(
                is_error=False,
                content=[SimpleNamespace(type="text", text=f"sum={total}")],
                structured_content={"sum": total},
            )
        return SimpleNamespace(
            is_error=True,
            content=[SimpleNamespace(type="text", text="remote failure detail")],
            structured_content={"reason": "bad_state"},
        )

    session = _MockMCPSession(tools, handler)
    registry = ToolRegistry()
    executor = ToolExecutor(registry)

    async with MCPClient("math_srv", session=session) as client:
        names = await register_mcp_tools(client, registry, namespace_tools=True)
        assert names == ["math_srv__add", "math_srv__fail_tool"]

        result = await executor.execute_async(
            "math_srv__add",
            {"a": 4, "b": 9},
            metadata={"request_id": "req-123"},
        )
        assert len(result) == 2
        assert isinstance(result[0], TextContent)
        assert result[0].text == "sum=13"
        assert isinstance(result[1], TextContent)
        assert json.loads(result[1].text) == {"sum": 13}
        assert session.calls == [("add", {"a": 4, "b": 9})]
        assert observed_contexts[0] is not None
        assert observed_contexts[0].tool_name == "math_srv__add"
        assert observed_contexts[0].metadata["request_id"] == "req-123"

        err_result = await executor.execute_async(
            "math_srv__fail_tool",
            {},
            metadata={"request_id": "req-124"},
        )
        assert len(err_result) == 1
        assert isinstance(err_result[0], ErrorContent)
        assert "remote failure detail" in err_result[0].error
        assert err_result[0].data["structured_content"] == {"reason": "bad_state"}


@pytest.mark.asyncio
async def test_strict_json_schema_optional_vs_nullable_coercion_and_null_preservation():
    schema = {
        "type": "object",
        "properties": {
            "opt_str": {"type": "string"},
            "nullable_str": {"type": ["string", "null"]},
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
            "ratio": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 10.0},
            "flag": {"type": "boolean"},
            "nested": {
                "type": "object",
                "properties": {
                    "opt_label": {"type": "string"},
                    "nullable_note": {"type": ["string", "null"]},
                },
                "additionalProperties": False,
            },
        },
        "required": ["count"],
        "additionalProperties": False,
    }

    async def handler(name, args):
        return SimpleNamespace(
            is_error=False,
            content=[SimpleNamespace(type="text", text=json.dumps(args, sort_keys=True))],
            structured_content=None,
        )

    session = _MockMCPSession([], handler)
    async with MCPClient("strict_srv", session=session) as client:
        meta = MCPToolMetadata(name="strict_sem", server_name="strict_srv", input_schema=schema)
        tool = convert_mcp_tool(client, meta)
        assert tool.input_schema == schema

        registry = ToolRegistry()
        registry.register(tool)
        executor = ToolExecutor(registry)

        # Invalid cases: MUST all be rejected locally with ZERO remote calls
        invalid_payloads = [
            {"count": 2, "opt_str": None},          # Optional non-nullable explicitly null
            {"count": True},                         # Bool supplied to integer
            {"count": False},                        # Bool supplied to integer
            {"count": "5"},                          # String supplied to integer
            {"count": 2, "ratio": True},             # Bool supplied to number
            {"count": 2, "ratio": "2.5"},            # String supplied to number
            {"count": 2, "flag": "true"},            # String supplied to boolean
            {"count": 2, "flag": 1},                 # Int supplied to boolean
            {"count": 2, "nested": {"opt_label": None}},  # Nested non-nullable explicitly null
            {"count": 2, "extra_field": "nope"},     # additionalProperties: false
        ]
        for bad in invalid_payloads:
            res = await executor.execute_async("strict_sem", bad)
            assert len(res) == 1
            assert isinstance(res[0], ErrorContent), f"Expected ErrorContent for {bad}"
        assert len(session.calls) == 0

        # Valid 1: optional non-nullable omitted -> NOT sent to remote tool
        ok1 = await executor.execute_async("strict_sem", {"count": 3})
        assert isinstance(ok1[0], TextContent)
        assert session.calls[-1] == ("strict_sem", {"count": 3})

        # Valid 2: nullable explicitly null (root & nested) -> PRESERVED in remote call args
        # Also verifies JSON Schema number accepts both integer and float values
        ok2 = await executor.execute_async(
            "strict_sem",
            {
                "count": 4,
                "ratio": 5,
                "flag": True,
                "nullable_str": None,
                "nested": {"nullable_note": None},
            },
        )
        assert isinstance(ok2[0], TextContent)
        assert session.calls[-1] == (
            "strict_sem",
            {
                "count": 4,
                "ratio": 5,
                "flag": True,
                "nullable_str": None,
                "nested": {"nullable_note": None},
            },
        )

        # Valid 3: float accepted for number
        ok3 = await executor.execute_async("strict_sem", {"count": 5, "ratio": 2.75})
        assert isinstance(ok3[0], TextContent)
        assert session.calls[-1] == ("strict_sem", {"count": 5, "ratio": 2.75})


@pytest.mark.asyncio
async def test_json_schema_constraints_and_default_validation():
    schema = {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["fast", "accurate"]},
            "version": {"const": 1},
            "code": {"type": "string", "minLength": 3, "maxLength": 6, "pattern": r"^[A-Z]+$"},
            "tags": {
                "type": "array",
                "items": {"type": "string", "minLength": 2},
                "minItems": 1,
                "maxItems": 3,
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
        },
        "required": ["mode", "version", "code", "tags"],
        "additionalProperties": False,
    }

    async def handler(name, args):
        return SimpleNamespace(is_error=False, content=[SimpleNamespace(type="text", text="ok")], structured_content=None)

    session = _MockMCPSession([], handler)
    async with MCPClient("c_srv", session=session) as client:
        meta = MCPToolMetadata(name="constrained", server_name="c_srv", input_schema=schema)
        tool = convert_mcp_tool(client, meta)
        registry = ToolRegistry()
        registry.register(tool)
        executor = ToolExecutor(registry)

        valid = {"mode": "fast", "version": 1, "code": "ABC", "tags": ["py", "go"]}
        for bad in (
            {**valid, "mode": "slow"},
            {**valid, "version": True},  # bool True must NOT equal const 1
            {**valid, "code": "ab"},
            {**valid, "tags": []},
            {**valid, "tags": ["a"]},
            {**valid, "tags": ["aa", "bb", "cc", "dd"]},
        ):
            res = await executor.execute_async("constrained", bad)
            assert isinstance(res[0], ErrorContent), f"Expected ErrorContent for {bad}"
        assert len(session.calls) == 0

        res = await executor.execute_async("constrained", valid)
        assert isinstance(res[0], TextContent)
        assert len(session.calls) == 1

        # Invalid declared defaults MUST be rejected at conversion time
        for bad_default_schema in (
            {"type": "object", "properties": {"n": {"type": "integer", "minimum": 5, "default": 1}}},
            {"type": "object", "properties": {"s": {"type": "string", "default": 123}}},
            {"type": "object", "properties": {"n": {"type": "integer", "default": True}}},
        ):
            bad_meta = MCPToolMetadata(name="bad_def", server_name="c_srv", input_schema=bad_default_schema)
            with pytest.raises(MCPToolConversionError, match="invalid default"):
                convert_mcp_tool(client, bad_meta)


@pytest.mark.asyncio
async def test_unsupported_json_schema_keywords_rejected_during_conversion():
    session = _MockMCPSession([], lambda n, a: None)
    async with MCPClient("unsupported_srv", session=session) as client:
        for bad_schema in (
            {"type": "object", "properties": {"x": {"$ref": "#/$defs/Foo"}}},
            {"type": "object", "properties": {"x": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}},
            {"type": "object", "properties": {"x": {"anyOf": [{"type": "string"}]}}},
            {"type": "object", "allOf": [{"type": "object"}]},
            {"type": "object", "properties": {"x": {"type": "string", "format": "email"}}},
            {"type": "object", "properties": {}, "minProperties": 1},
            {"type": "object", "properties": {}, "additionalProperties": {"type": "string"}},
        ):
            meta = MCPToolMetadata(name="bad_schema_tool", server_name="unsupported_srv", input_schema=bad_schema)
            with pytest.raises(MCPToolConversionError):
                convert_mcp_tool(client, meta)


@pytest.mark.asyncio
async def test_safe_unregistration_blocks_local_and_spoofed_tools():
    srv1_tools = [
        SimpleNamespace(name="search", description="S1 search", input_schema={"type": "object", "properties": {}}),
        SimpleNamespace(name="fetch", description="S1 fetch", input_schema={"type": "object", "properties": {}}),
    ]
    srv2_tools = [
        SimpleNamespace(name="search", description="S2 search", input_schema={"type": "object", "properties": {}}),
    ]

    async def noop(name, args):
        return SimpleNamespace(is_error=False, content=[SimpleNamespace(type="text", text="ok")], structured_content=None)

    registry = ToolRegistry()
    registry.register(_LocalTool())
    registry.register(_SpoofedLocalTool())

    async with MCPClient("server_one", session=_MockMCPSession(srv1_tools, noop)) as c1, MCPClient(
        "server_two", session=_MockMCPSession(srv2_tools, noop)
    ) as c2:
        await register_mcp_tools(c1, registry, namespace_tools=True)
        await register_mcp_tools(c2, registry, namespace_tools=True)

        # Ordinary local AND spoofed local tools MUST NOT be removed
        assert unregister_mcp_tools(registry, tool_names=["local_calc", "spoofed_local"]) == []
        assert registry.contains("local_calc") is True
        assert registry.contains("spoofed_local") is True

        # Wrong server_name ownership check
        assert (
            unregister_mcp_tools(registry, server_name="server_one", tool_names=["server_two__search", "spoofed_local"])
            == []
        )
        assert registry.contains("server_two__search") is True
        assert registry.contains("spoofed_local") is True

        # Selective removal with matching server_name + tool_names
        assert unregister_mcp_tools(registry, server_name="server_one", tool_names=["server_one__fetch"]) == [
            "server_one__fetch"
        ]
        assert registry.contains("server_one__fetch") is False

        # Removing remaining tools for server_one leaves local, spoofed, and server_two intact
        assert unregister_mcp_tools(registry, server_name="server_one") == ["server_one__search"]
        assert registry.contains("local_calc") is True
        assert registry.contains("spoofed_local") is True
        assert registry.contains("server_two__search") is True


@pytest.mark.asyncio
async def test_registration_collision_and_rollback_preserve_existing_tools():
    async def noop(name, args):
        return SimpleNamespace(is_error=False, content=[SimpleNamespace(type="text", text="ok")], structured_content=None)

    registry = ToolRegistry()
    registry.register(_LocalTool())

    srv_a_tools = [
        SimpleNamespace(name="srv_a_tool", description="A", input_schema={"type": "object", "properties": {}}),
    ]
    srv_b_tools = [
        SimpleNamespace(name="new_b_tool", description="B1", input_schema={"type": "object", "properties": {}}),
        SimpleNamespace(name="local_calc", description="Collision", input_schema={"type": "object", "properties": {}}),
    ]

    async with MCPClient("srv_a", session=_MockMCPSession(srv_a_tools, noop)) as ca, MCPClient(
        "srv_b", session=_MockMCPSession(srv_b_tools, noop)
    ) as cb:
        await register_mcp_tools(ca, registry)
        with pytest.raises(DuplicateToolError):
            await register_mcp_tools(cb, registry, replace=False)

        assert registry.contains("new_b_tool") is False
        assert registry.contains("local_calc") is True
        assert registry.get("local_calc").description == "Ordinary local tool"
        assert registry.contains("srv_a_tool") is True


@pytest.mark.asyncio
async def test_real_mcp_sdk_v2_modern_and_legacy_protocol_negotiation_with_pagination():
    """
    Real MCP Python SDK v2 in-memory integration test verifying:
    - Modern 2026-07-28 protocol negotiation (protocol_mode="auto")
    - Legacy 2025-11-25 handshake (protocol_mode="legacy")
    - Multi-page tool discovery pagination across pages
    - Tool execution via ToolExecutor in both protocol eras (structured + error results)
    """
    mcp_server_mod = pytest.importorskip("mcp.server")
    mcp_types = pytest.importorskip("mcp.types")
    mcp_memory = pytest.importorskip("mcp.shared.memory")

    multiply_schema = {
        "type": "object",
        "properties": {
            "x": {"type": "integer", "minimum": 0},
            "y": {"type": "integer", "minimum": 0},
            "note": {"type": ["string", "null"]},
        },
        "required": ["x", "y"],
        "additionalProperties": False,
    }

    async def on_list_tools(ctx, params):
        cursor = params.cursor if params is not None else None
        if cursor is None:
            return mcp_types.ListToolsResult(
                tools=[
                    mcp_types.Tool(
                        name="multiply",
                        description="Multiply two non-negative integers",
                        input_schema=multiply_schema,
                    )
                ],
                next_cursor="page_2",
            )
        assert cursor == "page_2"
        return mcp_types.ListToolsResult(
            tools=[
                mcp_types.Tool(
                    name="always_error",
                    description="Returns an MCP error result",
                    input_schema={"type": "object", "properties": {}},
                )
            ],
            next_cursor=None,
        )

    async def on_call_tool(ctx, params):
        if params.name == "always_error":
            return mcp_types.CallToolResult(
                content=[mcp_types.TextContent(type="text", text="simulated tool error")],
                is_error=True,
            )
        assert params.name == "multiply"
        args = params.arguments or {}
        product = args["x"] * args["y"]
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=str(product))],
            structured_content={"product": product, "note_received": "note" in args, "note": args.get("note")},
            is_error=False,
        )

    server = mcp_server_mod.Server(
        "in-memory-test-server",
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )

    @asynccontextmanager
    async def memory_transport():
        async with mcp_memory.create_client_server_memory_streams() as (client_streams, server_streams):
            server_task = asyncio.create_task(
                server.run(
                    server_streams[0],
                    server_streams[1],
                    server.create_initialization_options(),
                )
            )
            try:
                yield client_streams
            finally:
                server_task.cancel()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass

    # 1. Modern 2026-07-28 negotiation (default mode="auto")
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    async with MCPClient("mem_modern", transport_factory=memory_transport, protocol_mode="auto") as client:
        assert client.protocol_version == "2026-07-28"
        registered = await register_mcp_tools(client, registry, namespace_tools=True)
        assert registered == ["mem_modern__multiply", "mem_modern__always_error"]

        res = await executor.execute_async(
            "mem_modern__multiply",
            {"x": 6, "y": 7, "note": None},
            metadata={"trace": "m3-modern"},
        )
        assert len(res) == 2
        assert isinstance(res[0], TextContent) and res[0].text == "42"
        assert json.loads(res[1].text) == {"product": 42, "note_received": True, "note": None}

        err = await executor.execute_async("mem_modern__always_error", {})
        assert len(err) == 1 and isinstance(err[0], ErrorContent)
        assert "simulated tool error" in err[0].error

    # 2. Legacy 2025-11-25 handshake (protocol_mode="legacy")
    legacy_registry = ToolRegistry()
    legacy_executor = ToolExecutor(legacy_registry)
    async with MCPClient("mem_legacy", transport_factory=memory_transport, protocol_mode="legacy") as client:
        assert client.protocol_version == "2025-11-25"
        registered = await register_mcp_tools(client, legacy_registry, namespace_tools=True)
        assert registered == ["mem_legacy__multiply", "mem_legacy__always_error"]

        res = await legacy_executor.execute_async("mem_legacy__multiply", {"x": 3, "y": 5})
        assert len(res) == 2
        assert isinstance(res[0], TextContent) and res[0].text == "15"
        assert json.loads(res[1].text) == {"product": 15, "note_received": False, "note": None}


@pytest.mark.asyncio
async def test_real_mcp_sdk_v2_stdio_modern_negotiation_and_env_propagation():
    """
    Real stdio subprocess integration test verifying modern 2026-07-28 negotiation,
    StdioServerParameters env propagation, tool execution, and clean shutdown.
    """
    pytest.importorskip("mcp.client.stdio")
    pytest.importorskip("mcp.server.stdio")

    server_script = (
        "import asyncio, os\n"
        "from mcp.server import Server\n"
        "from mcp.server.stdio import stdio_server\n"
        "from mcp import types\n"
        "async def on_list_tools(ctx, params):\n"
        "    return types.ListToolsResult(tools=[\n"
        "        types.Tool(name='echo_env', description='Echo env var', input_schema={'type': 'object', 'properties': {}})\n"
        "    ])\n"
        "async def on_call_tool(ctx, params):\n"
        "    val = os.environ.get('SIMPLETOOL_MCP_TEST_TOKEN', 'missing')\n"
        "    return types.CallToolResult(content=[types.TextContent(type='text', text=val)], is_error=False)\n"
        "async def main():\n"
        "    srv = Server('stdio-test', on_list_tools=on_list_tools, on_call_tool=on_call_tool)\n"
        "    async with stdio_server() as (r, w):\n"
        "        await srv.run(r, w, srv.create_initialization_options())\n"
        "asyncio.run(main())\n"
    )

    cfg = StdioTransportConfig(
        command=sys.executable,
        args=["-c", server_script],
        env={"SIMPLETOOL_MCP_TEST_TOKEN": "stdio-secret-verified"},
    )
    assert "stdio-secret-verified" not in repr(cfg)

    registry = ToolRegistry()
    executor = ToolExecutor(registry)

    async with MCPClient("stdio_real", transport=cfg) as client:
        assert client.protocol_version == "2026-07-28"
        registered = await register_mcp_tools(client, registry, namespace_tools=True)
        assert registered == ["stdio_real__echo_env"]

        res = await executor.execute_async("stdio_real__echo_env", {})
        assert len(res) == 1
        assert isinstance(res[0], TextContent)
        assert res[0].text == "stdio-secret-verified"


@pytest.mark.asyncio
async def test_real_mcp_sdk_v2_httpx2_client_builder():
    """Verify real httpx2.AsyncClient construction with MCP SDK v2 streaming timeouts and cleanup."""
    httpx2 = pytest.importorskip("httpx2")
    pytest.importorskip("mcp.client.streamable_http")

    cfg = StreamableHTTPTransportConfig(
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer secret-real-httpx2"},
        timeout=25.0,
        read_timeout=300.0,
    )
    client = MCPClient("real_httpx2", transport=cfg)
    async with AsyncExitStack() as stack:
        http_client = client._build_owned_httpx2_client(stack)
        assert isinstance(http_client, httpx2.AsyncClient)
        assert http_client.headers["Authorization"] == "Bearer secret-real-httpx2"
        assert http_client.timeout.connect == 25.0
        assert http_client.timeout.read == 300.0
    assert http_client.is_closed is True
