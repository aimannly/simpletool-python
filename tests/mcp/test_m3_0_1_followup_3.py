"""
Regression and real MCP SDK v2 wire-protocol integration tests for M3.0.1 Follow-Up Revision 3:
- Task A: Real ClientSession.discover() modern negotiation, single -32022 mutual-version retry,
  protocol adoption (protocol_version / server_capabilities / instructions / server_info),
  no -32022 legacy downgrade, bounded retry on repeated -32022, genuine -32601 legacy
  initialize() fallback, and clean failure teardown.
- Task B: ImageContent.description, FileContent.description, ResourceContent.description, and
  embedded TextContent description preservation without native field collisions.
"""
import asyncio
import base64
from contextlib import asynccontextmanager

import pytest

from simpletool import (
    FileContent,
    ImageContent,
    ResourceContent,
    TextContent,
    ToolExecutor,
    ToolRegistry,
)
from simpletool.mcp import (
    MCPClient,
    MCPConnectionError,
    MCPToolResult,
    register_mcp_tools,
)
from simpletool.mcp.adapter import _convert_mcp_result_to_content


# ---------------------------------------------------------------------------
# Task B: ImageContent & Embedded Resource Description Preservation (6 cases)
# ---------------------------------------------------------------------------

def test_task_b_image_and_embedded_resource_description_preservation():
    img_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")
    blob_b64 = base64.b64encode(b"fake-pdf-bytes").decode("ascii")

    # 1. Image with description, MIME type, annotations, additional metadata, and colliding 'image' key
    out1 = _convert_mcp_result_to_content(
        MCPToolResult(
            tool_name="t",
            server_name="s",
            raw_items=(
                {
                    "type": "image",
                    "data": img_b64,
                    "mime_type": "image/png",
                    "description": "Architecture diagram",
                    "annotations": {"audience": ["user"]},
                    "custom_tag": "v3",
                    "image": "do-not-overwrite-native-image",
                },
            ),
        )
    )
    assert len(out1) == 1 and isinstance(out1[0], ImageContent)
    assert out1[0].image == img_b64
    assert out1[0].mime_type == "image/png"
    assert out1[0].description == "Architecture diagram"
    assert out1[0].model_extra["annotations"] == {"audience": ["user"]}
    assert out1[0].model_extra["custom_tag"] == "v3"
    assert "description" not in out1[0].model_extra

    # 2. Image without description
    out2 = _convert_mcp_result_to_content(
        MCPToolResult(
            tool_name="t",
            server_name="s",
            raw_items=({"type": "image", "data": img_b64, "mime_type": "image/jpeg"},),
        )
    )
    assert isinstance(out2[0], ImageContent) and out2[0].description is None

    # 3. Image with explicit description=None
    out3 = _convert_mcp_result_to_content(
        MCPToolResult(
            tool_name="t",
            server_name="s",
            raw_items=({"type": "image", "data": img_b64, "mime_type": "image/png", "description": None},),
        )
    )
    assert isinstance(out3[0], ImageContent) and out3[0].description is None

    # 4. Embedded text resource with description
    out4 = _convert_mcp_result_to_content(
        MCPToolResult(
            tool_name="t",
            server_name="s",
            raw_items=(
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///notes.txt",
                        "text": "hello world",
                        "mime_type": "text/plain",
                        "description": "Plain text note",
                    },
                },
            ),
        )
    )
    assert isinstance(out4[0], TextContent) and out4[0].text == "hello world"
    assert out4[0].model_extra["description"] == "Plain text note"
    assert out4[0].model_extra["mcp_resource_uri"] == "file:///notes.txt"

    # 5. Embedded binary resource with description -> FileContent.description
    out5 = _convert_mcp_result_to_content(
        MCPToolResult(
            tool_name="t",
            server_name="s",
            raw_items=(
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///report.pdf",
                        "blob": blob_b64,
                        "mime_type": "application/pdf",
                        "description": "Quarterly report PDF",
                    },
                },
            ),
        )
    )
    assert isinstance(out5[0], FileContent) and out5[0].file == blob_b64
    assert out5[0].description == "Quarterly report PDF"
    assert out5[0].mime_type == "application/pdf"

    # 6. Embedded URI-only resource with description -> ResourceContent.description
    out6 = _convert_mcp_result_to_content(
        MCPToolResult(
            tool_name="t",
            server_name="s",
            raw_items=(
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///ref.dat",
                        "mime_type": "application/octet-stream",
                        "description": "External reference",
                    },
                },
            ),
        )
    )
    assert isinstance(out6[0], ResourceContent) and out6[0].description == "External reference"


# ---------------------------------------------------------------------------
# Task A: Real MCP SDK v2 Wire-Level Protocol Negotiation & Adoption Tests
# ---------------------------------------------------------------------------

def _make_raw_jsonrpc_transport(handler):
    """
    Create a real in-memory MCP transport using mcp.shared.memory where a low-level
    JSON-RPC responder coroutine drives exact wire responses for ClientSession.
    """
    mcp_memory = pytest.importorskip("mcp.shared.memory")
    mcp_msg = pytest.importorskip("mcp.shared.message")
    mcp_types = pytest.importorskip("mcp.types")
    closed = {"count": 0}

    @asynccontextmanager
    async def transport():
        async with mcp_memory.create_client_server_memory_streams() as (client_streams, server_streams):
            server_read, server_write = server_streams

            async def responder():
                async for incoming in server_read:
                    msg = incoming.message
                    if isinstance(msg, mcp_types.JSONRPCRequest):
                        reply = handler(msg.id, msg.method, msg.params)
                        if reply is not None:
                            await server_write.send(mcp_msg.SessionMessage(reply))

            task = asyncio.create_task(responder())
            try:
                yield client_streams
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                closed["count"] += 1

    return transport, closed


@pytest.mark.asyncio
async def test_real_sdk_modern_32022_single_retry_adopts_protocol_and_lists_tools():
    """
    Real ClientSession.discover() against a low-level JSON-RPC server that responds to the
    initial server/discover with -32022 (supported=['2026-07-28', '2025-11-25']), then succeeds
    on the single retry: verifies protocol adoption, zero initialize() calls, and working list_tools().
    """
    mcp_types = pytest.importorskip("mcp.types")
    methods_seen = []

    def handler(req_id, method, params):
        methods_seen.append(method)
        if method == "server/discover" and methods_seen.count("server/discover") == 1:
            return mcp_types.JSONRPCError(
                jsonrpc="2.0",
                id=req_id,
                error=mcp_types.ErrorData(
                    code=-32022,
                    message="Unsupported protocol version",
                    data={
                        "supported": ["2026-07-28", "2025-11-25"],
                        "requested": "2026-07-28",
                    },
                ),
            )
        if method == "server/discover":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "supportedVersions": ["2026-07-28"],
                    "instructions": "Modern wire server",
                    "capabilities": {"tools": {}},
                },
            )
        if method == "tools/list":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "tools": [{"name": "ping", "description": "Ping", "inputSchema": {"type": "object"}}],
                    "cacheScope": "private",
                    "resultType": "complete",
                    "ttlMs": 60000,
                },
            )
        return None

    transport, closed = _make_raw_jsonrpc_transport(handler)
    async with MCPClient("wire_retry", transport_factory=transport, protocol_mode="auto") as client:
        assert methods_seen == ["server/discover", "server/discover"]
        assert "initialize" not in methods_seen
        assert client.protocol_version == "2026-07-28"
        assert client.session.protocol_version == "2026-07-28"
        assert client.session.discover_result is not None
        assert client.session.server_capabilities is not None
        assert client.session.server_capabilities.tools is not None
        assert client.session.instructions == "Modern wire server"

        tools = await client.list_tools()
        assert [t.name for t in tools] == ["ping"]

    assert closed["count"] == 1


@pytest.mark.asyncio
async def test_real_sdk_32022_no_common_modern_and_repeated_32022_never_downgrade():
    """
    Real ClientSession.discover() against:
    - -32022 with supported=['2025-11-25'] (no common modern protocol) -> NO initialize() fallback, clean teardown.
    - Repeated -32022 with supported=['2026-07-28'] -> bounded to 2 probes (no 3rd retry), NO initialize(), clean teardown.
    """
    mcp_types = pytest.importorskip("mcp.types")

    # 1. Disjoint modern-only server (no common modern version and no legacy handshake version)
    seen_1 = []

    def handler_modern_incompatible(req_id, method, params):
        seen_1.append(method)
        return mcp_types.JSONRPCError(
            jsonrpc="2.0",
            id=req_id,
            error=mcp_types.ErrorData(
                code=-32022,
                message="Unsupported protocol version",
                data={
                    "supported": ["2099-01-01"],
                    "requested": "2026-07-28",
                },
            ),
        )

    transport_1, closed_1 = _make_raw_jsonrpc_transport(handler_modern_incompatible)
    c1 = MCPClient("no_common_modern", transport_factory=transport_1, protocol_mode="auto")
    with pytest.raises(MCPConnectionError, match="Unsupported protocol version"):
        await c1.connect()
    assert seen_1 == ["server/discover"]
    assert "initialize" not in seen_1
    assert c1.is_connected is False
    assert closed_1["count"] == 1

    # 2. Repeated -32022 (bounded retry: initial + 1 retry = 2 probes max)
    seen_2 = []

    def handler_repeated(req_id, method, params):
        seen_2.append(method)
        return mcp_types.JSONRPCError(
            jsonrpc="2.0",
            id=req_id,
            error=mcp_types.ErrorData(
                code=-32022,
                message="Still unsupported",
                data={
                    "supported": ["2026-07-28"],
                    "requested": "2026-07-28",
                },
            ),
        )

    transport_2, closed_2 = _make_raw_jsonrpc_transport(handler_repeated)
    c2 = MCPClient("repeated_32022", transport_factory=transport_2, protocol_mode="auto")
    with pytest.raises(MCPConnectionError, match="Still unsupported"):
        await c2.connect()
    assert seen_2 == ["server/discover", "server/discover"]
    assert "initialize" not in seen_2
    assert c2.is_connected is False
    assert closed_2["count"] == 1


@pytest.mark.asyncio
async def test_real_sdk_32601_legacy_fallback_adopts_2025_and_lists_tools():
    """
    Real ClientSession against a genuine legacy server returning -32601 (Method not found)
    for server/discover -> falls back to initialize(), adopts 2025-11-25, and lists tools.
    """
    mcp_types = pytest.importorskip("mcp.types")
    methods_seen = []

    def handler(req_id, method, params):
        methods_seen.append(method)
        if method == "server/discover":
            return mcp_types.JSONRPCError(
                jsonrpc="2.0",
                id=req_id,
                error=mcp_types.ErrorData(code=-32601, message="Method not found"),
            )
        if method == "initialize":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "protocolVersion": "2025-11-25",
                    "serverInfo": {"name": "legacy-wire-srv", "version": "0.9.0"},
                    "capabilities": {"tools": {}},
                },
            )
        if method == "tools/list":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={"tools": [{"name": "legacy_ping", "description": "Legacy", "inputSchema": {"type": "object"}}]},
            )
        return None

    transport, closed = _make_raw_jsonrpc_transport(handler)
    async with MCPClient("wire_legacy", transport_factory=transport, protocol_mode="auto") as client:
        assert methods_seen == ["server/discover", "initialize"]
        assert client.protocol_version == "2025-11-25"
        assert client.session.server_info is not None
        assert client.session.server_info.name == "legacy-wire-srv"

        tools = await client.list_tools()
        assert [t.name for t in tools] == ["legacy_ping"]

    assert closed["count"] == 1


@pytest.mark.asyncio
async def test_real_sdk_image_content_with_annotations_and_mime_through_executor():
    """Real MCP SDK v2 Server returning ImageContent with annotations & MIME type."""
    mcp_server_mod = pytest.importorskip("mcp.server")
    mcp_types = pytest.importorskip("mcp.types")
    mcp_memory = pytest.importorskip("mcp.shared.memory")

    img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")

    async def on_list_tools(ctx, params):
        return mcp_types.ListToolsResult(
            tools=[mcp_types.Tool(name="chart", description="Render chart", input_schema={"type": "object"})]
        )

    async def on_call_tool(ctx, params):
        return mcp_types.CallToolResult(
            content=[
                mcp_types.ImageContent(
                    type="image",
                    data=img_b64,
                    mime_type="image/png",
                    annotations=mcp_types.Annotations(audience=["user"], priority=0.8),
                )
            ],
            is_error=False,
        )

    server = mcp_server_mod.Server("chart-srv", on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    @asynccontextmanager
    async def mem_transport():
        async with mcp_memory.create_client_server_memory_streams() as (c_streams, s_streams):
            task = asyncio.create_task(server.run(s_streams[0], s_streams[1], server.create_initialization_options()))
            try:
                yield c_streams
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    async with MCPClient("chart_srv", transport_factory=mem_transport) as client:
        assert client.protocol_version == "2026-07-28"
        await register_mcp_tools(client, registry, namespace_tools=True)
        res = await executor.execute_async("chart_srv__chart", {})
        assert len(res) == 1 and isinstance(res[0], ImageContent)
        assert res[0].image == img_b64
        assert res[0].mime_type == "image/png"
        assert res[0].model_extra["annotations"]["audience"] == ["user"]
        assert res[0].model_extra["annotations"]["priority"] == 0.8
