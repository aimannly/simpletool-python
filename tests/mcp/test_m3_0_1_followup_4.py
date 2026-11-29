"""
Real MCP SDK v2 integration & regression tests for M3.0.1 Follow-Up Revision 4:
SDK-native `mcp.Client(..., mode=...)` auto negotiation, legacy compatibility (Cases 1-10),
transport ownership (single-entry & exact-once cleanup), injected-session borrowing without
re-negotiation, and content description fidelity.
"""
import asyncio
import base64
from contextlib import asynccontextmanager
import json

import pytest

from simpletool import FileContent, ImageContent, ResourceContent, TextContent
from simpletool.mcp import (
    MCPClient,
    MCPConnectionError,
    MCPToolResult,
    StreamableHTTPTransportConfig,
)
from simpletool.mcp.adapter import _convert_mcp_result_to_content


def _make_raw_jsonrpc_transport(handler):
    """
    Create a real in-memory MCP transport using mcp.shared.memory and track exact
    enter/exit counts to guarantee transport is entered once and cleaned up once.
    """
    mcp_memory = pytest.importorskip("mcp.shared.memory")
    mcp_msg = pytest.importorskip("mcp.shared.message")
    mcp_types = pytest.importorskip("mcp.types")
    lifecycle = {"entered": 0, "exited": 0}

    @asynccontextmanager
    async def transport():
        lifecycle["entered"] += 1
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
                lifecycle["exited"] += 1

    return transport, lifecycle


# ---------------------------------------------------------------------------
# CASES 1-3, 5-9: Real mcp.Client(mode="auto"|"legacy") Wire-Level Behavior
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_case_1_and_2_modern_and_single_32022_retry_with_single_transport_entry():
    mcp_types = pytest.importorskip("mcp.types")

    # Case 1: Modern 2026-07-28 server
    seen_1 = []

    def h_modern(req_id, method, params):
        seen_1.append(method)
        if method == "server/discover":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "supportedVersions": ["2026-07-28"],
                    "instructions": "Modern v2 server",
                    "capabilities": {"tools": {}},
                },
            )
        if method == "tools/list":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "tools": [{"name": "modern_tool", "description": "M", "inputSchema": {"type": "object"}}],
                    "cacheScope": "private",
                    "resultType": "complete",
                    "ttlMs": 60000,
                },
            )
        return None

    t1, lc1 = _make_raw_jsonrpc_transport(h_modern)
    async with MCPClient("case1", transport_factory=t1, protocol_mode="auto") as c1:
        assert lc1 == {"entered": 1, "exited": 0}
        assert seen_1 == ["server/discover"]
        assert c1.protocol_version == "2026-07-28"
        assert c1.session.discover_result is not None
        assert [t.name for t in await c1.list_tools()] == ["modern_tool"]
    assert lc1 == {"entered": 1, "exited": 1}

    # Case 2: -32022 with mutually supported modern version -> single SDK retry, no initialize
    seen_2 = []

    def h_retry(req_id, method, params):
        seen_2.append(method)
        if method == "server/discover" and seen_2.count("server/discover") == 1:
            return mcp_types.JSONRPCError(
                jsonrpc="2.0",
                id=req_id,
                error=mcp_types.ErrorData(
                    code=-32022,
                    message="Unsupported version",
                    data={"supported": ["2026-07-28", "2025-11-25"], "requested": "2026-07-28"},
                ),
            )
        if method == "server/discover":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}},
            )
        if method == "tools/list":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "tools": [{"name": "retry_tool", "description": "R", "inputSchema": {"type": "object"}}],
                    "cacheScope": "private",
                    "resultType": "complete",
                    "ttlMs": 60000,
                },
            )
        return None

    t2, lc2 = _make_raw_jsonrpc_transport(h_retry)
    async with MCPClient("case2", transport_factory=t2, protocol_mode="auto") as c2:
        assert seen_2 == ["server/discover", "server/discover"]
        assert "initialize" not in seen_2
        assert c2.protocol_version == "2026-07-28"
        assert [t.name for t in await c2.list_tools()] == ["retry_tool"]
    assert lc2 == {"entered": 1, "exited": 1}


@pytest.mark.asyncio
async def test_case_5_legacy_only_advertisements_fall_back_via_sdk_auto():
    """
    Case 5: Legacy server advertising only legacy-era versions (2025-11-25) via either
    -32022 supported=['2025-11-25'] OR DiscoverResult(supportedVersions=['2025-11-25'])
    falls back to initialize() under mcp.Client(mode='auto') and connects cleanly.
    """
    mcp_types = pytest.importorskip("mcp.types")

    # 5a. -32022 with supported=['2025-11-25']
    seen_5a = []

    def h_5a(req_id, method, params):
        seen_5a.append(method)
        if method == "server/discover":
            return mcp_types.JSONRPCError(
                jsonrpc="2.0",
                id=req_id,
                error=mcp_types.ErrorData(
                    code=-32022,
                    message="Unsupported protocol version",
                    data={"supported": ["2025-11-25"], "requested": "2026-07-28"},
                ),
            )
        if method == "initialize":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "protocolVersion": "2025-11-25",
                    "serverInfo": {"name": "legacy-32022-srv", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            )
        if method == "tools/list":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={"tools": [{"name": "leg_tool_a", "description": "A", "inputSchema": {"type": "object"}}]},
            )
        return None

    t5a, lc5a = _make_raw_jsonrpc_transport(h_5a)
    async with MCPClient("case5a", transport_factory=t5a, protocol_mode="auto") as c5a:
        assert seen_5a == ["server/discover", "initialize"]
        assert c5a.protocol_version == "2025-11-25"
        assert c5a.session.server_info is not None and c5a.session.server_info.name == "legacy-32022-srv"
        assert [t.name for t in await c5a.list_tools()] == ["leg_tool_a"]
    assert lc5a == {"entered": 1, "exited": 1}

    # 5b. DiscoverResult with supportedVersions=['2025-11-25']
    seen_5b = []

    def h_5b(req_id, method, params):
        seen_5b.append(method)
        if method == "server/discover":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={"supportedVersions": ["2025-11-25"], "capabilities": {"tools": {}}},
            )
        if method == "initialize":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "protocolVersion": "2025-11-25",
                    "serverInfo": {"name": "legacy-discover-srv", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            )
        if method == "tools/list":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={"tools": [{"name": "leg_tool_b", "description": "B", "inputSchema": {"type": "object"}}]},
            )
        return None

    t5b, lc5b = _make_raw_jsonrpc_transport(h_5b)
    async with MCPClient("case5b", transport_factory=t5b, protocol_mode="auto") as c5b:
        assert seen_5b == ["server/discover", "initialize"]
        assert c5b.protocol_version == "2025-11-25"
        assert c5b.session.server_info is not None and c5b.session.server_info.name == "legacy-discover-srv"
        assert [t.name for t in await c5b.list_tools()] == ["leg_tool_b"]
    assert lc5b == {"entered": 1, "exited": 1}


@pytest.mark.asyncio
async def test_case_6_7_8_9_modern_incompatible_invalid_discover_transport_error_and_explicit_legacy():
    mcp_types = pytest.importorskip("mcp.types")

    # Case 6: Modern-only incompatible server (supported=['2099-01-01']) -> NEVER downgrades to initialize
    seen_6 = []

    def h_6(req_id, method, params):
        seen_6.append(method)
        return mcp_types.JSONRPCError(
            jsonrpc="2.0",
            id=req_id,
            error=mcp_types.ErrorData(
                code=-32022,
                message="Future modern only",
                data={"supported": ["2099-01-01"], "requested": "2026-07-28"},
            ),
        )

    t6, lc6 = _make_raw_jsonrpc_transport(h_6)
    c6 = MCPClient("case6", transport_factory=t6, protocol_mode="auto")
    with pytest.raises(MCPConnectionError, match="Future modern only"):
        await c6.connect()
    assert seen_6 == ["server/discover"]
    assert "initialize" not in seen_6
    assert c6.is_connected is False
    assert lc6 == {"entered": 1, "exited": 1}

    # Case 7: Invalid/unparseable discovery response -> SDK falls back to initialize; if initialize fails, no false connect
    seen_7 = []

    def h_7_bad_both(req_id, method, params):
        seen_7.append(method)
        if method == "server/discover":
            return mcp_types.JSONRPCResponse(jsonrpc="2.0", id=req_id, result={"unexpected": True})
        if method == "initialize":
            return mcp_types.JSONRPCError(
                jsonrpc="2.0", id=req_id, error=mcp_types.ErrorData(code=-32603, message="Broken server")
            )
        return None

    t7, lc7 = _make_raw_jsonrpc_transport(h_7_bad_both)
    c7 = MCPClient("case7", transport_factory=t7, protocol_mode="auto")
    with pytest.raises(MCPConnectionError, match="Broken server"):
        await c7.connect()
    assert seen_7 == ["server/discover", "initialize"]
    assert c7.is_connected is False
    assert lc7 == {"entered": 1, "exited": 1}

    # Case 8: Transport-level failure -> propagates without legacy fallback, cleans up
    lc8 = {"entered": 0, "exited": 0}

    @asynccontextmanager
    async def broken_transport():
        lc8["entered"] += 1
        try:
            raise ConnectionError("network unreachable")
            yield  # pragma: no cover
        finally:
            lc8["exited"] += 1

    c8 = MCPClient("case8", transport_factory=broken_transport, protocol_mode="auto")
    with pytest.raises(MCPConnectionError, match="network unreachable"):
        await c8.connect()
    assert c8.is_connected is False
    assert lc8 == {"entered": 1, "exited": 1}

    # Case 9: Explicit protocol_mode="legacy" -> zero server/discover probes
    seen_9 = []

    def h_9(req_id, method, params):
        seen_9.append(method)
        if method == "initialize":
            return mcp_types.JSONRPCResponse(
                jsonrpc="2.0",
                id=req_id,
                result={
                    "protocolVersion": "2025-11-25",
                    "serverInfo": {"name": "explicit-legacy", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            )
        return None

    t9, lc9 = _make_raw_jsonrpc_transport(h_9)
    async with MCPClient("case9", transport_factory=t9, protocol_mode="legacy") as c9:
        assert seen_9 == ["initialize"]
        assert "server/discover" not in seen_9
        assert c9.protocol_version == "2025-11-25"
    assert lc9 == {"entered": 1, "exited": 1}


# ---------------------------------------------------------------------------
# CASE 4: Real Streamable HTTP Transport-Level 404 + Caller-Owned httpx2 Client
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_case_4_real_streamable_http_404_legacy_fallback_and_caller_client_preserved():
    """
    Real StreamableHTTPTransportConfig + real streamable_http_client + real mcp.Client(mode='auto')
    with a MockTransport returning HTTP 404 on server/discover and 200 JSON-RPC on initialize.
    Verifies actual mcp 2.3.0 HTTP 404 fallback behavior AND that caller-owned httpx2.AsyncClient
    is NOT closed by SimpleTool.
    """
    pytest.importorskip("mcp.client.streamable_http")
    httpx2 = pytest.importorskip("httpx2")

    rpc_methods = []

    def http_handler(request):
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        method = body.get("method")
        req_id = body.get("id")
        if method:
            rpc_methods.append(method)
        if method == "server/discover":
            return httpx2.Response(404, text="Not Found")
        if method == "initialize":
            return httpx2.Response(
                200,
                headers={"content-type": "application/json", "mcp-session-id": "sess-404-test"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "serverInfo": {"name": "http-404-legacy", "version": "1.0.0"},
                        "capabilities": {"tools": {}},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx2.Response(202)
        if method == "tools/list":
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": [{"name": "http_ping", "description": "HTTP", "inputSchema": {"type": "object"}}]},
                },
            )
        return httpx2.Response(202)

    caller_http = httpx2.AsyncClient(transport=httpx2.MockTransport(http_handler))
    try:
        cfg = StreamableHTTPTransportConfig(
            url="https://legacy-http.example.test/mcp",
            http_client=caller_http,
            terminate_on_close=False,
        )
        async with MCPClient("http_404_legacy", transport=cfg, protocol_mode="auto") as client:
            assert rpc_methods[:2] == ["server/discover", "initialize"]
            assert client.protocol_version == "2025-11-25"
            assert client.session.server_info is not None
            assert client.session.server_info.name == "http-404-legacy"
            tools = await client.list_tools()
            assert [t.name for t in tools] == ["http_ping"]

        # Caller-owned httpx2 client MUST remain open
        assert caller_http.is_closed is False
    finally:
        await caller_http.aclose()


# ---------------------------------------------------------------------------
# CASE 10: Real Cancellation During Negotiation Cleans Up Owned Transport
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_case_10_real_sdk_cancellation_propagates_and_cleans_up():
    mcp_memory = pytest.importorskip("mcp.shared.memory")
    lifecycle = {"entered": 0, "exited": 0}

    @asynccontextmanager
    async def hanging_transport():
        lifecycle["entered"] += 1
        async with mcp_memory.create_client_server_memory_streams() as (client_streams, _server_streams):
            try:
                yield client_streams
            finally:
                lifecycle["exited"] += 1

    client = MCPClient("cancel_srv", transport_factory=hanging_transport, protocol_mode="auto")
    task = asyncio.create_task(client.connect())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert client.is_connected is False
    assert lifecycle == {"entered": 1, "exited": 1}


# ---------------------------------------------------------------------------
# A.5: Already-Negotiated Injected Session Is Borrowed Without Re-Negotiation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_injected_already_negotiated_session_not_renegotiated_or_closed():
    mcp_mod = pytest.importorskip("mcp")
    mcp_server_mod = pytest.importorskip("mcp.server")
    mcp_types = pytest.importorskip("mcp.types")

    async def on_list_tools(ctx, params):
        return mcp_types.ListToolsResult(
            tools=[mcp_types.Tool(name="borrowed_tool", description="Borrowed", input_schema={"type": "object"})]
        )

    server = mcp_server_mod.Server("borrow-srv", on_list_tools=on_list_tools)

    async with mcp_mod.Client(server, mode="auto") as sdk_client:
        real_session = sdk_client.session
        assert real_session.protocol_version == "2026-07-28"

        # Wrap real_session to prove discover()/initialize() are NOT called again
        renegotiate_calls = {"discover": 0, "initialize": 0}
        orig_discover = real_session.discover
        orig_initialize = real_session.initialize

        async def spy_discover(*args, **kwargs):
            renegotiate_calls["discover"] += 1
            return await orig_discover(*args, **kwargs)

        async def spy_initialize(*args, **kwargs):
            renegotiate_calls["initialize"] += 1
            return await orig_initialize(*args, **kwargs)

        real_session.discover = spy_discover  # type: ignore[method-assign]
        real_session.initialize = spy_initialize  # type: ignore[method-assign]

        async with MCPClient("borrowed", session=real_session, protocol_mode="auto") as client:
            assert renegotiate_calls == {"discover": 0, "initialize": 0}
            assert client.protocol_version == "2026-07-28"
            tools = await client.list_tools()
            assert [t.name for t in tools] == ["borrowed_tool"]

        # Underlying session must still be alive and usable after SimpleTool disconnects
        post_tools = await sdk_client.list_tools()
        assert [t.name for t in post_tools.tools] == ["borrowed_tool"]


# ---------------------------------------------------------------------------
# Content Fidelity Regression Check (Descriptions, None, Collisions, Deep Copy)
# ---------------------------------------------------------------------------

def test_content_fidelity_descriptions_none_collision_and_deep_copy():
    img_b64 = base64.b64encode(b"png-data").decode("ascii")
    bin_b64 = base64.b64encode(b"pdf-data").decode("ascii")
    ann = {"audience": ["user"]}

    result = MCPToolResult(
        tool_name="t",
        server_name="s",
        raw_items=(
            {"type": "image", "data": img_b64, "mime_type": "image/png", "description": "Diagram", "image": "collide", "annotations": ann},
            {"type": "image", "data": img_b64, "mime_type": "image/png", "description": None},
            {"type": "resource", "resource": {"uri": "file:///a.pdf", "blob": bin_b64, "mime_type": "application/pdf", "description": "Spec PDF"}},
            {"type": "resource", "resource": {"uri": "file:///b.bin", "mime_type": "application/octet-stream", "description": "URI ref"}},
            {"type": "resource", "resource": {"uri": "file:///c.txt", "text": "body", "mime_type": "text/plain", "description": "Note"}},
        ),
    )
    out = _convert_mcp_result_to_content(result)
    assert len(out) == 5
    assert isinstance(out[0], ImageContent) and out[0].image == img_b64 and out[0].description == "Diagram"
    assert isinstance(out[1], ImageContent) and out[1].description is None
    assert isinstance(out[2], FileContent) and out[2].file == bin_b64 and out[2].description == "Spec PDF"
    assert isinstance(out[3], ResourceContent) and out[3].description == "URI ref"
    assert isinstance(out[4], TextContent) and out[4].text == "body" and out[4].model_extra["description"] == "Note"

    # Deep-copy isolation check
    ann["audience"].append("mutated")
    assert out[0].model_extra["annotations"]["audience"] == ["user"]
