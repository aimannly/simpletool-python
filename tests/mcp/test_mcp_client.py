"""
Unit, protocol negotiation, pagination, Streamable HTTP, and lifecycle tests
for simpletool.mcp.client, models, and errors (MCP SDK v2).
"""
import asyncio
from contextlib import asynccontextmanager
import importlib
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError as PydanticValidationError
import pytest

import simpletool.mcp as mcp_pkg
from simpletool.mcp import (
    MCPClient,
    MCPConfigurationError,
    MCPConnectionError,
    MCPDependencyError,
    MCPError,
    MCPSessionError,
    MCPToolConversionError,
    MCPToolError,
    StdioTransportConfig,
    StreamableHTTPTransportConfig,
)


def test_public_exports_and_exception_hierarchy():
    for symbol in mcp_pkg.__all__:
        assert hasattr(mcp_pkg, symbol), f"Missing exported symbol: {symbol}"

    for exc_cls in (
        MCPDependencyError,
        MCPConfigurationError,
        MCPConnectionError,
        MCPSessionError,
        MCPToolError,
        MCPToolConversionError,
    ):
        assert issubclass(exc_cls, MCPError)


def test_transport_config_validation_and_secret_safe_repr():
    stdio = StdioTransportConfig(
        command="python",
        args=["-m", "demo_server"],
        env={"API_SECRET": "super-secret-env-value", "MODE": "test"},
    )
    assert stdio.command == "python"
    assert stdio.args == ("-m", "demo_server")
    assert stdio.env == {"API_SECRET": "super-secret-env-value", "MODE": "test"}
    assert "super-secret-env-value" not in repr(stdio)
    assert "API_SECRET" not in repr(stdio)

    http = StreamableHTTPTransportConfig(
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer super-secret-token"},
    )
    assert http.url == "https://example.com/mcp"
    assert http.timeout == 30.0
    assert http.read_timeout == 300.0
    assert not hasattr(http, "follow_redirects")
    assert "super-secret-token" not in repr(http)
    assert "Authorization" not in repr(http)

    # Caller-owned http_client cannot be combined with headers (prevents silent ignore)
    with pytest.raises(PydanticValidationError, match="http_client"):
        StreamableHTTPTransportConfig(
            url="https://example.com/mcp",
            headers={"Authorization": "Bearer x"},
            http_client=object(),
        )

    with pytest.raises(PydanticValidationError):
        StdioTransportConfig(command="   ")

    with pytest.raises(PydanticValidationError):
        StreamableHTTPTransportConfig(url="ftp://invalid.example.com/mcp")

    with pytest.raises(MCPConfigurationError):
        MCPClient("srv")

    with pytest.raises(MCPConfigurationError):
        MCPClient("srv", transport=stdio, session=object())

    with pytest.raises(MCPConfigurationError, match="protocol_mode"):
        MCPClient("srv", transport=stdio, protocol_mode="invalid")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_optional_mcp_dependency_error():
    client = MCPClient("local_stdio", transport=StdioTransportConfig(command="echo", args=["hi"]))

    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "mcp" or name.startswith("mcp."):
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        return real_import(name, package)

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=fake_import):
        with pytest.raises(MCPDependencyError) as exc_info:
            await client.connect()
        assert 'pip install "simpletool[mcp]"' in str(exc_info.value)


@pytest.mark.asyncio
async def test_stdio_passes_env_to_sdk_without_logging_secrets():
    captured_params = {}
    closed = {"transport": 0, "session": 0}

    class FakeStdioParams:
        def __init__(self, **kwargs):
            captured_params.update(kwargs)

    @asynccontextmanager
    async def fake_stdio_client(params):
        try:
            yield ("r_stream", "w_stream")
        finally:
            closed["transport"] += 1

    class FakeSession:
        protocol_version = "2026-07-28"

        def __init__(self, r, w):
            self.r = r
            self.w = w

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            closed["session"] += 1
            return False

        async def discover(self):
            return None

    fake_stdio_mod = SimpleNamespace(StdioServerParameters=FakeStdioParams, stdio_client=fake_stdio_client)
    fake_mcp_mod = SimpleNamespace(ClientSession=FakeSession)
    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "mcp.client.stdio":
            return fake_stdio_mod
        if name == "mcp":
            return fake_mcp_mod
        return real_import(name, package)

    cfg = StdioTransportConfig(
        command="python",
        args=["-m", "server"],
        env={"TOKEN": "stdio-secret-123"},
        cwd="/tmp",
    )
    assert "stdio-secret-123" not in repr(cfg)

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=fake_import):
        async with MCPClient("stdio_srv", transport=cfg) as client:
            assert client.is_connected is True
            assert client.protocol_version == "2026-07-28"
            assert captured_params["command"] == "python"
            assert captured_params["args"] == ["-m", "server"]
            assert captured_params["env"] == {"TOKEN": "stdio-secret-123"}
            assert captured_params["cwd"] == "/tmp"

    assert closed == {"transport": 1, "session": 1}


@pytest.mark.asyncio
async def test_streamable_http_owned_httpx2_headers_timeout_and_single_close():
    events = {"httpx2_kwargs": None, "timeout_args": None, "streamable_kwargs": None, "http_closed": 0, "transport_closed": 0}

    class FakeTimeout:
        def __init__(self, timeout, *, read):
            events["timeout_args"] = (timeout, read)
            self.timeout = timeout
            self.read = read

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            events["httpx2_kwargs"] = kwargs

        async def aclose(self):
            events["http_closed"] += 1

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None, terminate_on_close=True):
        events["streamable_kwargs"] = {
            "url": url,
            "http_client": http_client,
            "terminate_on_close": terminate_on_close,
        }
        try:
            yield ("r", "w")
        finally:
            events["transport_closed"] += 1

    class FakeSession:
        def __init__(self, r, w):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return False

        async def initialize(self):
            return None

    fake_httpx2 = SimpleNamespace(AsyncClient=FakeAsyncClient, Timeout=FakeTimeout)
    fake_http_mod = SimpleNamespace(streamable_http_client=fake_streamable_http_client)
    fake_mcp_mod = SimpleNamespace(ClientSession=FakeSession)
    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "httpx2":
            return fake_httpx2
        if name == "mcp.client.streamable_http":
            return fake_http_mod
        if name == "mcp":
            return fake_mcp_mod
        return real_import(name, package)

    cfg = StreamableHTTPTransportConfig(
        url="https://api.example.com/mcp",
        headers={"Authorization": "Bearer secret-abc", "X-Env": "staging"},
        timeout=15.0,
        read_timeout=420.0,
        terminate_on_close=False,
    )

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=fake_import):
        client = MCPClient("http_srv", transport=cfg)
        await client.connect()
        assert client.is_connected is True
        assert events["timeout_args"] == (15.0, 420.0)
        assert "follow_redirects" not in events["httpx2_kwargs"]
        assert events["httpx2_kwargs"]["headers"] == {"Authorization": "Bearer secret-abc", "X-Env": "staging"}
        assert events["streamable_kwargs"]["url"] == "https://api.example.com/mcp"
        assert isinstance(events["streamable_kwargs"]["http_client"], FakeAsyncClient)
        assert events["streamable_kwargs"]["terminate_on_close"] is False

        await client.disconnect()
        await client.disconnect()  # Idempotent: must NOT double-close

    assert events["http_closed"] == 1
    assert events["transport_closed"] == 1


@pytest.mark.asyncio
async def test_streamable_http_caller_owned_client_never_closed():
    caller_closed = {"count": 0}
    passed_client = {"obj": None}

    class CallerHttpClient:
        async def aclose(self):
            caller_closed["count"] += 1

    caller_client = CallerHttpClient()

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None, terminate_on_close=True):
        passed_client["obj"] = http_client
        yield ("r", "w")

    class FakeSession:
        def __init__(self, r, w):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return False

        async def initialize(self):
            return None

    fake_http_mod = SimpleNamespace(streamable_http_client=fake_streamable_http_client)
    fake_mcp_mod = SimpleNamespace(ClientSession=FakeSession)
    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "mcp.client.streamable_http":
            return fake_http_mod
        if name == "mcp":
            return fake_mcp_mod
        return real_import(name, package)

    cfg = StreamableHTTPTransportConfig(url="https://api.example.com/mcp", http_client=caller_client)
    with patch("simpletool.mcp.client.importlib.import_module", side_effect=fake_import):
        async with MCPClient("caller_http", transport=cfg) as client:
            assert client.is_connected is True
            assert passed_client["obj"] is caller_client

    assert caller_closed["count"] == 0


@pytest.mark.asyncio
async def test_streamable_http_init_failure_cleans_up_owned_client():
    state = {"http_closed": 0}

    class FakeTimeout:
        def __init__(self, timeout, *, read):
            pass

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def aclose(self):
            state["http_closed"] += 1

    @asynccontextmanager
    async def failing_transport(url, *, http_client=None, terminate_on_close=True):
        raise RuntimeError("connect refused")
        yield ("r", "w")  # pragma: no cover

    fake_httpx2 = SimpleNamespace(AsyncClient=FakeAsyncClient, Timeout=FakeTimeout)
    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "httpx2":
            return fake_httpx2
        if name == "mcp.client.streamable_http":
            return SimpleNamespace(streamable_http_client=failing_transport)
        if name == "mcp":
            return SimpleNamespace(ClientSession=object)
        return real_import(name, package)

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=fake_import):
        client = MCPClient("fail_http", transport=StreamableHTTPTransportConfig(url="https://example.com/mcp"))
        with pytest.raises(MCPConnectionError, match="connect refused"):
            await client.connect()
        assert client.is_connected is False
        assert state["http_closed"] == 1


@pytest.mark.asyncio
async def test_streamable_http_cancellation_during_negotiation_cleans_up():
    state = {"http_closed": 0, "transport_closed": 0}

    class FakeTimeout:
        def __init__(self, timeout, *, read):
            pass

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def aclose(self):
            state["http_closed"] += 1

    @asynccontextmanager
    async def cancelling_transport(url, *, http_client=None, terminate_on_close=True):
        try:
            yield ("r", "w")
        finally:
            state["transport_closed"] += 1

    class CancellingSession:
        def __init__(self, r, w):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return False

        async def discover(self):
            raise asyncio.CancelledError("cancelled during http negotiation")

    fake_httpx2 = SimpleNamespace(AsyncClient=FakeAsyncClient, Timeout=FakeTimeout)
    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "httpx2":
            return fake_httpx2
        if name == "mcp.client.streamable_http":
            return SimpleNamespace(streamable_http_client=cancelling_transport)
        if name == "mcp":
            return SimpleNamespace(ClientSession=CancellingSession)
        return real_import(name, package)

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=fake_import):
        client = MCPClient("cancel_http", transport=StreamableHTTPTransportConfig(url="https://example.com/mcp"))
        with pytest.raises(asyncio.CancelledError):
            await client.connect()
        assert client.is_connected is False
        assert state["http_closed"] == 1
        assert state["transport_closed"] == 1


@pytest.mark.asyncio
async def test_protocol_negotiation_fallback_is_not_arbitrary():
    class MethodNotFoundError(Exception):
        code = -32601

    class LegacyPeerSession:
        def __init__(self):
            self.discovered = 0
            self.initialized = 0
            self.protocol_version = None

        async def discover(self):
            self.discovered += 1
            raise MethodNotFoundError("Method not found")

        async def initialize(self):
            self.initialized += 1
            self.protocol_version = "2025-11-25"

    legacy_session = LegacyPeerSession()
    async with MCPClient("legacy_peer", session=legacy_session, protocol_mode="auto") as client:
        assert legacy_session.discovered == 1
        assert legacy_session.initialized == 1
        assert client.protocol_version == "2025-11-25"

    # Arbitrary transport/runtime error MUST NOT silently fall back to initialize()
    class BrokenPeerSession:
        def __init__(self):
            self.initialized = 0

        async def discover(self):
            raise RuntimeError("unexpected socket drop")

        async def initialize(self):
            self.initialized += 1

    broken = BrokenPeerSession()
    with pytest.raises(MCPSessionError, match="unexpected socket drop"):
        await MCPClient("broken_peer", session=broken, protocol_mode="auto").connect()
    assert broken.initialized == 0


@pytest.mark.asyncio
async def test_caller_owned_session_lifecycle_and_no_close():
    events = {"initialized": 0, "closed": 0}

    class FakeSession:
        async def initialize(self):
            events["initialized"] += 1

        async def aclose(self):
            events["closed"] += 1

        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="ping",
                        description="Ping remote server",
                        input_schema={"type": "object", "properties": {}},
                    )
                ],
                next_cursor=None,
            )

    fake_session = FakeSession()
    client = MCPClient("injected_srv", session=fake_session)

    with pytest.raises(MCPSessionError, match="not connected"):
        await client.list_tools()

    async with client:
        assert client.is_connected is True
        tools = await client.list_tools()
        assert len(tools) == 1
        assert tools[0].name == "ping"
        assert tools[0].server_name == "injected_srv"

    # Caller-owned session must NEVER be closed by MCPClient
    assert client.is_connected is False
    assert events["initialized"] == 1
    assert events["closed"] == 0

    await client.disconnect()
    assert events["closed"] == 0


@pytest.mark.asyncio
async def test_owned_transport_lifecycle_negotiation_failure_and_shutdown_cancellation():
    events = {"transport_exit": 0, "session_exit": 0}

    @asynccontextmanager
    async def fake_transport():
        try:
            yield ("read_stream", "write_stream")
        finally:
            events["transport_exit"] += 1

    class FailingInitSession:
        def __init__(self, read_stream, write_stream):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            events["session_exit"] += 1
            return False

        async def discover(self):
            raise RuntimeError("handshake boom")

    fake_mcp_module = SimpleNamespace(ClientSession=FailingInitSession)
    with patch("simpletool.mcp.client._import_mcp_module", return_value=fake_mcp_module):
        client = MCPClient("broken_srv", transport_factory=fake_transport)
        with pytest.raises(MCPConnectionError, match="handshake boom"):
            await client.connect()
        assert client.is_connected is False
        assert events["session_exit"] == 1
        assert events["transport_exit"] == 1

        await client.disconnect()
        assert events["session_exit"] == 1
        assert events["transport_exit"] == 1

    # Cancellation during shutdown (disconnect) must propagate CancelledError and never double-close
    shutdown_events = {"aclose_calls": 0}

    @asynccontextmanager
    async def cancelling_shutdown_transport():
        try:
            yield ("r", "w")
        finally:
            shutdown_events["aclose_calls"] += 1
            raise asyncio.CancelledError("cancelled during shutdown")

    class OkSession:
        def __init__(self, r, w):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return False

        async def initialize(self):
            return None

    with patch("simpletool.mcp.client._import_mcp_module", return_value=SimpleNamespace(ClientSession=OkSession)):
        client = MCPClient("cancel_shutdown", transport_factory=cancelling_shutdown_transport)
        await client.connect()
        assert client.is_connected is True
        with pytest.raises(asyncio.CancelledError):
            await client.disconnect()
        assert client.is_connected is False
        assert shutdown_events["aclose_calls"] == 1

        await client.disconnect()
        assert shutdown_events["aclose_calls"] == 1


@pytest.mark.asyncio
async def test_pagination_single_multi_empty_and_guards():
    def _mk_tool(name):
        return SimpleNamespace(name=name, description=f"Tool {name}", input_schema={"type": "object", "properties": {}})

    class PaginatedSession:
        def __init__(self, pages):
            self.pages = pages
            self.cursors_seen = []

        async def list_tools(self, *, params=None):
            cursor = getattr(params, "cursor", None) if params is not None else None
            self.cursors_seen.append(cursor)
            return self.pages[cursor]

    # 1. Single page
    s1 = PaginatedSession({None: SimpleNamespace(tools=[_mk_tool("only_one")], next_cursor=None)})
    async with MCPClient("p1", session=s1) as c1:
        assert [t.name for t in await c1.list_tools()] == ["only_one"]

    # 2. Multiple pages preserving order + empty trailing page
    s2 = PaginatedSession(
        {
            None: SimpleNamespace(tools=[_mk_tool("t1"), _mk_tool("t2")], next_cursor="c2"),
            "c2": SimpleNamespace(tools=[_mk_tool("t3")], next_cursor="c3"),
            "c3": SimpleNamespace(tools=[], next_cursor=None),
        }
    )
    async with MCPClient("p2", session=s2) as c2:
        assert [t.name for t in await c2.list_tools()] == ["t1", "t2", "t3"]
        assert s2.cursors_seen == [None, "c2", "c3"]

    # 3. Duplicate tool name across different pages -> rejected
    s3 = PaginatedSession(
        {
            None: SimpleNamespace(tools=[_mk_tool("t1")], next_cursor="c2"),
            "c2": SimpleNamespace(tools=[_mk_tool("t1")], next_cursor=None),
        }
    )
    async with MCPClient("p3", session=s3) as c3:
        with pytest.raises(MCPToolConversionError, match="duplicate tool name"):
            await c3.list_tools()

    # 4. Repeated cursor token -> prevents infinite loop
    s4 = PaginatedSession(
        {
            None: SimpleNamespace(tools=[_mk_tool("t1")], next_cursor="loop"),
            "loop": SimpleNamespace(tools=[_mk_tool("t2")], next_cursor="loop"),
        }
    )
    async with MCPClient("p4", session=s4) as c4:
        with pytest.raises(MCPToolConversionError, match="repeated pagination cursor"):
            await c4.list_tools()

    # 5. Malformed next_cursor (non-string and empty string)
    for bad_cursor in (123, "", "   "):
        s5 = PaginatedSession({None: SimpleNamespace(tools=[_mk_tool("t1")], next_cursor=bad_cursor)})
        async with MCPClient("p5", session=s5) as c5:
            with pytest.raises(MCPToolConversionError, match="malformed pagination next_cursor"):
                await c5.list_tools()

    # 6. Cancellation during pagination propagates CancelledError
    class CancellingPaginatedSession:
        async def list_tools(self, *, params=None):
            if params is None:
                return SimpleNamespace(tools=[_mk_tool("t1")], next_cursor="c2")
            raise asyncio.CancelledError("cancelled on page 2")

    async with MCPClient("p6", session=CancellingPaginatedSession()) as c6:
        with pytest.raises(asyncio.CancelledError):
            await c6.list_tools()


@pytest.mark.asyncio
async def test_discovery_malformed_duplicate_and_invalid_schema_rejected():
    class BadSession:
        def __init__(self, payload):
            self.payload = payload

        async def list_tools(self):
            return self.payload

    async with MCPClient("bad1", session=BadSession(SimpleNamespace())) as c1:
        with pytest.raises(MCPToolConversionError, match="missing 'tools'"):
            await c1.list_tools()

    dup_payload = SimpleNamespace(
        tools=[
            SimpleNamespace(name="dup", description="a", input_schema={"type": "object"}),
            SimpleNamespace(name="dup", description="b", input_schema={"type": "object"}),
        ]
    )
    async with MCPClient("bad2", session=BadSession(dup_payload)) as c2:
        with pytest.raises(MCPToolConversionError, match="duplicate tool name"):
            await c2.list_tools()

    bad_schema_payload = SimpleNamespace(
        tools=[SimpleNamespace(name="t", description="d", input_schema={"type": "array"})]
    )
    async with MCPClient("bad3", session=BadSession(bad_schema_payload)) as c3:
        with pytest.raises(MCPToolConversionError, match="type='object'"):
            await c3.list_tools()


@pytest.mark.asyncio
async def test_call_tool_cancellation_and_error_normalization():
    class FlakySession:
        async def call_tool(self, name, arguments=None):
            if name == "cancel_me":
                raise asyncio.CancelledError("task cancelled")
            raise ConnectionResetError("socket dropped")

    async with MCPClient("flaky", session=FlakySession()) as client:
        with pytest.raises(asyncio.CancelledError):
            await client.call_tool("cancel_me", {})

        with pytest.raises(MCPToolError, match="socket dropped"):
            await client.call_tool("boom", {"a": 1})
