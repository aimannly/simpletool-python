"""
Async MCP client abstraction targeting MCP Python SDK v2 (mcp>=2.0.0,<3)
with modern protocol negotiation, full tool discovery pagination, explicit
lifecycle/ownership tracking, and lazy SDK imports.
"""
import asyncio
from collections.abc import Mapping
from contextlib import AsyncExitStack
import copy
import importlib
import importlib.util
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Literal, Optional, Union

from simpletool.mcp.errors import (
    MCPConfigurationError,
    MCPConnectionError,
    MCPDependencyError,
    MCPError,
    MCPSessionError,
    MCPToolConversionError,
    MCPToolError,
)
from simpletool.mcp.models import (
    MCPToolMetadata,
    MCPToolResult,
    StdioTransportConfig,
    StreamableHTTPTransportConfig,
)

TransportConfig = Union[StdioTransportConfig, StreamableHTTPTransportConfig]
ProtocolMode = Literal["auto", "legacy"]

_MAX_PAGINATION_PAGES = 1000
_MISSING = object()
# Only documented legacy-compatibility signal:
# -32601 (METHOD_NOT_FOUND: legacy peer does not implement server/discover).
# -32022 (UNSUPPORTED_PROTOCOL_VERSION) is a recognized modern MCP error and MUST NOT
# trigger legacy initialize() fallback; modern negotiation selects a mutual modern
# version or surfaces the protocol error.
_DISCOVER_FALLBACK_CODES = frozenset({-32601})
_MODERN_PROTOCOL_VERSIONS = ("2026-07-28",)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping) and key in obj:
        return obj[key]
    if hasattr(obj, key):
        val = getattr(obj, key)
        if val is not None:
            return val
    return default


def _get_raw_field(obj: Any, key: str, default: Any = _MISSING) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    return default


def _import_mcp_module(module_name: str, *, package_label: str = "mcp") -> Any:
    """
    Lazily import a module from the official MCP SDK v2 stack.

    Distinguishes:
    1. Root optional package genuinely not installed -> ``MCPDependencyError``.
    2. Root package installed, but required SDK v2 submodule missing -> ``MCPConfigurationError``.
    3. Internal transitive ``ImportError`` inside an installed SDK -> ``MCPConfigurationError``.
    """
    root_pkg = module_name.split(".", 1)[0]
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing_name = getattr(exc, "name", None)
        if missing_name == root_pkg or (missing_name is None and importlib.util.find_spec(root_pkg) is None):
            raise MCPDependencyError(package=package_label, extra="mcp") from exc
        if missing_name == module_name or (missing_name and missing_name.startswith(f"{root_pkg}.")):
            raise MCPConfigurationError(
                f"Installed '{root_pkg}' package is incompatible or missing required submodule "
                f"'{module_name}' (MCP SDK v2 / mcp>=2.0.0,<3 is required): {exc}",
                details={"module": module_name, "missing": missing_name},
            ) from exc
        raise MCPConfigurationError(
            f"Failed to import '{module_name}' due to an internal SDK dependency import error "
            f"(missing '{missing_name}'): {exc}",
            details={"module": module_name, "missing": missing_name},
        ) from exc
    except ImportError as exc:
        spec = importlib.util.find_spec(root_pkg)
        if spec is None or getattr(spec, "origin", None) is None:
            raise MCPDependencyError(package=package_label, extra="mcp") from exc
        raise MCPConfigurationError(
            f"Failed to import '{module_name}' due to an internal SDK import failure: {exc}",
            details={"module": module_name},
        ) from exc


def _extract_rpc_error_code(exc: Exception) -> Any:
    code = getattr(exc, "code", None)
    if code is None:
        err_data = getattr(exc, "error", None)
        if err_data is not None:
            code = getattr(err_data, "code", None)
    return code


def _select_mutual_modern_version(exc: Exception) -> Optional[str]:
    """
    For a modern -32022 (UnsupportedProtocolVersionError), return the highest
    mutually supported modern protocol version if advertised in ``error.data["supported"]``.
    """
    if _extract_rpc_error_code(exc) != -32022:
        return None
    data = getattr(exc, "data", None)
    if data is None:
        err_data = getattr(exc, "error", None)
        if err_data is not None:
            data = getattr(err_data, "data", None)
    if not isinstance(data, Mapping) or "supported" not in data:
        return None
    supported = data["supported"]
    if not isinstance(supported, (list, tuple)) or not supported or not all(isinstance(v, str) for v in supported):
        return None
    mutual = [v for v in _MODERN_PROTOCOL_VERSIONS if v in supported]
    return mutual[-1] if mutual else None


def _is_sdk_discover_fallback_error(exc: Exception) -> bool:
    """
    Return True only for authoritative legacy discovery fallback signals (``-32601``
    Method Not Found).

    Modern ``-32022`` (UnsupportedProtocolVersionError), ``-32600`` (Invalid Request),
    transport errors, auth errors, and arbitrary server errors return False so they
    never trigger legacy ``initialize()`` downgrade.
    """
    return _extract_rpc_error_code(exc) in _DISCOVER_FALLBACK_CODES


class MCPClient:
    """
    Async client managing one MCP server connection and session lifecycle (MCP SDK v2).

    Protocol negotiation defaults to ``protocol_mode="auto"`` using the official
    ``mcp.Client(mode="auto")`` abstraction (probing ``server/discover`` for the
    2026-07-28 protocol and falling back to legacy ``initialize`` only when the
    server indicates legacy compatibility). Pass ``protocol_mode="legacy"`` to
    force the pre-2026 initialize handshake.

    Supports:
    - ``StdioTransportConfig`` via ``mcp.client.stdio.stdio_client``
    - ``StreamableHTTPTransportConfig`` via ``mcp.client.streamable_http.streamable_http_client``
      and ``httpx2.AsyncClient``
    - Caller-injected ``session`` (never closed by ``MCPClient``)
    - Caller-provided ``transport_factory`` (async context manager yielding ``(read, write)`` streams)
    """

    def __init__(
        self,
        server_name: str,
        *,
        transport: Optional[TransportConfig] = None,
        session: Any = None,
        transport_factory: Optional[Callable[[], Any]] = None,
        protocol_mode: ProtocolMode = "auto",
    ) -> None:
        if not isinstance(server_name, str) or not server_name.strip():
            raise MCPConfigurationError("server_name must be a non-empty string")
        if protocol_mode not in ("auto", "legacy"):
            raise MCPConfigurationError(
                f"Unsupported protocol_mode {protocol_mode!r}; expected 'auto' or 'legacy'",
                server_name=server_name.strip(),
            )

        provided = sum(1 for x in (transport, session, transport_factory) if x is not None)
        if provided != 1:
            raise MCPConfigurationError(
                "Provide exactly one of 'transport', 'session', or 'transport_factory'",
                server_name=server_name.strip(),
            )
        if transport is not None and not isinstance(transport, (StdioTransportConfig, StreamableHTTPTransportConfig)):
            raise MCPConfigurationError(
                f"Unsupported transport configuration type: {type(transport).__name__}",
                server_name=server_name.strip(),
            )

        self._server_name = server_name.strip()
        self._transport_config = transport
        self._injected_session = session
        self._transport_factory = transport_factory
        self._protocol_mode: ProtocolMode = protocol_mode

        self._sdk_client: Any = None
        self._session: Any = None
        self._exit_stack: Optional[AsyncExitStack] = None
        self._connected: bool = False
        self._owns_session: bool = session is None

    @property
    def server_name(self) -> str:
        return self._server_name

    @property
    def protocol_mode(self) -> ProtocolMode:
        return self._protocol_mode

    @property
    def protocol_version(self) -> Optional[str]:
        if self._sdk_client is not None:
            ver = getattr(self._sdk_client, "protocol_version", None)
            if isinstance(ver, str):
                return ver
        if self._session is not None:
            ver = getattr(self._session, "protocol_version", None)
            if isinstance(ver, str):
                return ver
        return None

    @property
    def is_connected(self) -> bool:
        return self._connected and self._session is not None

    @property
    def session(self) -> Any:
        return self._session

    async def connect(self) -> "MCPClient":
        """
        Establish the MCP transport, negotiate protocol version, and open a ready session.

        If negotiation or initialization fails or is cancelled, all partially opened
        internally owned resources are cleaned up before re-raising.
        """
        if self._connected:
            return self

        if self._injected_session is not None:
            await self._connect_injected_session()
            return self

        stack = AsyncExitStack()
        try:
            transport_cm = self._build_transport_context(stack)
            mcp_mod = _import_mcp_module("mcp")
            sdk_client_cls = getattr(mcp_mod, "Client", None)
            if sdk_client_cls is not None:
                sdk_client = await stack.enter_async_context(
                    sdk_client_cls(transport_cm, mode=self._protocol_mode)
                )
                session = getattr(sdk_client, "session", sdk_client)
            else:
                streams = await stack.enter_async_context(transport_cm)
                read_stream, write_stream = self._unpack_streams(streams)
                session_cls = getattr(mcp_mod, "ClientSession")
                session = await stack.enter_async_context(session_cls(read_stream, write_stream))
                await self._negotiate_lowlevel_session(session)
                sdk_client = None
        except asyncio.CancelledError:
            self._reset_state()
            await stack.aclose()
            raise
        except MCPError:
            self._reset_state()
            await stack.aclose()
            raise
        except Exception as exc:
            self._reset_state()
            await stack.aclose()
            raise MCPConnectionError(
                f"Failed to connect to MCP server '{self._server_name}': {exc}",
                server_name=self._server_name,
            ) from exc

        self._exit_stack = stack
        self._sdk_client = sdk_client
        self._session = session
        self._connected = True
        return self

    async def _connect_injected_session(self) -> None:
        """Initialize or negotiate a caller-owned session without taking ownership."""
        session = self._injected_session
        try:
            await self._negotiate_lowlevel_session(session)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise MCPSessionError(
                f"Failed to initialize injected MCP session for '{self._server_name}': {exc}",
                server_name=self._server_name,
            ) from exc
        self._sdk_client = None
        self._session = session
        self._connected = True

    async def _retry_modern_discover(self, session: Any, discover_fn: Any, exc: Exception) -> bool:
        mutual_modern = _select_mutual_modern_version(exc)
        if mutual_modern is None:
            return False
        send_discover_fn = getattr(session, "send_discover", None)
        if callable(send_discover_fn):
            await send_discover_fn(mutual_modern)
            return True
        try:
            await discover_fn(mutual_modern)
            return True
        except TypeError:
            return False

    async def _negotiate_lowlevel_session(self, session: Any) -> None:
        """Negotiate protocol on a low-level ClientSession or injected session."""
        if self._protocol_mode == "legacy":
            init_fn = getattr(session, "initialize", None)
            if callable(init_fn):
                await init_fn()
            return

        if callable(getattr(session, "send_discover", None)) and callable(getattr(session, "adopt", None)):
            try:
                probe_mod = importlib.import_module("mcp.client._probe")
                negotiate_auto = getattr(probe_mod, "negotiate_auto", None)
                if callable(negotiate_auto):
                    await negotiate_auto(session)
                    return
            except ImportError:
                pass

        discover_fn = getattr(session, "discover", None)
        init_fn = getattr(session, "initialize", None)
        if callable(discover_fn):
            try:
                await discover_fn()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if await self._retry_modern_discover(session, discover_fn, exc):
                    return
                if callable(init_fn) and _is_sdk_discover_fallback_error(exc):
                    await init_fn()
                    return
                raise

        if callable(init_fn):
            await init_fn()

    def _reset_state(self) -> None:
        self._exit_stack = None
        self._sdk_client = None
        self._session = None
        self._connected = False

    def _build_transport_context(self, stack: AsyncExitStack) -> Any:
        if self._transport_factory is not None:
            return self._transport_factory()

        if isinstance(self._transport_config, StdioTransportConfig):
            mcp_stdio = _import_mcp_module("mcp.client.stdio")
            params_cls = getattr(mcp_stdio, "StdioServerParameters")
            stdio_client = getattr(mcp_stdio, "stdio_client")
            params = params_cls(
                command=self._transport_config.command,
                args=list(self._transport_config.args),
                env=copy.deepcopy(self._transport_config.env) if self._transport_config.env is not None else None,
                cwd=self._transport_config.cwd,
            )
            return stdio_client(params)

        if isinstance(self._transport_config, StreamableHTTPTransportConfig):
            mcp_http = _import_mcp_module("mcp.client.streamable_http")
            http_fn = getattr(mcp_http, "streamable_http_client", None)
            if http_fn is None:
                raise MCPConfigurationError(
                    "Installed 'mcp' SDK does not expose 'streamable_http_client' (MCP SDK v2 / mcp>=2.0.0,<3 is required)",
                    server_name=self._server_name,
                )

            if self._transport_config.http_client is not None:
                http_client = self._transport_config.http_client
            else:
                http_client = self._build_owned_httpx2_client(stack)

            return http_fn(
                self._transport_config.url,
                http_client=http_client,
                terminate_on_close=self._transport_config.terminate_on_close,
            )

        raise MCPConfigurationError("No transport configured", server_name=self._server_name)

    def _build_owned_httpx2_client(self, stack: AsyncExitStack) -> Any:
        """Build an internally owned httpx2.AsyncClient for MCP SDK v2 Streamable HTTP."""
        assert isinstance(self._transport_config, StreamableHTTPTransportConfig)
        httpx2 = _import_mcp_module("httpx2", package_label="httpx2")
        timeout = httpx2.Timeout(
            self._transport_config.timeout,
            read=self._transport_config.read_timeout,
        )
        client_kwargs: Dict[str, Any] = {"timeout": timeout}
        if self._transport_config.headers is not None:
            client_kwargs["headers"] = dict(self._transport_config.headers)
        client = httpx2.AsyncClient(**client_kwargs)
        stack.push_async_callback(client.aclose)
        return client

    def _unpack_streams(self, streams: Any) -> tuple[Any, Any]:
        if isinstance(streams, (tuple, list)) and len(streams) == 2:
            return streams[0], streams[1]
        raise MCPConnectionError(
            f"MCP transport for '{self._server_name}' must yield a 2-tuple (read_stream, write_stream)",
            server_name=self._server_name,
        )

    async def disconnect(self) -> None:
        """
        Idempotently close internally owned MCP session and transport resources.

        Caller-injected sessions and caller-owned HTTP clients are never closed.
        """
        stack = self._exit_stack
        self._reset_state()

        if self._owns_session and stack is not None:
            await stack.aclose()

    async def __aenter__(self) -> "MCPClient":
        return await self.connect()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        await self.disconnect()
        return False

    def _require_session(self) -> Any:
        if not self.is_connected:
            raise MCPSessionError(
                f"MCP client '{self._server_name}' is not connected; call connect() or use 'async with'",
                server_name=self._server_name,
            )
        return self._session

    async def _fetch_tools_page(self, session: Any, cursor: Optional[str]) -> Any:
        if self._sdk_client is not None:
            if cursor is None:
                return await self._sdk_client.list_tools()
            return await self._sdk_client.list_tools(cursor=cursor)

        if cursor is None:
            return await session.list_tools()

        try:
            mcp_types = importlib.import_module("mcp.types")
            params_cls = getattr(mcp_types, "PaginatedRequestParams", None)
            params = params_cls(cursor=cursor) if params_cls is not None else SimpleNamespace(cursor=cursor)
        except ImportError:
            params = SimpleNamespace(cursor=cursor)
        return await session.list_tools(params=params)

    def _extract_next_cursor(self, raw_result: Any) -> Optional[str]:
        raw_cursor = _get_raw_field(raw_result, "next_cursor", default=None)
        if raw_cursor is None:
            return None
        if not isinstance(raw_cursor, str) or not raw_cursor.strip():
            raise MCPToolConversionError(
                f"MCP server '{self._server_name}' returned malformed pagination next_cursor: {raw_cursor!r}",
                server_name=self._server_name,
            )
        return raw_cursor

    def _parse_tools_page(self, raw_result: Any, seen_names: set[str]) -> List[MCPToolMetadata]:
        raw_tools = _get_field(raw_result, "tools", default=None)
        if raw_tools is None:
            raise MCPToolConversionError(
                f"MCP server '{self._server_name}' returned malformed list_tools response (missing 'tools')",
                server_name=self._server_name,
            )
        if not isinstance(raw_tools, (list, tuple)):
            raise MCPToolConversionError(
                f"MCP server '{self._server_name}' returned non-list 'tools' payload",
                server_name=self._server_name,
            )

        page_tools: List[MCPToolMetadata] = []
        for raw_tool in raw_tools:
            name = _get_field(raw_tool, "name")
            if not isinstance(name, str) or not name.strip():
                raise MCPToolConversionError(
                    f"MCP server '{self._server_name}' returned a tool without a valid name",
                    server_name=self._server_name,
                )
            clean_name = name.strip()
            if clean_name in seen_names:
                raise MCPToolConversionError(
                    f"MCP server '{self._server_name}' exposed duplicate tool name '{clean_name}'",
                    server_name=self._server_name,
                    tool_name=clean_name,
                )
            seen_names.add(clean_name)

            description = _get_field(raw_tool, "description", default="")
            if description is None:
                description = ""
            if not isinstance(description, str):
                raise MCPToolConversionError(
                    f"MCP tool '{clean_name}' has non-string description",
                    server_name=self._server_name,
                    tool_name=clean_name,
                )

            schema = _get_field(raw_tool, "input_schema", default=None)
            if schema is None:
                schema = {"type": "object", "properties": {}}
            if not isinstance(schema, Mapping):
                raise MCPToolConversionError(
                    f"MCP tool '{clean_name}' has malformed non-mapping input_schema",
                    server_name=self._server_name,
                    tool_name=clean_name,
                )

            try:
                page_tools.append(
                    MCPToolMetadata(
                        name=clean_name,
                        server_name=self._server_name,
                        description=description,
                        input_schema=copy.deepcopy(dict(schema)),
                    )
                )
            except Exception as exc:
                raise MCPToolConversionError(
                    f"Invalid metadata for MCP tool '{clean_name}': {exc}",
                    server_name=self._server_name,
                    tool_name=clean_name,
                ) from exc

        return page_tools

    async def list_tools(self) -> List[MCPToolMetadata]:
        """
        Discover and validate all tools exposed by the connected MCP server across
        all pagination pages until ``next_cursor`` is ``None``.
        """
        session = self._require_session()
        discovered: List[MCPToolMetadata] = []
        seen_names: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: Optional[str] = None

        for _ in range(_MAX_PAGINATION_PAGES):
            try:
                raw_result = await self._fetch_tools_page(session, cursor)
            except asyncio.CancelledError:
                raise
            except MCPError:
                raise
            except Exception as exc:
                raise MCPToolError(
                    f"Failed to list tools from MCP server '{self._server_name}': {exc}",
                    server_name=self._server_name,
                ) from exc

            discovered.extend(self._parse_tools_page(raw_result, seen_names))
            next_cursor = self._extract_next_cursor(raw_result)
            if next_cursor is None:
                return discovered
            if next_cursor in seen_cursors:
                raise MCPToolConversionError(
                    f"MCP server '{self._server_name}' repeated pagination cursor '{next_cursor}'",
                    server_name=self._server_name,
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        raise MCPToolConversionError(
            f"MCP server '{self._server_name}' exceeded maximum pagination limit ({_MAX_PAGINATION_PAGES} pages)",
            server_name=self._server_name,
        )

    async def call_tool(self, tool_name: str, arguments: Optional[Mapping[str, Any]] = None) -> MCPToolResult:
        """Invoke a remote MCP tool and normalize its text, structured, and error outputs."""
        session = self._require_session()
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise MCPToolError(
                "tool_name must be a non-empty string",
                server_name=self._server_name,
                code=400,
            )
        if arguments is not None and not isinstance(arguments, Mapping):
            raise MCPToolError(
                f"Arguments for MCP tool '{tool_name}' must be a mapping",
                server_name=self._server_name,
                tool_name=tool_name,
                code=400,
            )

        args_dict = copy.deepcopy(dict(arguments)) if arguments is not None else {}

        try:
            target = self._sdk_client if self._sdk_client is not None else session
            raw_result = await target.call_tool(tool_name, arguments=args_dict)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise MCPToolError(
                f"MCP tool '{tool_name}' on server '{self._server_name}' failed: {exc}",
                server_name=self._server_name,
                tool_name=tool_name,
            ) from exc

        return self._normalize_call_result(tool_name, raw_result)

    def _normalize_call_result(self, tool_name: str, raw_result: Any) -> MCPToolResult:
        is_error = bool(_get_field(raw_result, "is_error", default=False))
        structured = _get_field(raw_result, "structured_content", default=None)
        if structured is not None and isinstance(structured, Mapping):
            structured = copy.deepcopy(dict(structured))
        elif structured is not None:
            structured = {"value": structured}

        raw_content = _get_field(raw_result, "content", default=()) or ()
        text_items: List[str] = []
        raw_items: List[Dict[str, Any]] = []

        for item in raw_content:
            if hasattr(item, "model_dump"):
                dumped = item.model_dump(mode="json")
            elif isinstance(item, Mapping):
                dumped = copy.deepcopy(dict(item))
            else:
                dumped = {
                    "type": str(_get_field(item, "type", default="text")),
                    "text": str(_get_field(item, "text", default=item)),
                }

            raw_items.append(dumped)
            item_type = dumped.get("type")
            if item_type == "text" and isinstance(dumped.get("text"), str):
                text_items.append(dumped["text"])

        return MCPToolResult(
            tool_name=tool_name,
            server_name=self._server_name,
            text_items=tuple(text_items),
            structured_content=structured,
            raw_items=tuple(raw_items),
            is_error=is_error,
        )


__all__ = ["MCPClient", "ProtocolMode", "TransportConfig"]
