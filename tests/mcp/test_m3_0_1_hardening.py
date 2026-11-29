"""
Focused regression tests for M3.0.1 — Correctness & Reliability Hardening:
- Priority A: JSON Schema correctness (A1 enum/const + type/constraints, A2 missing required,
  A3 untyped conditional constraints, A4 error normalization)
- Priority B: Ordered lossless MCP content preservation (text, image, file, resource, structured,
  error, empty, unsupported raw metadata, and real MCP SDK v2 text+image)
- Priority C: Protocol negotiation fallback precision (no fallback on -32600, auth, transport, server errors)
- Priority D: Strict transport config validation (no silent coercion of args/env/headers/cwd)
- Priority E: Optional dependency error handling (missing SDK vs broken/incompatible internal ImportError)
"""
import asyncio
import base64
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError as PydanticValidationError
import pytest

from simpletool import (
    ErrorContent,
    FileContent,
    ImageContent,
    ResourceContent,
    TextContent,
    ToolExecutor,
    ToolRegistry,
)
from simpletool.mcp import (
    MCPClient,
    MCPConfigurationError,
    MCPDependencyError,
    MCPSessionError,
    MCPToolConversionError,
    MCPToolMetadata,
    MCPToolResult,
    StdioTransportConfig,
    StreamableHTTPTransportConfig,
    convert_mcp_tool,
    register_mcp_tools,
)
from simpletool.mcp.adapter import _convert_mcp_result_to_content
from simpletool.mcp.client import _import_mcp_module


class _RecordingSession:
    def __init__(self, handler=None):
        self.calls = []
        self._handler = handler

    async def initialize(self):
        return None

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        if self._handler is not None:
            return await self._handler(name, arguments or {})
        return SimpleNamespace(
            is_error=False,
            content=[SimpleNamespace(type="text", text="ok")],
            structured_content=None,
        )


# ---------------------------------------------------------------------------
# Priority A1: Enum and Const Type & Constraint Enforcement
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a1_enum_and_const_enforce_declared_type_and_constraints():
    schema = {
        "type": "object",
        "properties": {
            "str_with_num_enum": {"type": "string", "enum": ["ok", 123]},
            "int_with_str_enum": {"type": "integer", "enum": [1, "1"]},
            "int_vs_bool_enum": {"type": "integer", "enum": [0, 1]},
            "bool_vs_int_enum": {"type": "boolean", "enum": [True]},
            "const_incompatible": {"type": "integer", "const": "5"},
            "str_enum_minlen": {"type": "string", "enum": ["a", "abcd"], "minLength": 3},
            "int_enum_min": {"type": "integer", "enum": [1, 10], "minimum": 5},
            "nested": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "enum": ["gold", 99], "pattern": r"^[a-z]+$"},
                    "flag": {"type": "boolean", "const": True},
                },
                "additionalProperties": False,
            },
            "items_enum": {
                "type": "array",
                "items": {"type": "string", "enum": ["x", "xyz", 42], "minLength": 2},
            },
            "items_const": {
                "type": "array",
                "items": {"type": "integer", "const": 7},
            },
        },
        "additionalProperties": False,
    }

    session = _RecordingSession()
    async with MCPClient("a1_srv", session=session) as client:
        tool = convert_mcp_tool(client, MCPToolMetadata(name="a1_tool", server_name="a1_srv", input_schema=schema))
        registry = ToolRegistry()
        registry.register(tool)
        executor = ToolExecutor(registry)

        invalid_cases = [
            {"str_with_num_enum": 123},
            {"int_with_str_enum": "1"},
            {"int_vs_bool_enum": True},
            {"int_vs_bool_enum": False},
            {"bool_vs_int_enum": 1},
            {"const_incompatible": "5"},
            {"const_incompatible": 5},
            {"str_enum_minlen": "a"},
            {"int_enum_min": 1},
            {"nested": {"tier": 99}},
            {"nested": {"flag": 1}},
            {"items_enum": ["x"]},
            {"items_enum": [42]},
            {"items_const": [True]},
            {"items_const": ["7"]},
        ]
        for bad in invalid_cases:
            res = await executor.execute_async("a1_tool", bad)
            assert len(res) == 1 and isinstance(res[0], ErrorContent), f"Expected rejection for {bad}"

        assert len(session.calls) == 0

        valid_payload = {
            "str_with_num_enum": "ok",
            "int_with_str_enum": 1,
            "int_vs_bool_enum": 1,
            "bool_vs_int_enum": True,
            "str_enum_minlen": "abcd",
            "int_enum_min": 10,
            "nested": {"tier": "gold", "flag": True},
            "items_enum": ["xyz"],
            "items_const": [7, 7],
        }
        res = await executor.execute_async("a1_tool", valid_payload)
        assert len(res) == 1 and isinstance(res[0], TextContent)
        assert len(session.calls) == 1


# ---------------------------------------------------------------------------
# Priority A2: Required Properties Missing from `properties`
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a2_required_missing_from_properties_and_contradictory_schemas():
    session = _RecordingSession()
    async with MCPClient("a2_srv", session=session) as client:
        # 1. Required property absent from properties, additionalProperties allowed
        open_schema = {
            "type": "object",
            "properties": {"known": {"type": "string"}},
            "required": ["known", "extra_token", "extra_token"],  # duplicates handled safely
        }
        tool = convert_mcp_tool(client, MCPToolMetadata(name="a2_open", server_name="a2_srv", input_schema=open_schema))
        registry = ToolRegistry()
        registry.register(tool)
        executor = ToolExecutor(registry)

        # Missing extra_token -> rejected locally
        bad = await executor.execute_async("a2_open", {"known": "v"})
        assert isinstance(bad[0], ErrorContent)
        assert len(session.calls) == 0

        # Supplied extra_token -> accepted and forwarded
        ok = await executor.execute_async("a2_open", {"known": "v", "extra_token": "abc"})
        assert isinstance(ok[0], TextContent)
        assert session.calls[-1] == ("a2_open", {"known": "v", "extra_token": "abc"})

        # 2. Unsatisfiable schema (valid JSON Schema, rejects all instances at runtime)
        unsatisfiable = {
            "type": "object",
            "properties": {},
            "required": ["impossible"],
            "additionalProperties": False,
        }
        unsat_tool = convert_mcp_tool(
            client, MCPToolMetadata(name="a2_unsat", server_name="a2_srv", input_schema=unsatisfiable)
        )
        registry.register(unsat_tool)
        assert isinstance((await executor.execute_async("a2_unsat", {}))[0], ErrorContent)
        assert isinstance((await executor.execute_async("a2_unsat", {"impossible": "v"}))[0], ErrorContent)

        # 3. Malformed required entries (non-string entries rejected)
        for bad_req in ([123], [None]):
            bad_schema = {"type": "object", "properties": {}, "required": bad_req}
            with pytest.raises(MCPToolConversionError, match="required"):
                convert_mcp_tool(client, MCPToolMetadata(name="a2_mal", server_name="a2_srv", input_schema=bad_schema))


# ---------------------------------------------------------------------------
# Priority A3 & A4: Untyped Conditional Schemas & Error Normalization
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a3_a4_untyped_schemas_and_conversion_error_normalization():
    schema = {
        "type": "object",
        "properties": {
            "num_bound": {"minimum": 5, "maximum": 10},
            "str_len": {"minLength": 3, "maxLength": 5},
            "str_pat": {"pattern": r"^[a-z]+$"},
            "arr_bound": {"minItems": 2, "items": {"type": "integer"}},
        },
    }

    session = _RecordingSession()
    async with MCPClient("a3_srv", session=session) as client:
        tool = convert_mcp_tool(client, MCPToolMetadata(name="a3_tool", server_name="a3_srv", input_schema=schema))
        registry = ToolRegistry()
        registry.register(tool)
        executor = ToolExecutor(registry)

        # Violating applicable type constraints -> rejected locally
        for bad in (
            {"num_bound": 4},
            {"num_bound": 11},
            {"str_len": "ab"},
            {"str_len": "abcdef"},
            {"str_pat": "ABC"},
            {"arr_bound": [1]},
            {"arr_bound": [1, "not_int"]},
        ):
            res = await executor.execute_async("a3_tool", bad)
            assert isinstance(res[0], ErrorContent), f"Expected rejection for {bad}"
        assert len(session.calls) == 0

        # Non-applicable types pass conditional JSON Schema semantics, and valid values pass
        ok = await executor.execute_async(
            "a3_tool",
            {
                "num_bound": "not-a-number",
                "str_len": 999,
                "str_pat": True,
                "arr_bound": "not-an-array",
            },
        )
        assert isinstance(ok[0], TextContent)

        ok2 = await executor.execute_async(
            "a3_tool",
            {
                "num_bound": 7,
                "str_len": "abc",
                "str_pat": "hello",
                "arr_bound": [1, 2],
            },
        )
        assert isinstance(ok2[0], TextContent)
        assert len(session.calls) == 2

        # A4: Invalid constraint definitions normalize consistently to MCPToolConversionError
        for invalid_schema in (
            {"type": "object", "properties": {"x": {"type": "integer", "minimum": "five"}}},
            {"type": "object", "properties": {"x": {"type": "integer", "minimum": True}}},
            {"type": "object", "properties": {"x": {"type": "string", "minLength": -1}}},
            {"type": "object", "properties": {"x": {"type": "string", "pattern": "[unclosed"}}},
            {"type": "object", "properties": {"x": {"type": "array", "minItems": "two"}}},
        ):
            with pytest.raises(MCPToolConversionError):
                convert_mcp_tool(client, MCPToolMetadata(name="a4_bad", server_name="a3_srv", input_schema=invalid_schema))


# ---------------------------------------------------------------------------
# Priority B: Lossless Ordered MCP Content Preservation
# ---------------------------------------------------------------------------

def test_b_mcp_content_preservation_all_modalities_and_order():
    img_b64 = base64.b64encode(b"fake-png-data").decode("ascii")
    blob_b64 = base64.b64encode(b"fake-pdf-bytes").decode("ascii")

    # 1. Text only
    r_text = MCPToolResult(
        tool_name="t", server_name="s", text_items=("hello",), raw_items=({"type": "text", "text": "hello"},)
    )
    out_text = _convert_mcp_result_to_content(r_text)
    assert len(out_text) == 1 and isinstance(out_text[0], TextContent) and out_text[0].text == "hello"

    # 2. Image only
    r_img = MCPToolResult(
        tool_name="t",
        server_name="s",
        raw_items=({"type": "image", "data": img_b64, "mime_type": "image/png"},),
    )
    out_img = _convert_mcp_result_to_content(r_img)
    assert len(out_img) == 1 and isinstance(out_img[0], ImageContent)
    assert out_img[0].image == img_b64 and out_img[0].mime_type == "image/png"

    # 3. Text + Image + ResourceLink + Embedded Blob + Unsupported Audio + Structured (order preserved!)
    raw_items = (
        {"type": "text", "text": "caption"},
        {"type": "image", "data": img_b64, "mimeType": "image/jpeg"},
        {"type": "resource_link", "uri": "file:///doc.md", "name": "doc.md", "mime_type": "text/markdown"},
        {"type": "resource", "resource": {"uri": "file:///a.pdf", "blob": blob_b64, "mime_type": "application/pdf"}},
        {"type": "audio", "data": "QUFB", "mime_type": "audio/wav"},
    )
    r_multi = MCPToolResult(
        tool_name="t",
        server_name="s",
        text_items=("caption",),
        raw_items=raw_items,
        structured_content={"count": 5},
    )
    out_multi = _convert_mcp_result_to_content(r_multi)
    assert len(out_multi) == 6
    assert isinstance(out_multi[0], TextContent) and out_multi[0].text == "caption"
    assert isinstance(out_multi[1], ImageContent) and out_multi[1].image == img_b64 and out_multi[1].mime_type == "image/jpeg"
    assert isinstance(out_multi[2], ResourceContent) and str(out_multi[2].uri) == "file:///doc.md"
    assert isinstance(out_multi[3], FileContent) and out_multi[3].file == blob_b64
    assert isinstance(out_multi[4], TextContent) and json.loads(out_multi[4].text)["type"] == "audio"
    assert getattr(out_multi[4], "mcp_raw_content", None) == {"type": "audio", "data": "QUFB", "mime_type": "audio/wav"}
    assert isinstance(out_multi[5], TextContent) and json.loads(out_multi[5].text) == {"count": 5}

    # 4. Empty result
    r_empty = MCPToolResult(tool_name="t", server_name="s")
    out_empty = _convert_mcp_result_to_content(r_empty)
    assert len(out_empty) == 1 and isinstance(out_empty[0], TextContent) and out_empty[0].text == ""

    # 5. Error result preserves text, structured_content, and raw_items
    r_err = MCPToolResult(
        tool_name="t",
        server_name="s",
        text_items=("boom",),
        raw_items=({"type": "text", "text": "boom"}, {"type": "image", "data": img_b64, "mime_type": "image/png"}),
        structured_content={"code": "E_FAIL"},
        is_error=True,
    )
    out_err = _convert_mcp_result_to_content(r_err)
    assert len(out_err) == 1 and isinstance(out_err[0], ErrorContent)
    assert out_err[0].error == "boom"
    assert out_err[0].data["structured_content"] == {"code": "E_FAIL"}
    assert len(out_err[0].data["items"]) == 2


@pytest.mark.asyncio
async def test_b_real_mcp_sdk_v2_preserves_text_and_image_content_in_order():
    mcp_server_mod = pytest.importorskip("mcp.server")
    mcp_types = pytest.importorskip("mcp.types")
    mcp_memory = pytest.importorskip("mcp.shared.memory")

    img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")

    async def on_list_tools(ctx, params):
        return mcp_types.ListToolsResult(
            tools=[mcp_types.Tool(name="render", description="Return text+image", input_schema={"type": "object"})]
        )

    async def on_call_tool(ctx, params):
        return mcp_types.CallToolResult(
            content=[
                mcp_types.TextContent(type="text", text="Rendered preview"),
                mcp_types.ImageContent(type="image", data=img_b64, mime_type="image/png"),
            ],
            is_error=False,
        )

    server = mcp_server_mod.Server("img-srv", on_list_tools=on_list_tools, on_call_tool=on_call_tool)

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
    async with MCPClient("img_srv", transport_factory=mem_transport) as client:
        await register_mcp_tools(client, registry, namespace_tools=True)
        res = await executor.execute_async("img_srv__render", {})
        assert len(res) == 2
        assert isinstance(res[0], TextContent) and res[0].text == "Rendered preview"
        assert isinstance(res[1], ImageContent) and res[1].image == img_b64 and res[1].mime_type == "image/png"


# ---------------------------------------------------------------------------
# Priority C: Protocol Negotiation Fallback Precision
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c_protocol_negotiation_fallback_rules():
    class RpcErr(Exception):
        def __init__(self, code, message, data=None):
            super().__init__(message)
            self.code = code
            self.data = data

    class ProbeSession:
        def __init__(self, exc):
            self._exc = exc
            self.initialized = 0
            self.protocol_version = None

        async def discover(self):
            raise self._exc

        async def initialize(self):
            self.initialized += 1
            self.protocol_version = "2025-11-25"

    # 1. -32601 (Method not found) -> legacy fallback succeeds
    s_32601 = ProbeSession(RpcErr(-32601, "Method not found"))
    async with MCPClient("p1", session=s_32601, protocol_mode="auto") as c1:
        assert s_32601.initialized == 1
        assert c1.protocol_version == "2025-11-25"

    # 2. -32022 with legacy-only version list MUST NOT trigger legacy initialize fallback
    s_32022_legacy_only = ProbeSession(RpcErr(-32022, "Unsupported version", {"supported": ["2025-11-25"]}))
    with pytest.raises(MCPSessionError, match="Unsupported version"):
        await MCPClient("p2", session=s_32022_legacy_only, protocol_mode="auto").connect()
    assert s_32022_legacy_only.initialized == 0

    # 3. -32022 with modern-only disjoint versions -> MUST NOT fall back
    s_32022_modern = ProbeSession(RpcErr(-32022, "Unsupported version", {"supported": ["2028-01-01"]}))
    with pytest.raises(MCPSessionError, match="Unsupported version"):
        await MCPClient("p3", session=s_32022_modern, protocol_mode="auto").connect()
    assert s_32022_modern.initialized == 0

    # 4. -32600 (Invalid request), -32603 (Server error), Transport error, Auth error -> MUST NOT fall back
    for non_fallback_exc in (
        RpcErr(-32600, "Invalid Request"),
        RpcErr(-32603, "Internal error"),
        ConnectionResetError("connection reset"),
        PermissionError("401 Unauthorized"),
    ):
        s = ProbeSession(non_fallback_exc)
        with pytest.raises(MCPSessionError):
            await MCPClient("no_fb", session=s, protocol_mode="auto").connect()
        assert s.initialized == 0, f"Unexpected legacy fallback for {non_fallback_exc!r}"

    # 5. CancelledError propagates directly without fallback
    s_cancel = ProbeSession(asyncio.CancelledError("cancelled"))
    with pytest.raises(asyncio.CancelledError):
        await MCPClient("cancel_fb", session=s_cancel, protocol_mode="auto").connect()
    assert s_cancel.initialized == 0


# ---------------------------------------------------------------------------
# Priority D: Strict Transport Config Validation (No Silent Coercion)
# ---------------------------------------------------------------------------

def test_d_transport_config_rejects_non_string_args_env_headers_and_cwd():
    # Stdio args must be list/tuple of strings only
    for bad_args in ([123], [True], [{"k": "v"}], "not-a-list"):
        with pytest.raises(PydanticValidationError):
            StdioTransportConfig(command="python", args=bad_args)  # type: ignore[arg-type]

    # Stdio env keys and values must be strings only; error must not leak secrets
    for bad_env in ({1: "val"}, {"": "val"}, {"KEY": 123}, {"KEY": True}, {"KEY": ["a"]}):
        with pytest.raises(PydanticValidationError):
            StdioTransportConfig(command="python", env=bad_env)  # type: ignore[arg-type]

    # Stdio cwd must be non-empty string if provided
    for bad_cwd in ("", "   ", 123):
        with pytest.raises(PydanticValidationError):
            StdioTransportConfig(command="python", cwd=bad_cwd)  # type: ignore[arg-type]

    # StreamableHTTP headers keys and values must be strings only
    for bad_headers in ({1: "v"}, {"": "v"}, {"Authorization": 12345}, {"X-Flag": True}):
        with pytest.raises(PydanticValidationError):
            StreamableHTTPTransportConfig(url="https://example.com/mcp", headers=bad_headers)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Priority E: Optional Dependency vs Broken/Incompatible SDK ImportError
# ---------------------------------------------------------------------------

def test_e_import_mcp_module_distinguishes_missing_sdk_from_internal_import_errors():
    # 1. Genuinely missing root package -> MCPDependencyError
    def missing_root(name, package=None):
        raise ModuleNotFoundError("No module named 'mcp'", name="mcp")

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=missing_root):
        with pytest.raises(MCPDependencyError) as exc_info:
            _import_mcp_module("mcp.client.stdio")
        assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)

    # 2. Root package installed, required SDK v2 submodule missing -> MCPConfigurationError
    def missing_submodule(name, package=None):
        raise ModuleNotFoundError("No module named 'mcp.client.streamable_http'", name="mcp.client.streamable_http")

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=missing_submodule):
        with pytest.raises(MCPConfigurationError, match="missing required submodule") as exc_info:
            _import_mcp_module("mcp.client.streamable_http")
        assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)

    # 3. Internal transitive dependency ImportError inside installed SDK -> MCPConfigurationError
    def broken_transitive(name, package=None):
        raise ModuleNotFoundError("No module named 'anyio'", name="anyio")

    with patch("simpletool.mcp.client.importlib.import_module", side_effect=broken_transitive):
        with pytest.raises(MCPConfigurationError, match="internal SDK dependency import error") as exc_info:
            _import_mcp_module("mcp.client.stdio")
        assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)

    # 4. Symbol-level ImportError when root package IS installed -> MCPConfigurationError
    def broken_symbol(name, package=None):
        raise ImportError("cannot import name 'sentinel' from 'typing_extensions'")

    with patch(
        "simpletool.mcp.client.importlib.util.find_spec",
        return_value=SimpleNamespace(origin="/fake/mcp/__init__.py"),
    ), patch("simpletool.mcp.client.importlib.import_module", side_effect=broken_symbol):
        with pytest.raises(MCPConfigurationError, match="internal SDK import failure") as exc_info:
            _import_mcp_module("mcp")
        assert isinstance(exc_info.value.__cause__, ImportError)
