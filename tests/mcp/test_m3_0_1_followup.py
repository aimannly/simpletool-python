"""
Focused regression tests for M3.0.1 Follow-Up — Independent Review & Correctness Hardening:
- Target A: Fail-closed protocol negotiation fallback on -32022 edge cases
- Target B: JSON Schema edge cases (B1 empty/mixed/duplicate type arrays, B2 null constraint values,
  B3 empty-string required property names, B4 unsatisfiable required + additionalProperties=false,
  B5 constraint composition non-regression)
- Target C: MCP content metadata fidelity (annotations, title, MIME, URI, valid & invalid embedded blobs,
  unsupported blocks, ordered mixed content)
"""
import asyncio
import base64
import json
from types import SimpleNamespace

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
    MCPSessionError,
    MCPToolConversionError,
    MCPToolMetadata,
    MCPToolResult,
    convert_mcp_tool,
)
from simpletool.mcp.adapter import _convert_mcp_result_to_content


class _RecordingSession:
    def __init__(self):
        self.calls = []

    async def initialize(self):
        return None

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return SimpleNamespace(
            is_error=False,
            content=[SimpleNamespace(type="text", text="ok")],
            structured_content=None,
        )


# ---------------------------------------------------------------------------
# Target A: Fail-Closed Protocol Fallback for -32022 and Error Categories
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_target_a_protocol_fallback_fail_closed_on_malformed_32022():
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

    # Malformed / absent / empty / modern-only -32022 MUST NOT fall back
    no_fallback_cases = [
        RpcErr(-32022, "Unsupported version", None),
        RpcErr(-32022, "Unsupported version", {}),
        RpcErr(-32022, "Unsupported version", {"supported": None}),
        RpcErr(-32022, "Unsupported version", {"supported": "2025-11-25"}),
        RpcErr(-32022, "Unsupported version", {"supported": 123}),
        RpcErr(-32022, "Unsupported version", {"supported": []}),
        RpcErr(-32022, "Unsupported version", {"supported": [123, "2025-11-25"]}),
        RpcErr(-32022, "Unsupported version", {"supported": ["2026-07-28"]}),
        RpcErr(-32600, "Invalid Request"),
        ConnectionResetError("transport reset"),
        PermissionError("401 Unauthorized"),
    ]
    for exc in no_fallback_cases:
        sess = ProbeSession(exc)
        with pytest.raises(MCPSessionError):
            await MCPClient("fail_closed", session=sess, protocol_mode="auto").connect()
        assert sess.initialized == 0, f"Fail-open fallback triggered for {exc!r} (data={getattr(exc, 'data', None)!r})"

    # -32601 (Method not found) triggers documented legacy fallback; -32022 does not
    sess_32601 = ProbeSession(RpcErr(-32601, "Method not found"))
    async with MCPClient("ok_fb", session=sess_32601, protocol_mode="auto") as client:
        assert sess_32601.initialized == 1
        assert client.protocol_version == "2025-11-25"

    sess_32022_leg = ProbeSession(RpcErr(-32022, "Unsupported version", {"supported": ["2025-11-25"]}))
    with pytest.raises(MCPSessionError, match="Unsupported version"):
        await MCPClient("no_fb_32022", session=sess_32022_leg, protocol_mode="auto").connect()
    assert sess_32022_leg.initialized == 0

    # CancelledError propagates directly
    sess_cancel = ProbeSession(asyncio.CancelledError("cancelled"))
    with pytest.raises(asyncio.CancelledError):
        await MCPClient("cancel_srv", session=sess_cancel, protocol_mode="auto").connect()
    assert sess_cancel.initialized == 0


# ---------------------------------------------------------------------------
# Target B: JSON Schema Edge Cases (B1-B4)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_target_b1_b2_type_arrays_and_null_constraints():
    session = _RecordingSession()
    async with MCPClient("b_srv", session=session) as client:
        # B1: empty, mixed/invalid, and duplicate type arrays rejected with MCPToolConversionError
        for bad_type in ([], [123], ["string", 42], ["string", "string"]):
            schema = {"type": "object", "properties": {"x": {"type": bad_type}}}
            with pytest.raises(MCPToolConversionError):
                convert_mcp_tool(client, MCPToolMetadata(name="b1", server_name="b_srv", input_schema=schema))

        # B2: null constraint values rejected on BOTH untyped and typed schemas
        for bad_prop in (
            {"minItems": None},
            {"maxItems": None},
            {"minimum": None},
            {"maximum": None},
            {"minLength": None},
            {"maxLength": None},
            {"pattern": None},
            {"type": "array", "minItems": None},
            {"type": "array", "maxItems": None},
            {"type": "integer", "minimum": None},
            {"type": "string", "minLength": None},
        ):
            schema = {"type": "object", "properties": {"x": bad_prop}}
            with pytest.raises(MCPToolConversionError):
                convert_mcp_tool(client, MCPToolMetadata(name="b2", server_name="b_srv", input_schema=schema))


@pytest.mark.asyncio
async def test_target_b3_b4_empty_required_name_and_unsatisfiable_schema_runtime_semantics():
    session = _RecordingSession()
    async with MCPClient("b34_srv", session=session) as client:
        registry = ToolRegistry()
        executor = ToolExecutor(registry)

        # B3: empty string "" is a valid JSON Schema required property name
        empty_key_schema = {"type": "object", "properties": {}, "required": [""]}
        t_empty = convert_mcp_tool(
            client, MCPToolMetadata(name="empty_req", server_name="b34_srv", input_schema=empty_key_schema)
        )
        registry.register(t_empty)

        res_missing = await executor.execute_async("empty_req", {})
        assert isinstance(res_missing[0], ErrorContent)
        assert len(session.calls) == 0

        res_present = await executor.execute_async("empty_req", {"": "present"})
        assert isinstance(res_present[0], TextContent)
        assert session.calls[-1] == ("empty_req", {"": "present"})

        # B4: unsatisfiable schema is valid at conversion time, rejects all instances at runtime
        unsat_schema = {
            "type": "object",
            "properties": {},
            "required": ["token"],
            "additionalProperties": False,
        }
        t_unsat = convert_mcp_tool(
            client, MCPToolMetadata(name="unsat", server_name="b34_srv", input_schema=unsat_schema)
        )
        registry.register(t_unsat)

        assert isinstance((await executor.execute_async("unsat", {}))[0], ErrorContent)
        assert isinstance((await executor.execute_async("unsat", {"token": "abc"}))[0], ErrorContent)
        assert len(session.calls) == 1  # Only the valid empty_req call reached the server


# ---------------------------------------------------------------------------
# Target C: MCP Content Metadata Fidelity & Invalid Embedded Blobs
# ---------------------------------------------------------------------------

def test_target_c_content_annotations_metadata_and_invalid_embedded_blob():
    img_b64 = base64.b64encode(b"fake-png").decode("ascii")
    blob_b64 = base64.b64encode(b"valid-pdf").decode("ascii")

    raw_items = (
        {
            "type": "text",
            "text": "hello",
            "annotations": {"audience": ["user"], "priority": 0.9},
        },
        {
            "type": "image",
            "data": img_b64,
            "mime_type": "image/png",
            "annotations": {"audience": ["assistant"]},
        },
        {
            "type": "resource_link",
            "uri": "file:///readme.md",
            "name": "readme.md",
            "title": "Project README",
            "mime_type": "text/markdown",
            "annotations": {"priority": 1.0},
        },
        {
            "type": "resource",
            "resource": {"uri": "file:///note.txt", "text": "note body", "mime_type": "text/plain"},
            "annotations": {"audience": ["user"]},
        },
        {
            "type": "resource",
            "resource": {"uri": "file:///valid.pdf", "blob": blob_b64, "mime_type": "application/pdf"},
            "annotations": {"priority": 0.5},
        },
        {
            "type": "resource",
            "resource": {
                "uri": "file:///corrupt.bin",
                "blob": "!!!not-valid-base64!!!",
                "mime_type": "application/octet-stream",
            },
        },
        {
            "type": "audio",
            "data": "QUFB",
            "mime_type": "audio/wav",
        },
    )

    res = MCPToolResult(tool_name="t", server_name="s", text_items=("hello",), raw_items=raw_items)
    out = _convert_mcp_result_to_content(res)
    assert len(out) == 7

    # 1. Text with annotations preserved
    assert isinstance(out[0], TextContent) and out[0].text == "hello"
    assert getattr(out[0], "annotations", None) == {"audience": ["user"], "priority": 0.9}

    # 2. Image with mime_type and annotations preserved
    assert isinstance(out[1], ImageContent) and out[1].image == img_b64 and out[1].mime_type == "image/png"
    assert getattr(out[1], "annotations", None) == {"audience": ["assistant"]}

    # 3. Resource link with title, mime_type, and annotations preserved
    assert isinstance(out[2], ResourceContent) and str(out[2].uri) == "file:///readme.md"
    assert out[2].mime_type == "text/markdown"
    assert getattr(out[2], "title", None) == "Project README"
    assert getattr(out[2], "annotations", None) == {"priority": 1.0}

    # 4. Embedded text resource preserves URI, mime_type, and annotations
    assert isinstance(out[3], TextContent) and out[3].text == "note body"
    assert getattr(out[3], "mcp_resource_uri", None) == "file:///note.txt"
    assert getattr(out[3], "mime_type", None) == "text/plain"
    assert getattr(out[3], "annotations", None) == {"audience": ["user"]}

    # 5. Valid embedded blob -> FileContent with URI, mime_type, and annotations preserved
    assert isinstance(out[4], FileContent) and out[4].file == blob_b64 and out[4].mime_type == "application/pdf"
    assert getattr(out[4], "mcp_resource_uri", None) == "file:///valid.pdf"
    assert getattr(out[4], "annotations", None) == {"priority": 0.5}

    # 6. Invalid embedded blob -> lossless raw JSON TextContent (never silently dropped!)
    assert isinstance(out[5], TextContent)
    parsed_bad = json.loads(out[5].text)
    assert parsed_bad["resource"]["blob"] == "!!!not-valid-base64!!!"
    assert getattr(out[5], "mcp_raw_content", None)["resource"]["uri"] == "file:///corrupt.bin"

    # 7. Unsupported audio block -> lossless raw JSON TextContent
    assert isinstance(out[6], TextContent)
    assert getattr(out[6], "mcp_raw_content", None) == {"type": "audio", "data": "QUFB", "mime_type": "audio/wav"}
