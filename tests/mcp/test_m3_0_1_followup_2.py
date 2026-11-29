"""
Regression tests for M3.0.1 Follow-Up Revision 2:
- Task A: MCP protocol -32022 (never trigger legacy initialize fallback; retry mutually
  supported modern version or surface protocol error; preserve -32601 legacy fallback)
- Task B: Embedded resource blob preservation (missing, null, invalid string, valid base64,
  and blob with additional metadata)
- Task C: Null-valued extra metadata preservation with deep-copy semantics and native field protection
"""
import base64
import json

import pytest

from simpletool import FileContent, ImageContent, ResourceContent, TextContent
from simpletool.mcp import MCPClient, MCPSessionError, MCPToolResult
from simpletool.mcp.adapter import _convert_mcp_result_to_content


# ---------------------------------------------------------------------------
# Task A: MCP Protocol -32022 Version Negotiation (Cases 1–5)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_task_a_protocol_32022_never_downgrades_to_legacy_initialize():
    class RpcErr(Exception):
        def __init__(self, code, message, data=None):
            super().__init__(message)
            self.code = code
            self.data = data

    class ModernNegotiationSession:
        def __init__(self, first_exc):
            self._first_exc = first_exc
            self.discover_calls = []
            self.initialized = 0
            self.protocol_version = None

        async def discover(self, version=None):
            self.discover_calls.append(version)
            if version is None:
                raise self._first_exc
            self.protocol_version = version

        async def initialize(self):
            self.initialized += 1
            self.protocol_version = "2025-11-25"

    # Case 1: supported = ["2026-07-28", "2025-11-25"] -> modern negotiation, NO initialize fallback
    s1 = ModernNegotiationSession(
        RpcErr(-32022, "Unsupported protocol version", {"supported": ["2026-07-28", "2025-11-25"]})
    )
    async with MCPClient("case1", session=s1, protocol_mode="auto") as c1:
        assert s1.discover_calls == [None, "2026-07-28"]
        assert s1.initialized == 0
        assert c1.protocol_version == "2026-07-28"

    # Case 2: supported = ["2025-11-25"] -> NO initialize fallback, surface protocol error
    s2 = ModernNegotiationSession(
        RpcErr(-32022, "Unsupported protocol version", {"supported": ["2025-11-25"]})
    )
    with pytest.raises(MCPSessionError, match="Unsupported protocol version"):
        await MCPClient("case2", session=s2, protocol_mode="auto").connect()
    assert s2.initialized == 0

    # Case 3: supported = ["2026-07-28"] -> modern negotiation, NO initialize fallback
    s3 = ModernNegotiationSession(
        RpcErr(-32022, "Unsupported protocol version", {"supported": ["2026-07-28"]})
    )
    async with MCPClient("case3", session=s3, protocol_mode="auto") as c3:
        assert s3.discover_calls == [None, "2026-07-28"]
        assert s3.initialized == 0
        assert c3.protocol_version == "2026-07-28"

    # Case 4: supported absent, null, malformed, or empty -> NO legacy fallback, surface error
    for bad_data in (None, {}, {"supported": None}, {"supported": "2026-07-28"}, {"supported": []}):
        s4 = ModernNegotiationSession(RpcErr(-32022, "Unsupported protocol version", bad_data))
        with pytest.raises(MCPSessionError, match="Unsupported protocol version"):
            await MCPClient("case4", session=s4, protocol_mode="auto").connect()
        assert s4.initialized == 0

    # Case 5: -32601 Method Not Found -> documented legacy fallback preserved
    s5 = ModernNegotiationSession(RpcErr(-32601, "Method not found"))
    async with MCPClient("case5", session=s5, protocol_mode="auto") as c5:
        assert s5.initialized == 1
        assert c5.protocol_version == "2025-11-25"


# ---------------------------------------------------------------------------
# Task B: Embedded Resource Blob Preservation
# ---------------------------------------------------------------------------

def test_task_b_embedded_resource_blob_cases():
    valid_b64 = base64.b64encode(b"binary-payload").decode("ascii")

    # 1. Missing blob -> ResourceContent (no blob key present)
    r_missing = MCPToolResult(
        tool_name="t",
        server_name="s",
        raw_items=({"type": "resource", "resource": {"uri": "file:///empty.bin", "mime_type": "application/octet-stream"}},),
    )
    out_missing = _convert_mcp_result_to_content(r_missing)
    assert len(out_missing) == 1 and isinstance(out_missing[0], ResourceContent)
    assert str(out_missing[0].uri) == "file:///empty.bin"
    assert out_missing[0].mime_type == "application/octet-stream"

    # 2. Explicit null blob -> lossless raw JSON TextContent (never silently dropped)
    r_null = MCPToolResult(
        tool_name="t",
        server_name="s",
        raw_items=(
            {
                "type": "resource",
                "resource": {"uri": "file:///null.bin", "blob": None, "mime_type": "application/octet-stream"},
            },
        ),
    )
    out_null = _convert_mcp_result_to_content(r_null)
    assert len(out_null) == 1 and isinstance(out_null[0], TextContent)
    parsed_null = json.loads(out_null[0].text)
    assert "blob" in parsed_null["resource"] and parsed_null["resource"]["blob"] is None
    assert getattr(out_null[0], "mcp_raw_content", None)["resource"]["uri"] == "file:///null.bin"

    # 3. Invalid string blob -> lossless raw JSON TextContent
    r_invalid = MCPToolResult(
        tool_name="t",
        server_name="s",
        raw_items=(
            {
                "type": "resource",
                "resource": {"uri": "file:///bad.bin", "blob": "!!!invalid!!!", "mime_type": "application/octet-stream"},
            },
        ),
    )
    out_invalid = _convert_mcp_result_to_content(r_invalid)
    assert len(out_invalid) == 1 and isinstance(out_invalid[0], TextContent)
    assert json.loads(out_invalid[0].text)["resource"]["blob"] == "!!!invalid!!!"

    # 4. Valid base64 blob -> FileContent with MIME type & URI preserved
    r_valid = MCPToolResult(
        tool_name="t",
        server_name="s",
        raw_items=(
            {
                "type": "resource",
                "resource": {"uri": "file:///ok.bin", "blob": valid_b64, "mime_type": "application/octet-stream"},
            },
        ),
    )
    out_valid = _convert_mcp_result_to_content(r_valid)
    assert len(out_valid) == 1 and isinstance(out_valid[0], FileContent)
    assert out_valid[0].file == valid_b64
    assert out_valid[0].mime_type == "application/octet-stream"
    assert out_valid[0].file_name == "file:///ok.bin"
    assert getattr(out_valid[0], "mcp_resource_uri", None) == "file:///ok.bin"

    # 5. Valid blob with additional metadata (annotations + resource custom ext)
    r_meta = MCPToolResult(
        tool_name="t",
        server_name="s",
        raw_items=(
            {
                "type": "resource",
                "resource": {
                    "uri": "file:///meta.pdf",
                    "blob": valid_b64,
                    "mime_type": "application/pdf",
                    "checksum": "sha256:abc",
                },
                "annotations": {"audience": ["user"]},
            },
        ),
    )
    out_meta = _convert_mcp_result_to_content(r_meta)
    assert len(out_meta) == 1 and isinstance(out_meta[0], FileContent)
    assert getattr(out_meta[0], "annotations", None) == {"audience": ["user"]}
    assert getattr(out_meta[0], "checksum", None) == "sha256:abc"


# ---------------------------------------------------------------------------
# Task C: Null-Valued Metadata Preservation & Deep-Copy Isolation
# ---------------------------------------------------------------------------

def test_task_c_null_metadata_preserved_deep_copied_and_no_native_collision():
    nested_meta = {"nested_null": None, "tags": ["a"]}
    img_b64 = base64.b64encode(b"img").decode("ascii")
    raw_items = (
        {
            "type": "text",
            "text": "hello",
            "annotations": None,
            "custom_ext": nested_meta,
        },
        {
            "type": "image",
            "data": img_b64,
            "mime_type": "image/png",
            "image": "should-not-collide-with-native-field",
            "annotations": None,
        },
    )
    res = MCPToolResult(tool_name="t", server_name="s", text_items=("hello",), raw_items=raw_items)
    out = _convert_mcp_result_to_content(res)

    assert len(out) == 2
    assert isinstance(out[0], TextContent)
    assert "annotations" in out[0].model_extra and out[0].model_extra["annotations"] is None
    assert out[0].model_extra["custom_ext"] == {"nested_null": None, "tags": ["a"]}

    # Verify deep-copy isolation
    nested_meta["tags"].append("mutated")
    assert out[0].model_extra["custom_ext"]["tags"] == ["a"]

    # Verify native ImageContent.image field is NOT overwritten by extra key collision
    assert isinstance(out[1], ImageContent)
    assert out[1].image == img_b64
    assert "annotations" in out[1].model_extra and out[1].model_extra["annotations"] is None
