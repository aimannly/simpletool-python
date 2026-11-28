"""
Optional Model Context Protocol (MCP) Client integration for SimpleTool.

Importing this package does not require the optional 'mcp' SDK to be installed.
Install the official MCP SDK via: ``pip install "simpletool[mcp]"``.
"""
from simpletool.mcp.adapter import (
    convert_mcp_tool,
    register_mcp_tools,
    resolve_registered_tool_name,
    unregister_mcp_tools,
)
from simpletool.mcp.client import MCPClient, ProtocolMode, TransportConfig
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

__all__ = [
    "MCPClient",
    "ProtocolMode",
    "TransportConfig",
    "StdioTransportConfig",
    "StreamableHTTPTransportConfig",
    "MCPToolMetadata",
    "MCPToolResult",
    "convert_mcp_tool",
    "register_mcp_tools",
    "unregister_mcp_tools",
    "resolve_registered_tool_name",
    "MCPError",
    "MCPDependencyError",
    "MCPConfigurationError",
    "MCPConnectionError",
    "MCPSessionError",
    "MCPToolError",
    "MCPToolConversionError",
]
