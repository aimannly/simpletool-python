"""
Normalized MCP client error hierarchy for SimpleTool.
"""
from typing import Any, Optional

from simpletool.errors import SimpleToolError
from simpletool.providers.errors import sanitize_error_message


class MCPError(SimpleToolError):
    """Base exception for all MCP client integration errors."""

    def __init__(
        self,
        message: str,
        *,
        server_name: Optional[str] = None,
        code: int = 500,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.server_name = server_name
        merged = dict(details) if details else {}
        if server_name is not None:
            merged.setdefault("server_name", server_name)
        super().__init__(sanitize_error_message(message), code=code, details=merged)


class MCPDependencyError(MCPError):
    """Raised when the optional official 'mcp' SDK is not installed."""

    def __init__(self, package: str = "mcp", extra: str = "mcp") -> None:
        self.package = package
        self.extra = extra
        install_hint = f'pip install "simpletool[{extra}]"'
        super().__init__(
            f"Optional dependency '{package}' is required for MCP client integration. "
            f"Install it with: {install_hint}",
            code=500,
            details={"package": package, "extra": extra, "install_hint": install_hint},
        )


class MCPConfigurationError(MCPError):
    """Raised when MCP transport or client configuration is invalid."""

    def __init__(
        self,
        message: str,
        *,
        server_name: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, server_name=server_name, code=400, details=details)


class MCPConnectionError(MCPError):
    """Raised when establishing or maintaining an MCP transport connection fails."""

    def __init__(
        self,
        message: str,
        *,
        server_name: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, server_name=server_name, code=503, details=details)


class MCPSessionError(MCPError):
    """Raised when an MCP session is not connected, fails initialization, or is misused."""

    def __init__(
        self,
        message: str,
        *,
        server_name: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, server_name=server_name, code=409, details=details)


class MCPToolError(MCPError):
    """Raised when discovering or invoking a remote MCP tool fails."""

    def __init__(
        self,
        message: str,
        *,
        server_name: Optional[str] = None,
        tool_name: Optional[str] = None,
        code: int = 502,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.tool_name = tool_name
        merged = dict(details) if details else {}
        if tool_name is not None:
            merged.setdefault("tool_name", tool_name)
        super().__init__(message, server_name=server_name, code=code, details=merged)


class MCPToolConversionError(MCPError):
    """Raised when remote MCP tool metadata or JSON Schema is malformed or unsupported."""

    def __init__(
        self,
        message: str,
        *,
        server_name: Optional[str] = None,
        tool_name: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.tool_name = tool_name
        merged = dict(details) if details else {}
        if tool_name is not None:
            merged.setdefault("tool_name", tool_name)
        super().__init__(message, server_name=server_name, code=400, details=merged)


__all__ = [
    "MCPError",
    "MCPDependencyError",
    "MCPConfigurationError",
    "MCPConnectionError",
    "MCPSessionError",
    "MCPToolError",
    "MCPToolConversionError",
]
