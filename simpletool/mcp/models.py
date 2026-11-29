"""
Validated configuration and normalized data models for SimpleTool MCP Client integration (MCP SDK v2).
"""
from collections.abc import Mapping
import copy
from typing import Any, Dict, Literal, Optional, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StdioTransportConfig(BaseModel):
    """
    Configuration for connecting to an MCP server over stdio.

    Uses the official MCP SDK v2 ``StdioServerParameters`` without invoking a shell.
    Only explicitly supplied ``env`` entries are passed to the subprocess, and
    ``env`` is excluded from ``repr()`` to avoid leaking secrets in logs.
    """

    model_config = ConfigDict(frozen=True)

    transport: Literal["stdio"] = "stdio"
    command: str = Field(..., min_length=1, description="Executable command to spawn")
    args: Tuple[str, ...] = Field(default=(), description="Command-line arguments")
    env: Optional[Dict[str, str]] = Field(
        default=None,
        repr=False,
        description="Explicit environment variables for the subprocess (excluded from repr)",
    )
    cwd: Optional[str] = Field(default=None, description="Optional working directory")

    @field_validator("command", mode="before")
    @classmethod
    def _validate_command(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("command must be a non-empty string")
        return value.strip()

    @field_validator("args", mode="before")
    @classmethod
    def _validate_args(cls, value: Any) -> Tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError("args must be a list or tuple of strings")
        validated = []
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(f"args[{idx}] must be a string, got {type(item).__name__}")
            validated.append(item)
        return tuple(validated)

    @field_validator("env", mode="before")
    @classmethod
    def _validate_env(cls, value: Any) -> Optional[Dict[str, str]]:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("env must be a mapping of string keys to string values")
        validated: Dict[str, str] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"env keys must be non-empty strings, got {type(k).__name__}")
            if not isinstance(v, str):
                raise ValueError(f"env value for key '{k}' must be a string, got {type(v).__name__}")
            validated[k] = v
        return validated

    @field_validator("cwd", mode="before")
    @classmethod
    def _validate_cwd(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("cwd must be a non-empty string when provided")
        return value.strip()


class StreamableHTTPTransportConfig(BaseModel):
    """
    Configuration for connecting to an MCP server over Streamable HTTP (MCP SDK v2).

    When ``http_client`` is omitted, ``MCPClient`` creates and owns an
    ``httpx2.AsyncClient`` configured with ``headers`` and streaming-safe timeouts
    (connect/write/pool ``timeout`` and longer ``read_timeout``, defaulting to
    30.0s / 300.0s per MCP SDK v2 guidance).

    Redirect handling is governed directly by MCP SDK v2's Streamable HTTP
    transport, which follows method-preserving redirects only within the
    endpoint's own origin.

    When a caller-owned ``http_client`` is supplied, ``MCPClient`` passes it
    directly to ``streamable_http_client`` and never closes it.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    transport: Literal["streamable_http"] = "streamable_http"
    url: str = Field(..., min_length=1, description="HTTP/HTTPS URL of the MCP Streamable HTTP endpoint")
    headers: Optional[Dict[str, str]] = Field(
        default=None,
        repr=False,
        description="Optional HTTP headers for internally created httpx2.AsyncClient (excluded from repr)",
    )
    timeout: float = Field(
        default=30.0,
        gt=0,
        description="Connect/write/pool timeout in seconds for internally created httpx2.AsyncClient",
    )
    read_timeout: float = Field(
        default=300.0,
        gt=0,
        description="Read timeout in seconds for streaming HTTP responses (default 300.0s per MCP SDK v2)",
    )
    terminate_on_close: bool = True
    http_client: Optional[Any] = Field(
        default=None,
        repr=False,
        description="Optional caller-owned httpx2.AsyncClient (never closed by MCPClient)",
    )

    @field_validator("url", mode="before")
    @classmethod
    def _validate_url(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("url must be a non-empty string")
        parsed = urlparse(value.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("url must be a valid http:// or https:// URL with a host")
        return value.strip()

    @field_validator("headers", mode="before")
    @classmethod
    def _validate_headers(cls, value: Any) -> Optional[Dict[str, str]]:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("headers must be a mapping of string header names to string values")
        validated: Dict[str, str] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"header names must be non-empty strings, got {type(k).__name__}")
            if not isinstance(v, str):
                raise ValueError(f"header value for '{k}' must be a string, got {type(v).__name__}")
            validated[k] = v
        return validated

    @model_validator(mode="after")
    def _validate_http_client_conflict(self) -> "StreamableHTTPTransportConfig":
        if self.http_client is not None and self.headers is not None:
            raise ValueError(
                "Cannot specify both 'http_client' and 'headers'; "
                "configure headers directly on the caller-owned http_client instead"
            )
        return self


class MCPToolMetadata(BaseModel):
    """Normalized metadata for a single discovered MCP server tool."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, description="Original MCP tool name")
    server_name: str = Field(..., min_length=1, description="Logical name of the MCP server")
    description: str = Field(default="", description="Tool description")
    input_schema: Dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    @field_validator("name", "server_name")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Must be a non-empty string")
        return value.strip()

    @field_validator("input_schema", mode="before")
    @classmethod
    def _validate_schema(cls, value: Any) -> Dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("input_schema must be a JSON Schema mapping")
        copied = copy.deepcopy(dict(value))
        schema_type = copied.get("type")
        if schema_type is not None and schema_type != "object":
            raise ValueError(f"MCP tool input_schema must have type='object', got {schema_type!r}")
        copied.setdefault("type", "object")
        copied.setdefault("properties", {})
        return copied


class MCPToolResult(BaseModel):
    """Normalized result returned by an MCP tool invocation."""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(..., min_length=1)
    server_name: str = Field(..., min_length=1)
    text_items: Tuple[str, ...] = Field(default=())
    structured_content: Optional[Dict[str, Any]] = None
    raw_items: Tuple[Dict[str, Any], ...] = Field(default=())
    is_error: bool = False


__all__ = [
    "StdioTransportConfig",
    "StreamableHTTPTransportConfig",
    "MCPToolMetadata",
    "MCPToolResult",
]
