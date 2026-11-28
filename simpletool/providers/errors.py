"""
Normalized provider error hierarchy for SimpleTool.
"""
import re
from typing import Any, Optional

from simpletool.errors import SimpleToolError


_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,})\b"),
    re.compile(r"\b(AIza[0-9A-Za-z_\-]{16,})\b"),
    re.compile(r"(api[_-]?key\s*[=:]\s*)[^\s,;\"']+", re.IGNORECASE),
)


def sanitize_error_message(message: str) -> str:
    """Redact common API key / bearer token patterns from error messages."""
    sanitized = str(message)
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            sanitized = pattern.sub(lambda m: f"{m.group(1)}[REDACTED]" if len(m.group(1)) < len(m.group(0)) else "[REDACTED]", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


class ProviderError(SimpleToolError):
    """Base exception for all AI provider adapter errors."""

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        code: int = 500,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.provider = provider
        merged_details = dict(details) if details else {}
        if provider is not None:
            merged_details.setdefault("provider", provider)
        super().__init__(sanitize_error_message(message), code=code, details=merged_details)


class ProviderDependencyError(ProviderError):
    """Raised when an optional provider SDK is not installed."""

    def __init__(self, provider: str, package: str, extra: str) -> None:
        self.package = package
        self.extra = extra
        install_hint = f'pip install "simpletool[{extra}]"'
        super().__init__(
            f"Optional dependency '{package}' is required for the '{provider}' provider. "
            f"Install it with: {install_hint}",
            provider=provider,
            code=500,
            details={"package": package, "extra": extra, "install_hint": install_hint},
        )


class ProviderConfigurationError(ProviderError):
    """Raised when provider client or request configuration is invalid."""

    def __init__(self, message: str, *, provider: Optional[str] = None, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message, provider=provider, code=400, details=details)


class ProviderAuthenticationError(ProviderError):
    """Raised when provider authentication or authorization fails."""

    def __init__(self, message: str, *, provider: Optional[str] = None, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message, provider=provider, code=401, details=details)


class ProviderRateLimitError(ProviderError):
    """Raised when a provider rate limit or quota is exceeded."""

    def __init__(self, message: str, *, provider: Optional[str] = None, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message, provider=provider, code=429, details=details)


class ProviderConnectionError(ProviderError):
    """Raised when a network, timeout, or transport failure occurs."""

    def __init__(self, message: str, *, provider: Optional[str] = None, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message, provider=provider, code=503, details=details)


class ProviderAPIError(ProviderError):
    """Raised when a provider API returns an error status."""

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        status_code: Optional[int] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.status_code = status_code
        merged = dict(details) if details else {}
        if status_code is not None:
            merged["status_code"] = status_code
        super().__init__(message, provider=provider, code=status_code or 502, details=merged)


class ProviderResponseError(ProviderError):
    """Raised when a provider returns a malformed or unparseable response."""

    def __init__(self, message: str, *, provider: Optional[str] = None, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message, provider=provider, code=502, details=details)


class UnsupportedProviderFeatureError(ProviderError):
    """Raised when a normalized request uses a feature unsupported by the provider."""

    def __init__(self, message: str, *, provider: Optional[str] = None, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message, provider=provider, code=400, details=details)


class ToolCallDispatchError(SimpleToolError):
    """Raised when dispatching or serializing a model-generated tool call fails."""

    def __init__(
        self,
        message: str,
        *,
        tool_name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
        code: int = 400,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id
        merged = dict(details) if details else {}
        if tool_name is not None:
            merged.setdefault("tool_name", tool_name)
        if tool_call_id is not None:
            merged.setdefault("tool_call_id", tool_call_id)
        super().__init__(sanitize_error_message(message), code=code, details=merged)


__all__ = [
    "ProviderError",
    "ProviderDependencyError",
    "ProviderConfigurationError",
    "ProviderAuthenticationError",
    "ProviderRateLimitError",
    "ProviderConnectionError",
    "ProviderAPIError",
    "ProviderResponseError",
    "UnsupportedProviderFeatureError",
    "ToolCallDispatchError",
    "sanitize_error_message",
]
