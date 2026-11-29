"""
Common ChatProvider protocol and shared base helpers for AI provider adapters.
"""
from abc import ABC, abstractmethod
import asyncio
import importlib
import inspect
from typing import Any, Optional, Protocol, runtime_checkable

from simpletool.providers.errors import (
    ProviderAPIError,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderDependencyError,
    ProviderError,
    ProviderRateLimitError,
)
from simpletool.providers.models import ChatRequest, ChatResponse


@runtime_checkable
class ChatProvider(Protocol):
    """Unified provider-independent chat generation interface."""

    provider_name: str

    def generate(self, request: ChatRequest) -> ChatResponse:
        """Execute a synchronous generation request."""
        ...

    async def agenerate(self, request: ChatRequest) -> ChatResponse:
        """Execute an asynchronous generation request."""
        ...


class BaseChatProvider(ABC):
    """
    Shared base class for official SDK provider adapters.

    Manages lazy SDK imports, client ownership tracking (never closing caller-injected
    clients), idempotent close/aclose helpers, and normalized error classification.
    """

    provider_name: str = ""
    sdk_package: str = ""
    sdk_import_name: str = ""
    extra_name: str = ""

    def __init__(
        self,
        *,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        self._sync_client: Any = client
        self._async_client: Any = async_client
        self._owns_sync_client: bool = False
        self._owns_async_client: bool = False
        self._sync_closed: bool = False
        self._async_closed: bool = False

    def _import_sdk(self) -> Any:
        """Lazily import the provider's official SDK, raising ProviderDependencyError if absent."""
        try:
            return importlib.import_module(self.sdk_import_name)
        except ImportError as exc:
            raise ProviderDependencyError(
                provider=self.provider_name,
                package=self.sdk_package,
                extra=self.extra_name,
            ) from exc

    def _build_default_sync_client(self) -> Any:
        raise NotImplementedError

    def _build_default_async_client(self) -> Any:
        raise NotImplementedError

    def _get_sync_client(self) -> Any:
        if self._sync_client is None:
            self._sync_client = self._build_default_sync_client()
            self._owns_sync_client = True
            self._sync_closed = False
        return self._sync_client

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            self._async_client = self._build_default_async_client()
            self._owns_async_client = True
            self._async_closed = False
        return self._async_client

    def close(self) -> None:
        """Idempotently close an internally owned synchronous client (never caller-injected clients)."""
        if self._sync_closed:
            return
        if self._owns_sync_client and self._sync_client is not None:
            close_fn = getattr(self._sync_client, "close", None)
            if callable(close_fn):
                close_fn()
            self._sync_client = None
            self._owns_sync_client = False
        self._sync_closed = True

    async def aclose(self) -> None:
        """Idempotently close an internally owned asynchronous client (never caller-injected clients)."""
        if self._async_closed:
            return
        if self._owns_async_client and self._async_client is not None:
            aclose_fn = getattr(self._async_client, "aclose", None) or getattr(self._async_client, "close", None)
            if callable(aclose_fn):
                res = aclose_fn()
                if inspect.isawaitable(res):
                    await res
            self._async_client = None
            self._owns_async_client = False
        self._async_closed = True

    def _normalize_exception(self, exc: BaseException) -> ProviderError:
        """
        Map SDK or transport exceptions to normalized ProviderError subclasses.

        Never swallows KeyboardInterrupt, SystemExit, or asyncio.CancelledError.
        """
        if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise exc
        if isinstance(exc, ProviderError):
            return exc

        cls_name = type(exc).__name__.lower()
        status_code: Optional[int] = getattr(exc, "status_code", None)
        if status_code is None:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
        if status_code is None and isinstance(getattr(exc, "code", None), int):
            status_code = getattr(exc, "code")

        msg = str(exc) or type(exc).__name__

        if status_code in (401, 403) or "authentication" in cls_name or "permission" in cls_name or "unauthorized" in cls_name:
            return ProviderAuthenticationError(
                f"{self.provider_name} authentication failed: {msg}",
                provider=self.provider_name,
                details={"status_code": status_code} if status_code is not None else None,
            )
        if status_code == 429 or "ratelimit" in cls_name or "rate_limit" in cls_name or "resourceexhausted" in cls_name:
            return ProviderRateLimitError(
                f"{self.provider_name} rate limit exceeded: {msg}",
                provider=self.provider_name,
                details={"status_code": status_code} if status_code is not None else None,
            )
        if (
            "connection" in cls_name
            or "timeout" in cls_name
            or "connecterror" in cls_name
            or isinstance(exc, (ConnectionError, TimeoutError, OSError))
        ):
            return ProviderConnectionError(
                f"{self.provider_name} connection error: {msg}",
                provider=self.provider_name,
            )
        return ProviderAPIError(
            f"{self.provider_name} API error: {msg}",
            provider=self.provider_name,
            status_code=status_code,
        )

    @abstractmethod
    def generate(self, request: ChatRequest) -> ChatResponse:
        raise NotImplementedError

    @abstractmethod
    async def agenerate(self, request: ChatRequest) -> ChatResponse:
        raise NotImplementedError


__all__ = [
    "ChatProvider",
    "BaseChatProvider",
]
