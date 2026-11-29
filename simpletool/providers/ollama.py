"""
Ollama provider adapter built on the official Ollama Python SDK.
"""
import copy
from typing import Any, Dict, List, Optional
import uuid

from simpletool.providers.base import BaseChatProvider
from simpletool.providers.errors import (
    ProviderAPIError,
    ProviderResponseError,
    UnsupportedProviderFeatureError,
)
from simpletool.providers.models import (
    ChatRequest,
    ChatResponse,
    FinishReason,
    TokenUsage,
    ToolCall,
    parse_tool_arguments,
)


def _get_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OllamaProvider(BaseChatProvider):
    """
    Ollama chat provider using the official ``ollama`` Python SDK (``Client`` / ``AsyncClient``).

    Supports local Ollama servers and configured Ollama cloud endpoints. Never pulls,
    deletes, or installs models as a side effect, and never assumes a local server is running.
    """

    provider_name = "ollama"
    sdk_package = "ollama"
    sdk_import_name = "ollama"
    extra_name = "ollama"

    def __init__(
        self,
        *,
        host: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        super().__init__(client=client, async_client=async_client)
        self._host = host
        self._headers = dict(headers) if headers is not None else None
        self._timeout = timeout

    def _client_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self._host is not None:
            kwargs["host"] = self._host
        if self._headers is not None:
            kwargs["headers"] = dict(self._headers)
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        return kwargs

    def _build_default_sync_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.Client(**self._client_kwargs())

    def _build_default_async_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.AsyncClient(**self._client_kwargs())

    def _build_payload(self, request: ChatRequest) -> Dict[str, Any]:
        if request.tool_choice == "required":
            raise UnsupportedProviderFeatureError(
                "Ollama chat API does not support tool_choice='required'",
                provider=self.provider_name,
            )

        messages: List[Dict[str, Any]] = []
        for msg in request.messages:
            if msg.role in ("system", "user"):
                messages.append({"role": msg.role, "content": msg.content or ""})
            elif msg.role == "assistant":
                entry: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "function": {
                                "name": tc.name,
                                "arguments": copy.deepcopy(tc.arguments),
                            }
                        }
                        for tc in msg.tool_calls
                    ]
                messages.append(entry)
            elif msg.role == "tool":
                tool_entry: Dict[str, Any] = {"role": "tool", "content": msg.content or ""}
                if msg.tool_name:
                    tool_entry["tool_name"] = msg.tool_name
                messages.append(tool_entry)

        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "stream": False,
        }

        if request.tools and request.tool_choice != "none":
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": copy.deepcopy(t.parameters),
                    },
                }
                for t in request.tools
            ]

        options: Dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            options["num_predict"] = request.max_output_tokens

        for key, value in request.provider_options.items():
            if key in ("model", "messages", "tools", "stream"):
                raise UnsupportedProviderFeatureError(
                    f"Cannot override core request field '{key}' via provider_options",
                    provider=self.provider_name,
                )
            if key == "options" and isinstance(value, dict):
                options.update(copy.deepcopy(value))
            else:
                payload[key] = copy.deepcopy(value)

        if options:
            payload["options"] = options

        return payload

    def _normalize_ollama_exception(self, exc: BaseException) -> Exception:
        normalized = self._normalize_exception(exc)
        status_code = getattr(exc, "status_code", None)
        if status_code == 404 or "not found" in str(exc).lower():
            return ProviderAPIError(
                f"Ollama model or endpoint not found: {exc}",
                provider=self.provider_name,
                status_code=404,
            )
        return normalized

    def _normalize_response(self, raw_response: Any, fallback_model: str) -> ChatResponse:
        if raw_response is None:
            raise ProviderResponseError("Ollama returned an empty response", provider=self.provider_name)

        message = _get_attr(raw_response, "message")
        if message is None:
            raise ProviderResponseError(
                "Ollama response is missing 'message'",
                provider=self.provider_name,
            )

        raw_content = _get_attr(message, "content")
        raw_tool_calls = _get_attr(message, "tool_calls") or ()
        if not isinstance(raw_tool_calls, (list, tuple)):
            raise ProviderResponseError(
                f"Expected Ollama message.tool_calls to be a sequence, got {type(raw_tool_calls).__name__}",
                provider=self.provider_name,
            )

        tool_calls: List[ToolCall] = []
        for tc in raw_tool_calls:
            fn = _get_attr(tc, "function")
            if fn is None:
                raise ProviderResponseError(
                    "Ollama tool_call entry is missing 'function'",
                    provider=self.provider_name,
                )
            name = _get_attr(fn, "name")
            if not isinstance(name, str) or not name.strip():
                raise ProviderResponseError(
                    "Ollama tool_call.function is missing 'name'",
                    provider=self.provider_name,
                )
            call_id = _get_attr(tc, "id")
            if not isinstance(call_id, str) or not call_id.strip():
                call_id = f"ollama_call_{uuid.uuid4().hex[:12]}"
            raw_args = _get_attr(fn, "arguments")
            parsed_args = parse_tool_arguments(raw_args, provider=self.provider_name, tool_name=name)
            tool_calls.append(ToolCall(id=call_id, name=name, arguments=parsed_args))

        content: Optional[str]
        if isinstance(raw_content, str) and raw_content != "":
            content = raw_content
        elif tool_calls:
            content = None
        else:
            content = raw_content if isinstance(raw_content, str) else None

        finish_reason = self._map_finish_reason(_get_attr(raw_response, "done_reason"), bool(tool_calls))
        usage = self._map_usage(raw_response)
        model = _get_attr(raw_response, "model") or fallback_model

        return ChatResponse(
            provider=self.provider_name,
            model=str(model),
            content=content,
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason,
            usage=usage,
        )

    @staticmethod
    def _map_finish_reason(done_reason: Any, has_tool_calls: bool) -> FinishReason:
        if has_tool_calls:
            return "tool_calls"
        if done_reason == "stop":
            return "stop"
        if done_reason == "length":
            return "length"
        return "unknown"

    @staticmethod
    def _map_usage(raw_response: Any) -> Optional[TokenUsage]:
        prompt_count = _get_attr(raw_response, "prompt_eval_count")
        eval_count = _get_attr(raw_response, "eval_count")
        if prompt_count is None and eval_count is None:
            return None
        total = (prompt_count + eval_count) if (isinstance(prompt_count, int) and isinstance(eval_count, int)) else None
        return TokenUsage(
            input_tokens=prompt_count,
            output_tokens=eval_count,
            total_tokens=total,
        )

    def generate(self, request: ChatRequest) -> ChatResponse:
        payload = self._build_payload(request)
        client = self._get_sync_client()
        try:
            raw = client.chat(**payload)
        except BaseException as exc:
            raise self._normalize_ollama_exception(exc) from exc
        return self._normalize_response(raw, request.model)

    async def agenerate(self, request: ChatRequest) -> ChatResponse:
        payload = self._build_payload(request)
        client = self._get_async_client()
        try:
            raw = await client.chat(**payload)
        except BaseException as exc:
            raise self._normalize_ollama_exception(exc) from exc
        return self._normalize_response(raw, request.model)


__all__ = ["OllamaProvider"]
