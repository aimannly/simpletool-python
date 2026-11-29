"""
OpenAI provider adapter built on the official OpenAI Python SDK (Responses API).
"""
import copy
import json
from typing import Any, Dict, List, Optional

from simpletool.providers.base import BaseChatProvider
from simpletool.providers.errors import (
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


class OpenAIProvider(BaseChatProvider):
    """
    OpenAI chat provider using the official Responses API (``client.responses.create``).

    Supports lazy client initialization, environment-based or explicit credentials,
    caller-injected sync/async clients, and full tool-call normalization without
    executing tools inside the adapter.
    """

    provider_name = "openai"
    sdk_package = "openai"
    sdk_import_name = "openai"
    extra_name = "openai"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        organization: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        super().__init__(client=client, async_client=async_client)
        self._api_key = api_key
        self._base_url = base_url
        self._organization = organization
        self._timeout = timeout
        self._max_retries = max_retries

    def _client_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        if self._base_url is not None:
            kwargs["base_url"] = self._base_url
        if self._organization is not None:
            kwargs["organization"] = self._organization
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        if self._max_retries is not None:
            kwargs["max_retries"] = self._max_retries
        return kwargs

    def _build_default_sync_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.OpenAI(**self._client_kwargs())

    def _build_default_async_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.AsyncOpenAI(**self._client_kwargs())

    def _build_payload(self, request: ChatRequest) -> Dict[str, Any]:
        if request.tool_choice == "required" and not request.tools:
            raise UnsupportedProviderFeatureError(
                "tool_choice='required' requires at least one tool definition",
                provider=self.provider_name,
            )

        instructions_parts: List[str] = []
        input_items: List[Dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    instructions_parts.append(msg.content)
            elif msg.role == "user":
                input_items.append({"role": "user", "content": msg.content or ""})
            elif msg.role == "assistant":
                if msg.content is not None:
                    input_items.append({"role": "assistant", "content": msg.content})
                for tc in msg.tool_calls:
                    input_items.append({
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    })
            elif msg.role == "tool":
                input_items.append({
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": msg.content or "",
                })

        payload: Dict[str, Any] = {
            "model": request.model,
            "input": input_items,
        }
        if instructions_parts:
            payload["instructions"] = "\n\n".join(instructions_parts)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            payload["max_output_tokens"] = request.max_output_tokens
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": copy.deepcopy(t.parameters),
                }
                for t in request.tools
            ]
            payload["tool_choice"] = request.tool_choice

        for key, value in request.provider_options.items():
            if key in ("model", "input", "tools", "tool_choice"):
                raise UnsupportedProviderFeatureError(
                    f"Cannot override core request field '{key}' via provider_options",
                    provider=self.provider_name,
                )
            payload[key] = copy.deepcopy(value)

        return payload

    def _normalize_response(self, raw_response: Any, fallback_model: str) -> ChatResponse:
        if raw_response is None:
            raise ProviderResponseError("OpenAI returned an empty response", provider=self.provider_name)

        output = _get_attr(raw_response, "output")
        if output is not None and not isinstance(output, (list, tuple)):
            raise ProviderResponseError(
                f"Expected OpenAI response.output to be a sequence, got {type(output).__name__}",
                provider=self.provider_name,
            )

        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []

        for item in (output or ()):
            item_type = _get_attr(item, "type")
            if item_type == "message":
                content_list = _get_attr(item, "content") or ()
                for part in content_list:
                    part_type = _get_attr(part, "type")
                    if part_type in ("output_text", "text"):
                        text_val = _get_attr(part, "text")
                        if isinstance(text_val, str):
                            text_parts.append(text_val)
            elif item_type == "function_call":
                call_id = _get_attr(item, "call_id") or _get_attr(item, "id")
                name = _get_attr(item, "name")
                raw_args = _get_attr(item, "arguments")
                if not isinstance(call_id, str) or not call_id.strip():
                    raise ProviderResponseError(
                        "OpenAI function_call item is missing call_id",
                        provider=self.provider_name,
                    )
                if not isinstance(name, str) or not name.strip():
                    raise ProviderResponseError(
                        "OpenAI function_call item is missing name",
                        provider=self.provider_name,
                    )
                parsed_args = parse_tool_arguments(raw_args, provider=self.provider_name, tool_name=name)
                tool_calls.append(ToolCall(id=call_id, name=name, arguments=parsed_args))

        if not text_parts:
            fallback_text = _get_attr(raw_response, "output_text")
            if isinstance(fallback_text, str) and fallback_text:
                text_parts.append(fallback_text)

        content: Optional[str] = "".join(text_parts) if text_parts else None
        finish_reason = self._map_finish_reason(raw_response, bool(tool_calls))
        usage = self._map_usage(_get_attr(raw_response, "usage"))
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
    def _map_finish_reason(raw_response: Any, has_tool_calls: bool) -> FinishReason:
        if has_tool_calls:
            return "tool_calls"
        status = _get_attr(raw_response, "status")
        if status == "completed":
            return "stop"
        if status == "incomplete":
            details = _get_attr(raw_response, "incomplete_details")
            reason = _get_attr(details, "reason") if details is not None else None
            if reason == "max_output_tokens":
                return "length"
            if reason == "content_filter":
                return "content_filter"
            return "length"
        if status == "failed":
            return "error"
        return "unknown"

    @staticmethod
    def _map_usage(raw_usage: Any) -> Optional[TokenUsage]:
        if raw_usage is None:
            return None
        input_tokens = _get_attr(raw_usage, "input_tokens")
        output_tokens = _get_attr(raw_usage, "output_tokens")
        total_tokens = _get_attr(raw_usage, "total_tokens")
        if input_tokens is None and output_tokens is None and total_tokens is None:
            return None
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    def generate(self, request: ChatRequest) -> ChatResponse:
        payload = self._build_payload(request)
        client = self._get_sync_client()
        try:
            raw = client.responses.create(**payload)
        except BaseException as exc:
            raise self._normalize_exception(exc) from exc
        return self._normalize_response(raw, request.model)

    async def agenerate(self, request: ChatRequest) -> ChatResponse:
        payload = self._build_payload(request)
        client = self._get_async_client()
        try:
            raw = await client.responses.create(**payload)
        except BaseException as exc:
            raise self._normalize_exception(exc) from exc
        return self._normalize_response(raw, request.model)


__all__ = ["OpenAIProvider"]
