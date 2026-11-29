"""
Anthropic provider adapter built on the official Anthropic Python SDK (Messages API).
"""
import copy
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


class AnthropicProvider(BaseChatProvider):
    """
    Anthropic chat provider using the official Messages API (``client.messages.create``).

    Does not use automatic tool runners; returns normalized ToolCall objects for explicit
    dispatch via ``ToolCallDispatcher``.
    """

    provider_name = "anthropic"
    sdk_package = "anthropic"
    sdk_import_name = "anthropic"
    extra_name = "anthropic"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        super().__init__(client=client, async_client=async_client)
        self._api_key = api_key
        self._base_url = base_url
        self._timeout = timeout
        self._max_retries = max_retries

    def _client_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        if self._base_url is not None:
            kwargs["base_url"] = self._base_url
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        if self._max_retries is not None:
            kwargs["max_retries"] = self._max_retries
        return kwargs

    def _build_default_sync_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.Anthropic(**self._client_kwargs())

    def _build_default_async_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.AsyncAnthropic(**self._client_kwargs())

    def _build_payload(self, request: ChatRequest) -> Dict[str, Any]:
        if request.tool_choice == "required" and not request.tools:
            raise UnsupportedProviderFeatureError(
                "tool_choice='required' requires at least one tool definition",
                provider=self.provider_name,
            )

        system_parts: List[str] = []
        messages: List[Dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "user":
                messages.append({"role": "user", "content": msg.content or ""})
            elif msg.role == "assistant":
                blocks: List[Dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": copy.deepcopy(tc.arguments),
                    })
                messages.append({"role": "assistant", "content": blocks})
            elif msg.role == "tool":
                result_block: Dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content or "",
                }
                if msg.is_error:
                    result_block["is_error"] = True
                # Merge consecutive tool_result blocks into one user turn per Anthropic Messages API rules
                if (
                    messages
                    and messages[-1]["role"] == "user"
                    and isinstance(messages[-1]["content"], list)
                    and messages[-1]["content"]
                    and messages[-1]["content"][0].get("type") == "tool_result"
                ):
                    messages[-1]["content"].append(result_block)
                else:
                    messages.append({"role": "user", "content": [result_block]})

        payload: Dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens or 1024,
            "messages": messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": copy.deepcopy(t.parameters),
                }
                for t in request.tools
            ]
            choice_map = {
                "auto": {"type": "auto"},
                "required": {"type": "any"},
                "none": {"type": "none"},
            }
            payload["tool_choice"] = choice_map[request.tool_choice]

        for key, value in request.provider_options.items():
            if key in ("model", "messages", "tools", "tool_choice"):
                raise UnsupportedProviderFeatureError(
                    f"Cannot override core request field '{key}' via provider_options",
                    provider=self.provider_name,
                )
            payload[key] = copy.deepcopy(value)

        return payload

    def _normalize_response(self, raw_response: Any, fallback_model: str) -> ChatResponse:
        if raw_response is None:
            raise ProviderResponseError("Anthropic returned an empty response", provider=self.provider_name)

        content_blocks = _get_attr(raw_response, "content")
        if content_blocks is None or not isinstance(content_blocks, (list, tuple)):
            raise ProviderResponseError(
                "Anthropic response is missing a valid 'content' block list",
                provider=self.provider_name,
            )

        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []

        for block in content_blocks:
            block_type = _get_attr(block, "type")
            if block_type == "text":
                text_val = _get_attr(block, "text")
                if isinstance(text_val, str):
                    text_parts.append(text_val)
            elif block_type == "tool_use":
                call_id = _get_attr(block, "id")
                name = _get_attr(block, "name")
                raw_input = _get_attr(block, "input")
                if not isinstance(call_id, str) or not call_id.strip():
                    raise ProviderResponseError(
                        "Anthropic tool_use block is missing 'id'",
                        provider=self.provider_name,
                    )
                if not isinstance(name, str) or not name.strip():
                    raise ProviderResponseError(
                        "Anthropic tool_use block is missing 'name'",
                        provider=self.provider_name,
                    )
                parsed_args = parse_tool_arguments(raw_input, provider=self.provider_name, tool_name=name)
                tool_calls.append(ToolCall(id=call_id, name=name, arguments=parsed_args))

        content: Optional[str] = "".join(text_parts) if text_parts else None
        finish_reason = self._map_finish_reason(_get_attr(raw_response, "stop_reason"), bool(tool_calls))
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
    def _map_finish_reason(stop_reason: Any, has_tool_calls: bool) -> FinishReason:
        if stop_reason == "tool_use" or has_tool_calls:
            return "tool_calls"
        if stop_reason in ("end_turn", "stop_sequence"):
            return "stop"
        if stop_reason == "max_tokens":
            return "length"
        if stop_reason == "refusal":
            return "content_filter"
        return "unknown"

    @staticmethod
    def _map_usage(raw_usage: Any) -> Optional[TokenUsage]:
        if raw_usage is None:
            return None
        input_tokens = _get_attr(raw_usage, "input_tokens")
        output_tokens = _get_attr(raw_usage, "output_tokens")
        if input_tokens is None and output_tokens is None:
            return None
        total = (input_tokens + output_tokens) if (isinstance(input_tokens, int) and isinstance(output_tokens, int)) else None
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
        )

    def generate(self, request: ChatRequest) -> ChatResponse:
        payload = self._build_payload(request)
        client = self._get_sync_client()
        try:
            raw = client.messages.create(**payload)
        except BaseException as exc:
            raise self._normalize_exception(exc) from exc
        return self._normalize_response(raw, request.model)

    async def agenerate(self, request: ChatRequest) -> ChatResponse:
        payload = self._build_payload(request)
        client = self._get_async_client()
        try:
            raw = await client.messages.create(**payload)
        except BaseException as exc:
            raise self._normalize_exception(exc) from exc
        return self._normalize_response(raw, request.model)


__all__ = ["AnthropicProvider"]
