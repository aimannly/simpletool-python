"""
Google Gemini provider adapter built on the official google-genai SDK.
"""
import copy
import inspect
import json
from typing import Any, Dict, List, Optional
import uuid

from simpletool.providers.base import BaseChatProvider
from simpletool.providers.errors import (
    ProviderConfigurationError,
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


class GeminiProvider(BaseChatProvider):
    """
    Google Gemini provider using the official ``google-genai`` SDK.

    Uses ``client.models.generate_content(...)`` for synchronous requests and
    ``await client.aio.models.generate_content(...)`` for asynchronous requests.
    Explicitly uses FunctionDeclaration schemas and disables automatic Python
    function execution so SimpleTool retains full control via ``ToolCallDispatcher``.
    """

    provider_name = "gemini"
    sdk_package = "google-genai"
    sdk_import_name = "google.genai"
    extra_name = "gemini"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        vertexai: Optional[bool] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        http_options: Optional[Dict[str, Any]] = None,
        client: Any = None,
        async_client: Any = None,
    ) -> None:
        super().__init__(client=client, async_client=async_client)
        self._api_key = api_key
        self._vertexai = vertexai
        self._project = project
        self._location = location
        self._http_options = copy.deepcopy(http_options) if http_options is not None else None

    def _client_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        if self._vertexai is not None:
            kwargs["vertexai"] = self._vertexai
        if self._project is not None:
            kwargs["project"] = self._project
        if self._location is not None:
            kwargs["location"] = self._location
        if self._http_options is not None:
            kwargs["http_options"] = copy.deepcopy(self._http_options)
        return kwargs

    def _build_default_sync_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.Client(**self._client_kwargs())

    def _build_default_async_client(self) -> Any:
        sdk = self._import_sdk()
        return sdk.Client(**self._client_kwargs())

    def _get_async_client(self) -> Any:
        """
        Return the async-capable Gemini client without transferring ownership of caller-injected clients.

        If a caller injected a sync ``google.genai.Client`` (which also exposes ``.aio``),
        reuse it while strictly preserving ``_owns_async_client = False``.
        """
        if self._async_client is not None:
            return self._async_client
        if self._sync_client is not None:
            self._async_client = self._sync_client
            self._owns_async_client = self._owns_sync_client
            self._async_closed = False
            return self._async_client
        self._async_client = self._build_default_async_client()
        self._owns_async_client = True
        self._async_closed = False
        return self._async_client

    def close(self) -> None:
        """Idempotently close an internally owned sync Gemini client without closing caller-injected clients."""
        if self._sync_closed:
            return
        client = self._sync_client
        owns_sync = self._owns_sync_client
        self._sync_client = None
        self._owns_sync_client = False
        self._sync_closed = True
        if owns_sync and client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()

    async def aclose(self) -> None:
        """Idempotently close an internally owned async Gemini client without closing caller-injected clients."""
        if self._async_closed:
            return
        client = self._async_client
        owns_async = self._owns_async_client
        self._async_client = None
        self._owns_async_client = False
        self._async_closed = True
        if owns_async and client is not None:
            aio_obj = getattr(client, "aio", None)
            aclose_fn = getattr(aio_obj, "aclose", None) or getattr(client, "aclose", None)
            if callable(aclose_fn):
                res = aclose_fn()
                if inspect.isawaitable(res):
                    await res
            elif not self._sync_closed:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    close_fn()

    def _build_request_args(self, request: ChatRequest) -> tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        if request.tool_choice == "required" and not request.tools:
            raise UnsupportedProviderFeatureError(
                "tool_choice='required' requires at least one tool definition",
                provider=self.provider_name,
            )

        # Build a lookup map of tool_call_id -> tool_name from prior assistant messages
        call_id_to_name: Dict[str, str] = {}
        for msg in request.messages:
            if msg.role == "assistant":
                for tc in msg.tool_calls:
                    call_id_to_name[tc.id] = tc.name

        system_parts: List[str] = []
        contents: List[Dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content or ""}]})
            elif msg.role == "assistant":
                parts: List[Dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({
                        "function_call": {
                            "id": tc.id,
                            "name": tc.name,
                            "args": copy.deepcopy(tc.arguments),
                        }
                    })
                contents.append({"role": "model", "parts": parts})
            elif msg.role == "tool":
                resolved_name = msg.tool_name or (call_id_to_name.get(msg.tool_call_id or ""))
                if not resolved_name:
                    raise ProviderConfigurationError(
                        f"Gemini tool result for call_id '{msg.tool_call_id}' requires tool_name "
                        "or a matching prior assistant ToolCall",
                        provider=self.provider_name,
                    )
                raw_text = msg.content or ""
                try:
                    parsed = json.loads(raw_text)
                    response_payload: Dict[str, Any] = parsed if isinstance(parsed, dict) else {"result": parsed}
                except json.JSONDecodeError:
                    response_payload = {"result": raw_text}

                fn_response: Dict[str, Any] = {
                    "name": resolved_name,
                    "response": response_payload,
                }
                if msg.tool_call_id:
                    fn_response["id"] = msg.tool_call_id

                part = {"function_response": fn_response}
                # Group consecutive tool responses into a single role='tool' Content in deterministic order
                if contents and contents[-1].get("role") == "tool":
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "tool", "parts": [part]})

        config: Dict[str, Any] = {
            "automatic_function_calling": {"disable": True},
        }
        if system_parts:
            config["system_instruction"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            config["max_output_tokens"] = request.max_output_tokens

        if request.tools:
            config["tools"] = [
                {
                    "function_declarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": copy.deepcopy(t.parameters),
                        }
                        for t in request.tools
                    ]
                }
            ]
            mode_map = {
                "auto": "AUTO",
                "required": "ANY",
                "none": "NONE",
            }
            config["tool_config"] = {
                "function_calling_config": {
                    "mode": mode_map[request.tool_choice],
                }
            }

        for key, value in request.provider_options.items():
            if key in ("tools", "tool_config", "automatic_function_calling"):
                raise UnsupportedProviderFeatureError(
                    f"Cannot override managed Gemini config field '{key}' via provider_options",
                    provider=self.provider_name,
                )
            config[key] = copy.deepcopy(value)

        return request.model, contents, config

    def _normalize_response(self, raw_response: Any, fallback_model: str) -> ChatResponse:
        if raw_response is None:
            raise ProviderResponseError("Gemini returned an empty response", provider=self.provider_name)

        candidates = _get_attr(raw_response, "candidates")
        if candidates is not None and not isinstance(candidates, (list, tuple)):
            raise ProviderResponseError(
                f"Expected Gemini candidates to be a sequence, got {type(candidates).__name__}",
                provider=self.provider_name,
            )

        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        raw_finish_reason: Any = None

        if candidates:
            candidate = candidates[0]
            raw_finish_reason = _get_attr(candidate, "finish_reason")
            cand_content = _get_attr(candidate, "content")
            parts = _get_attr(cand_content, "parts") if cand_content is not None else ()
            for part in (parts or ()):
                text_val = _get_attr(part, "text")
                if isinstance(text_val, str) and text_val:
                    text_parts.append(text_val)
                fc = _get_attr(part, "function_call")
                if fc is not None:
                    name = _get_attr(fc, "name")
                    if not isinstance(name, str) or not name.strip():
                        raise ProviderResponseError(
                            "Gemini function_call part is missing 'name'",
                            provider=self.provider_name,
                        )
                    call_id = _get_attr(fc, "id")
                    if not isinstance(call_id, str) or not call_id.strip():
                        call_id = f"gemini_call_{uuid.uuid4().hex[:12]}"
                    raw_args = _get_attr(fc, "args")
                    parsed_args = parse_tool_arguments(raw_args, provider=self.provider_name, tool_name=name)
                    tool_calls.append(ToolCall(id=call_id, name=name, arguments=parsed_args))
        else:
            fallback_text = _get_attr(raw_response, "text")
            if isinstance(fallback_text, str) and fallback_text:
                text_parts.append(fallback_text)

        content: Optional[str] = "".join(text_parts) if text_parts else None
        finish_reason = self._map_finish_reason(raw_finish_reason, bool(tool_calls))
        usage = self._map_usage(_get_attr(raw_response, "usage_metadata"))
        model = _get_attr(raw_response, "model_version") or fallback_model

        return ChatResponse(
            provider=self.provider_name,
            model=str(model),
            content=content,
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason,
            usage=usage,
        )

    @staticmethod
    def _map_finish_reason(raw_reason: Any, has_tool_calls: bool) -> FinishReason:
        if has_tool_calls:
            return "tool_calls"
        if raw_reason is None:
            return "unknown"
        reason_str = str(getattr(raw_reason, "name", raw_reason)).upper()
        if "STOP" in reason_str:
            return "stop"
        if "MAX_TOKENS" in reason_str or "LENGTH" in reason_str:
            return "length"
        if any(tok in reason_str for tok in ("SAFETY", "RECITATION", "PROHIBITED", "BLOCKLIST", "SPII")):
            return "content_filter"
        return "unknown"

    @staticmethod
    def _map_usage(raw_usage: Any) -> Optional[TokenUsage]:
        if raw_usage is None:
            return None
        input_tokens = _get_attr(raw_usage, "prompt_token_count")
        output_tokens = _get_attr(raw_usage, "candidates_token_count")
        total_tokens = _get_attr(raw_usage, "total_token_count")
        if input_tokens is None and output_tokens is None and total_tokens is None:
            return None
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    def generate(self, request: ChatRequest) -> ChatResponse:
        model, contents, config = self._build_request_args(request)
        client = self._get_sync_client()
        try:
            raw = client.models.generate_content(model=model, contents=contents, config=config)
        except BaseException as exc:
            raise self._normalize_exception(exc) from exc
        return self._normalize_response(raw, request.model)

    async def agenerate(self, request: ChatRequest) -> ChatResponse:
        model, contents, config = self._build_request_args(request)
        client = self._get_async_client()
        try:
            raw = await client.aio.models.generate_content(model=model, contents=contents, config=config)
        except BaseException as exc:
            raise self._normalize_exception(exc) from exc
        return self._normalize_response(raw, request.model)


__all__ = ["GeminiProvider"]
