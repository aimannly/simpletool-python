# SimpleTool Reborn — M2 AI Provider Adapters Architecture

This document describes the M2 provider-independent AI integration layer (`simpletool.providers`). It connects four official AI provider SDKs (OpenAI, Anthropic, Google Gemini, and Ollama) to the M1 core (`ToolRegistry`, `ToolExecutor`, `ExecutionContext`) through a single normalized interface while keeping all provider SDKs strictly optional.

## 1. Module Layout & Dependency Graph

```text
simpletool/providers/
├── errors.py        (ProviderError hierarchy + secret sanitization; depends only on SimpleToolError)
├── models.py        (Pydantic v2 ChatMessage, ToolCall, ToolDefinition, ChatRequest, ChatResponse, TokenUsage)
├── base.py          (ChatProvider protocol + BaseChatProvider lazy SDK import, ownership, error mapping)
├── schemas.py       (create_tool_definitions: ToolRegistry -> defensive ToolDefinition copies)
├── dispatcher.py    (ToolCallDispatcher + ToolExecutionResult: allowlist-enforced M1 dispatch)
├── openai.py        (OpenAIProvider — official OpenAI SDK, Responses API)
├── anthropic.py     (AnthropicProvider — official Anthropic SDK, Messages API)
├── gemini.py        (GeminiProvider — official google-genai SDK, explicit FunctionDeclaration)
├── ollama.py        (OllamaProvider — official Ollama SDK, local & cloud endpoints)
└── __init__.py      (Public exports for models, protocol, dispatcher, schemas, and errors)
```

- `simpletool` does **not** import any optional provider SDK at import time.
- Importing `simpletool.providers` or any individual provider module (`simpletool.providers.openai`, etc.) never imports external SDKs; SDKs are lazily imported only when constructing a default client.

## 2. Unified Provider Interface (`ChatProvider`)

All four adapters implement `ChatProvider`:

```python
response: ChatResponse = provider.generate(request)
response: ChatResponse = await provider.agenerate(request)
```

- Synchronous and asynchronous methods are strictly separate (no implicit event loops or silent sync-to-async wrapping).
- Raw SDK response objects are never returned as the public result.

## 3. Normalized Data Models (`simpletool.providers.models`)

- **`ChatMessage`:** Frozen model with `role` (`system | user | assistant | tool`), `content`, `tool_calls` (tuple of `ToolCall`), `tool_call_id`, and `tool_name`. Validates role-specific constraints.
- **`ToolCall`:** Frozen model with `id`, `name`, and `arguments` (defensively copied dict). `parse_tool_arguments()` strictly uses `json.loads` and rejects malformed JSON or non-object payloads (never `eval`/`exec`).
- **`ToolDefinition`:** Frozen model with `name`, `description`, and defensively copied JSON Schema `parameters` (`type == "object"`).
- **`ChatRequest`:** Frozen model with `model`, `messages`, `tools`, `tool_choice` (`auto | none | required`), `temperature`, `max_output_tokens` (default `1024`), and `provider_options` (rejects credential keys such as `api_key`/`authorization`).
- **`ChatResponse` & `TokenUsage`:** Frozen normalized response (`provider`, `model`, `content`, `tool_calls`, `finish_reason`, optional `usage`). Missing usage fields remain `None` rather than fabricated values.

## 4. Provider-Specific Mappings

| Provider | Official SDK & Extra | Sync / Async API | Tool Format & History Mapping | Known Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI** (`OpenAIProvider`) | `openai>=1.66.0` (`simpletool[openai]`) | `client.responses.create` / `await async_client.responses.create` | `tools: [{"type": "function", ...}]`, `function_call` & `function_call_output` items, `instructions` from system messages. | No streaming; `tool_choice="required"` requires non-empty `tools`. |
| **Anthropic** (`AnthropicProvider`) | `anthropic>=0.40.0` (`simpletool[anthropic]`) | `client.messages.create` / `await async_client.messages.create` | Top-level `system`, `input_schema` tool defs, `tool_use` & merged `user` `tool_result` blocks, `tool_choice` (`auto`/`any`/`none`). | No automatic SDK tool runners; `max_tokens` defaults to `1024` if omitted. |
| **Google Gemini** (`GeminiProvider`) | `google-genai>=1.0.0` (`simpletool[gemini]`) | `client.models.generate_content` / `await client.aio.models.generate_content` | `FunctionDeclaration` schemas, `automatic_function_calling={"disable": True}`, `function_call` / `function_response` parts; generates internal `gemini_call_*` ID when omitted by API. | `google-genai` 3.x requires Python 3.11+ (1.x/2.x supports 3.10); tool results require `tool_name` or a matching prior assistant `tool_call_id`. |
| **Ollama** (`OllamaProvider`) | `ollama>=0.4.0` (`simpletool[ollama]`) | `client.chat` / `await async_client.chat` | OpenAI-style function tool defs, `options.temperature` & `options.num_predict`, `stream=False`; generates internal `ollama_call_*` ID when omitted. | Raises `UnsupportedProviderFeatureError` on `tool_choice="required"`; never pulls/downloads models or assumes a local daemon is running. |

## 5. Tool Schema Bridge & Dispatch Lifecycle

1. `create_tool_definitions(registry, tool_names=...)` reads `tool.info` from `ToolRegistry`, validates `name`/`description`/`input_schema`, and returns independent `deepcopy` `ToolDefinition` objects.
2. The application passes those `ToolDefinition`s in `ChatRequest.tools` and calls `provider.generate()` / `agenerate()`.
3. When `ChatResponse.tool_calls` is non-empty, the application explicitly invokes `ToolCallDispatcher.execute()` / `execute_async()` (or `execute_many()` / `execute_many_async()` sequentially) passing `allowed_tools=definitions`.
4. **Explicit Authorization:** `ToolCallDispatcher` rejects any tool call whose `name` is not in `allowed_tools` (403 `ToolCallDispatchError`) or is no longer registered in `ToolRegistry` (404 `ToolCallDispatchError`).
5. **Execution & Async Thread Safety:** Sync dispatch calls `ToolExecutor.execute()`. Async dispatch awaits `ToolExecutor.execute_async()` for `AsyncSimpleTool`, and offloads synchronous `SimpleTool` instances to a worker thread via `asyncio.to_thread()` so the event loop is never blocked. *(Note: cancelling the awaiting coroutine cannot forcibly kill a synchronous function already running inside a worker thread.)*
6. **Safe Output Serialization:** Validated Pydantic `Content` items are serialized via `model_dump(mode="json")` + `json.dumps()` (never `repr()`). Any `ErrorContent` sets `ToolExecutionResult.is_error = True`. `result.to_message()` produces the normalized `role="tool"` `ChatMessage` to append to the next turn.

## 6. Client Lifecycle & Error Normalization

- Every adapter accepts caller-injected `client=` and/or `async_client=` for testing and advanced lifecycle control.
- `close()` and `aclose()` are idempotent and close **only** internally created clients — caller-injected clients are never closed by the adapter.
- SDK/transport errors are normalized into `ProviderAuthenticationError` (401/403), `ProviderRateLimitError` (429), `ProviderConnectionError` (503), `ProviderAPIError`, `ProviderResponseError`, `ProviderConfigurationError`, `ProviderDependencyError`, or `UnsupportedProviderFeatureError`, with secret-pattern redaction and full exception cause preservation (`from exc`).
- `KeyboardInterrupt`, `SystemExit`, and `asyncio.CancelledError` are never swallowed.

## 7. Security Assumptions & Unsupported Features (M2)

- **Security:** Model outputs are treated as untrusted input; no `eval`/`exec`, no dynamic imports, no automatic tool execution inside adapters, no secret logging, and no credentials allowed in `ChatRequest.provider_options`.
- **Out of Scope in M2:** Autonomous agent loops, streaming, multimodal media inputs/outputs, MCP client/server, plugin marketplaces, provider routing/fallbacks, retries beyond SDK defaults, and persistent memory/databases.
