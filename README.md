# SimpleTool Python

SimpleTool is a lightweight, provider-independent Python framework for defining, registering, executing, and integrating type-safe synchronous and asynchronous tools across AI providers (OpenAI, Anthropic, Google Gemini, and Ollama) with Pydantic v2 input/output validation, JSON Schema generation, execution context propagation, and deterministic resource lifecycle management.

## Requirements

- **Python:** 3.10, 3.11, 3.12, or 3.13 (`python_requires >= 3.10`)
- **Base runtime dependencies:**
  - `pydantic >= 2.10.4`
  - `psutil >= 5.9.0`
  - `typing-extensions`
- **Optional provider SDK extras** (none are required for base installation):
  - `openai`: `openai >= 1.66.0`
  - `anthropic`: `anthropic >= 0.40.0`
  - `gemini`: `google-genai >= 1.0.0` *(note: `google-genai` 3.x requires Python 3.11+; 1.x/2.x supports Python 3.10)*
  - `ollama`: `ollama >= 0.4.0`
  - `all-providers`: installs all four provider SDKs

## Installation

Install the base package (no provider SDKs installed):

```bash
pip install .
```

Install with one or more optional provider extras:

```bash
pip install ".[openai]"
pip install ".[anthropic]"
pip install ".[gemini]"
pip install ".[ollama]"
pip install ".[all-providers]"
```

For development and running tests:

```bash
pip install -e . -r requirements-dev.txt
```

## Core Concepts

- **Tool Base Classes:**
  - `SimpleTool` (`from simpletool import SimpleTool`) for synchronous tools.
  - `AsyncSimpleTool` (`from simpletool import AsyncSimpleTool`, or `from simpletool.asyncio import SimpleTool`) for asynchronous tools with configurable timeouts (`timeout` keyword argument, default `60` seconds).
- **Input Models:** Subclass `SimpleInputModel` (`from simpletool import SimpleInputModel`) using Pydantic v2 fields and `Field(description=...)`.
- **Content Types (`simpletool.types`):**
  - `TextContent(text=...)` (`type="text"`)
  - `ImageContent(image=<base64>, mime_type=..., description=...)` (`type="image"`)
  - `FileContent(file=<base64>, file_name=..., mime_type=..., description=...)` (`type="file"`)
  - `ResourceContent(uri=..., name=..., description=..., mime_type=...)` (`type="resource"`)
  - `BoolContent(bool=..., description=...)` (`type="bool"`; legacy `type="blob"` is deprecated)
  - `ErrorContent(code=..., error=..., data=...)` (`type="error"`)
- **Core Architecture (Optional M1 Components):**
  - `ToolRegistry`: Thread-safe registry for storing and looking up `SimpleTool` and `AsyncSimpleTool` instances by name.
  - `ToolExecutor`: Centralized synchronous (`execute`) and asynchronous (`execute_async`) runner that enforces sync/async boundaries and binds `ExecutionContext`.
  - `ExecutionContext` & `get_current_execution_context()`: Immutable per-execution metadata (`execution_id`, `tool_name`, UTC `started_at`, read-only `metadata`, `parent_execution_id`) propagated safely via `contextvars.ContextVar`.
  - `ToolLifecycle` & `LifecycleState`: Explicit deterministic state-machine coordinator (`NEW`, `STARTING`, `ACTIVE`, `STOPPING`, `CLOSED`, `FAILED`) around tool context managers.
- **AI Provider Adapters (Optional M2 Components — `simpletool.providers`):**
  - `ChatProvider` unified interface (`generate()` / `agenerate()`).
  - Normalized models: `ChatRequest`, `ChatMessage`, `ChatResponse`, `ToolCall`, `ToolDefinition`, `TokenUsage`.
  - `ToolCallDispatcher` & `ToolExecutionResult`: Explicit, allowlist-enforced bridge from model-generated `ToolCall`s to `ToolRegistry` and `ToolExecutor`.
  - Official SDK adapters: `OpenAIProvider`, `AnthropicProvider`, `GeminiProvider`, `OllamaProvider`.

Direct tool invocation (`tool(arguments)` and `await async_tool(arguments)`) continues to work without requiring `ToolRegistry`, `ToolExecutor`, `ToolLifecycle`, or any provider adapter.

## Basic Synchronous Usage

```python
from typing import Sequence
from pydantic import Field
from simpletool import SimpleInputModel, SimpleTool, TextContent


class GreetInput(SimpleInputModel):
    name: str = Field(description="Name of the person to greet")


class GreetTool(SimpleTool):
    name = "greeting_tool"
    description = "Returns a greeting for the given name"
    input_model = GreetInput

    def run(self, arguments: GreetInput) -> Sequence[TextContent]:
        return [TextContent(text=f"Hello, {arguments.name}!")]


tool = GreetTool()
result = tool({"name": "World"})
print(result[0].text)  # Hello, World!
```

You can also create a tool dynamically without subclassing via `SimpleTool.create(...)`:

```python
from typing import Sequence
from pydantic import Field
from simpletool import SimpleInputModel, SimpleTool, TextContent


class DynamicGreetInput(SimpleInputModel):
    name: str = Field(description="Name of the person to greet")


def greet_fn(arguments: DynamicGreetInput) -> Sequence[TextContent]:
    return [TextContent(text=f"Hello, {arguments.name}!")]


dynamic_tool = SimpleTool.create(
    name="dynamic_greeting_tool",
    description="Returns a greeting for the given name",
    input_model=DynamicGreetInput,
    run_fn=greet_fn,
)
print(dynamic_tool({"name": "World"})[0].text)
```

## Basic Asynchronous Usage

```python
import asyncio
from typing import Sequence
from pydantic import Field
from simpletool import AsyncSimpleTool, SimpleInputModel, TextContent


class AsyncGreetInput(SimpleInputModel):
    name: str = Field(description="Name of the person to greet")


class AsyncGreetTool(AsyncSimpleTool):
    name = "async_greeting_tool"
    description = "Asynchronously returns a greeting"
    input_model = AsyncGreetInput

    async def run(self, arguments: AsyncGreetInput) -> Sequence[TextContent]:
        await asyncio.sleep(0.01)
        return [TextContent(text=f"Hello, {arguments.name}!")]


async def main() -> None:
    async with AsyncGreetTool(timeout=10.0) as tool:
        result = await tool({"name": "World"})
        print(result[0].text)


asyncio.run(main())
```

## Core Architecture Integration (M1)

### Synchronous Integration Example

```python
from typing import Sequence
from pydantic import Field
from simpletool import (
    SimpleInputModel,
    SimpleTool,
    TextContent,
    ToolExecutor,
    ToolLifecycle,
    ToolRegistry,
    get_current_execution_context,
)


class EchoInput(SimpleInputModel):
    message: str = Field(description="Message to echo")


class EchoTool(SimpleTool):
    name = "echo_tool"
    description = "Echoes a message with its execution ID"
    input_model = EchoInput

    def run(self, arguments: EchoInput) -> Sequence[TextContent]:
        ctx = get_current_execution_context()
        exec_id = ctx.execution_id if ctx is not None else "none"
        return [TextContent(text=f"[{exec_id}] {arguments.message}")]


echo_tool = EchoTool()
registry = ToolRegistry()
registry.register(echo_tool)
executor = ToolExecutor(registry)

lifecycle = ToolLifecycle(echo_tool)
with lifecycle:
    result = executor.execute(
        "echo_tool",
        {"message": "Hello"},
        metadata={"request_id": "req-001"},
    )
    print(result[0].text)

print(lifecycle.state)  # LifecycleState.CLOSED
```

### Asynchronous Integration Example

```python
import asyncio
from typing import Sequence
from pydantic import Field
from simpletool import (
    AsyncSimpleTool,
    SimpleInputModel,
    TextContent,
    ToolExecutor,
    ToolLifecycle,
    ToolRegistry,
    get_current_execution_context,
)


class AsyncEchoInput(SimpleInputModel):
    message: str = Field(description="Message to echo")


class AsyncEchoTool(AsyncSimpleTool):
    name = "async_echo_tool"
    description = "Asynchronously echoes a message with its execution ID"
    input_model = AsyncEchoInput

    async def run(self, arguments: AsyncEchoInput) -> Sequence[TextContent]:
        await asyncio.sleep(0.01)
        ctx = get_current_execution_context()
        exec_id = ctx.execution_id if ctx is not None else "none"
        return [TextContent(text=f"[{exec_id}] {arguments.message}")]


async def main() -> None:
    async_echo_tool = AsyncEchoTool(timeout=10.0)
    registry = ToolRegistry()
    registry.register(async_echo_tool)
    executor = ToolExecutor(registry)

    lifecycle = ToolLifecycle(async_echo_tool)
    async with lifecycle:
        result = await executor.execute_async(
            "async_echo_tool",
            {"message": "Hello Async"},
            metadata={"request_id": "req-002"},
        )
        print(result[0].text)

    print(lifecycle.state)  # LifecycleState.CLOSED


asyncio.run(main())
```

See [docs/architecture/m1-core-architecture.md](./docs/architecture/m1-core-architecture.md) for the full M1 architecture specification and lifecycle state machine.

## Input and Output Validation

- **Input validation:** Calling `tool(arguments)` or `executor.execute(...)` validates `arguments` against `input_model` using Pydantic v2 (`model_validate`). Invalid arguments return `[ErrorContent(code=400, ...)]`.
- **Output validation:** Every `SimpleTool` and `AsyncSimpleTool` subclass automatically enforces output validation on `run()` (returning a `list` or `tuple` of valid `Content` subclasses).
  - Calling `tool.run(...)` directly raises `simpletool.errors.ValidationError` on invalid output.
  - Calling `tool(...)` (`__call__`) catches output validation errors and returns `[ErrorContent(code=500, ...)]`.

## JSON Schema Generation

- `tool.input_schema` is automatically generated from `input_model.model_json_schema()`. It removes auto-generated `title` entries while preserving field `description` metadata.
- `tool.output_schema` is automatically generated from the return type annotation of `run()`.
- `tool.info` returns a dictionary with `name`, `description`, `input_schema`, and `output_schema`.
- To strip both titles and descriptions explicitly, pass `NoTitleDescriptionJsonSchema`:

```python
from pydantic import Field
from simpletool import SimpleInputModel
from simpletool.schema import NoTitleDescriptionJsonSchema


class SchemaDemoInput(SimpleInputModel):
    query: str = Field(description="Search query")


compact_schema = SchemaDemoInput.model_json_schema(schema_generator=NoTitleDescriptionJsonSchema)
```

## Error Handling and Cancellation

- **Framework exceptions (`simpletool.errors`):**
  - `SimpleToolError(message, code=500, details=None)`
  - `ValidationError(field, reason)` (`code=400`)
  - `ToolNotFoundError(tool_name)` (`code=404`)
  - `DuplicateToolError(tool_name)` (`code=409`)
  - `ToolLifecycleError(message, state=None)` (`code=409`)
- **Structured `__call__` / `ToolExecutor` error responses:**
  - `code=400` (`ErrorContent`): Input validation failure.
  - `code=408` (`ErrorContent`): Async tool execution timeout (`AsyncSimpleTool`).
  - `code=500` (`ErrorContent`): Output validation failure or unhandled runtime exception inside `run()`.
- **Async cancellation:** `asyncio.CancelledError` is never swallowed; it propagates cleanly while registered resources are closed in LIFO order.

## Environment Variable Handling

Use `tool.get_env(...)` with explicit filtering (`prefix`, `allowed_keys`, or `include_os_environ=False`) to avoid exposing unrelated process environment variables:

```python
from typing import Sequence
from pydantic import Field
from simpletool import SimpleInputModel, SimpleTool, TextContent


class EnvInput(SimpleInputModel):
    key: str = Field(description="Logical key")


class EnvTool(SimpleTool):
    name = "env_tool"
    description = "Demonstrates safe environment variable filtering"
    input_model = EnvInput

    def run(self, arguments: EnvInput) -> Sequence[TextContent]:
        scoped = self.get_env(arguments, prefix="MYAPP_")
        isolated = self.get_env({"env": {"LOCAL_FLAG": "1"}}, include_os_environ=False)
        return [TextContent(text=f"scoped={len(scoped)}, isolated={len(isolated)}")]
```

Calling `get_env()` without `prefix`, `allowed_keys`, or an explicit `include_os_environ` flag emits a `DeprecationWarning`.

## AI Provider Adapters (M2)

### Import Paths

```python
from simpletool.providers import (
    ChatMessage,
    ChatProvider,
    ChatRequest,
    ChatResponse,
    ToolCall,
    ToolCallDispatcher,
    ToolDefinition,
)
from simpletool.providers.openai import OpenAIProvider
from simpletool.providers.anthropic import AnthropicProvider
from simpletool.providers.gemini import GeminiProvider
from simpletool.providers.ollama import OllamaProvider
```

### Synchronous Provider + Tool Dispatch Example (OpenAI / Anthropic)

Credentials are read from standard official SDK environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) or passed explicitly when constructing the provider:

```python
from typing import Sequence
from pydantic import Field
from simpletool import SimpleInputModel, SimpleTool, TextContent, ToolExecutor, ToolRegistry
from simpletool.providers import ChatMessage, ChatRequest, ToolCallDispatcher
from simpletool.providers.openai import OpenAIProvider
# Switch providers without changing application logic:
# from simpletool.providers.anthropic import AnthropicProvider


class WeatherInput(SimpleInputModel):
    city: str = Field(description="City name")


class WeatherTool(SimpleTool):
    name = "get_weather"
    description = "Returns a weather summary for a city"
    input_model = WeatherInput

    def run(self, arguments: WeatherInput) -> Sequence[TextContent]:
        return [TextContent(text=f"Sunny, 24C in {arguments.city}")]


def run_sync_example() -> None:
    registry = ToolRegistry()
    registry.register(WeatherTool())
    executor = ToolExecutor(registry)
    dispatcher = ToolCallDispatcher(registry=registry, executor=executor)
    definitions = dispatcher.get_tool_definitions()

    provider = OpenAIProvider()  # uses OPENAI_API_KEY from environment
    try:
        messages = [ChatMessage(role="user", content="What is the weather in Jakarta?")]
        response = provider.generate(
            ChatRequest(model="gpt-4.1-mini", messages=messages, tools=definitions)
        )
        if response.tool_calls:
            messages.append(
                ChatMessage(role="assistant", content=response.content, tool_calls=response.tool_calls)
            )
            for call in response.tool_calls:
                exec_result = dispatcher.execute(call, allowed_tools=definitions)
                messages.append(exec_result.to_message())
            final_response = provider.generate(
                ChatRequest(model="gpt-4.1-mini", messages=messages, tools=definitions)
            )
            print(final_response.content)
    finally:
        provider.close()
```

### Asynchronous Provider + Tool Dispatch Example (Gemini / Anthropic)

```python
import asyncio
from typing import Sequence
from pydantic import Field
from simpletool import AsyncSimpleTool, SimpleInputModel, TextContent, ToolExecutor, ToolRegistry
from simpletool.providers import ChatMessage, ChatRequest, ToolCallDispatcher
from simpletool.providers.gemini import GeminiProvider


class LookupInput(SimpleInputModel):
    key: str = Field(description="Lookup key")


class AsyncLookupTool(AsyncSimpleTool):
    name = "lookup_value"
    description = "Asynchronously looks up a value by key"
    input_model = LookupInput

    async def run(self, arguments: LookupInput) -> Sequence[TextContent]:
        await asyncio.sleep(0.01)
        return [TextContent(text=f"value_for_{arguments.key}")]


async def main() -> None:
    registry = ToolRegistry()
    registry.register(AsyncLookupTool())
    executor = ToolExecutor(registry)
    dispatcher = ToolCallDispatcher(registry=registry, executor=executor)
    definitions = dispatcher.get_tool_definitions()

    provider = GeminiProvider()  # uses GEMINI_API_KEY from environment
    try:
        messages = [ChatMessage(role="user", content="Look up key alpha")]
        response = await provider.agenerate(
            ChatRequest(model="gemini-2.5-flash", messages=messages, tools=definitions)
        )
        if response.tool_calls:
            messages.append(
                ChatMessage(role="assistant", content=response.content, tool_calls=response.tool_calls)
            )
            results = await dispatcher.execute_many_async(response.tool_calls, allowed_tools=definitions)
            messages.extend(r.to_message() for r in results)
            final_response = await provider.agenerate(
                ChatRequest(model="gemini-2.5-flash", messages=messages, tools=definitions)
            )
            print(final_response.content)
    finally:
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
```

### Local Ollama Usage Example

Start your local Ollama server and ensure your chosen model is already pulled locally (SimpleTool never pulls or downloads models automatically):

```python
from simpletool.providers import ChatMessage, ChatRequest
from simpletool.providers.ollama import OllamaProvider


def run_ollama_example() -> None:
    provider = OllamaProvider(host="http://localhost:11434")
    try:
        response = provider.generate(
            ChatRequest(
                model="llama3.2",
                messages=[ChatMessage(role="user", content="Hello!")],
            )
        )
        print(response.content)
    finally:
        provider.close()
```

### Security, Optional Dependencies & Provider Limitations

- **Optional SDK errors:** Calling a provider without its optional SDK installed raises `ProviderDependencyError` with the exact `pip install "simpletool[<extra>]"` command.
- **Explicit tool authorization:** `ToolCallDispatcher` treats model output as untrusted and rejects any tool call not present in both `allowed_tools` and `ToolRegistry`. Tool arguments are parsed strictly via `json.loads` (never `eval`/`exec`).
- **Error propagation:** `ToolExecutionResult.is_error` is preserved on `ChatMessage(role="tool", is_error=...)` and mapped to `is_error=True` on Anthropic `tool_result` blocks.
- **Async thread safety:** When `ToolCallDispatcher.execute_async()` receives a synchronous `SimpleTool`, it offloads execution via `asyncio.to_thread()` so the event loop is not blocked.
- **Provider limitations:** `OllamaProvider` raises `UnsupportedProviderFeatureError` for `tool_choice="required"`. `GeminiProvider` explicitly disables SDK automatic function calling, preserves `function_call.id` / `function_response.id` with `role="tool"`, and requires `tool_name` (or a matching prior assistant `ToolCall`) on `role="tool"` messages.

See [docs/architecture/m2-provider-adapters.md](./docs/architecture/m2-provider-adapters.md) for the complete M2 architecture specification.

## MCP Client Integration (M3)

SimpleTool provides optional Model Context Protocol (MCP) client integration in `simpletool.mcp` targeting **MCP Python SDK v2 (`mcp>=2.0.0,<3`)**. External MCP server tools can be discovered across all pagination pages, converted into `AsyncSimpleTool` instances via `convert_mcp_tool()`, registered into `ToolRegistry` via `register_mcp_tools()`, and executed through `ToolExecutor` with `ExecutionContext`.

### Optional Installation

The official `mcp` Python SDK (`mcp>=2.0.0,<3`) is strictly optional and lazily imported. Core SimpleTool and all M1/M2 features continue to work without installing `mcp`:

```bash
pip install "simpletool[mcp]"
```

Or from a local checkout:

```bash
pip install ".[mcp]"
```

### Protocol Negotiation, Pagination & Execution (Stdio & Streamable HTTP)

`MCPClient` defaults to `protocol_mode="auto"`, delegating protocol negotiation and transport/session lifecycle directly to MCP SDK v2's public `mcp.Client(..., mode="auto")` (modern `2026-07-28` `server/discover` with single `-32022` mutual-modern retry, SDK-native legacy `initialize` fallback for legacy peers, and fail-closed errors on disjoint modern-only peers or transport failures). Pass `protocol_mode="legacy"` to force the pre-2026 handshake (`mcp.Client(..., mode="legacy")`). Caller-injected `session` objects that are already negotiated are borrowed without re-negotiating and are never closed by `MCPClient`. `list_tools()` automatically follows `next_cursor` pagination until all pages are collected.

```python
from simpletool import ToolExecutor, ToolRegistry
from simpletool.mcp import (
    MCPClient,
    MCPConfigurationError,
    MCPConnectionError,
    MCPDependencyError,
    MCPError,
    MCPSessionError,
    MCPToolConversionError,
    MCPToolError,
    MCPToolMetadata,
    MCPToolResult,
    ProtocolMode,
    StdioTransportConfig,
    StreamableHTTPTransportConfig,
    convert_mcp_tool,
    register_mcp_tools,
    resolve_registered_tool_name,
    unregister_mcp_tools,
)


async def run_stdio_mcp_example() -> None:
    registry = ToolRegistry()
    executor = ToolExecutor(registry)

    transport = StdioTransportConfig(
        command="python",
        args=["-m", "my_mcp_server"],
    )

    async with MCPClient("local_fs", transport=transport) as client:
        registered = await register_mcp_tools(client, registry, namespace_tools=True)
        if registered:
            result = await executor.execute_async(
                registered[0],
                {},
                metadata={"trace_id": "mcp-demo-1"},
            )
            print(result)

    # Safely removes only framework-generated MCP adapter tools owned by "local_fs"
    unregister_mcp_tools(registry, server_name="local_fs")


async def run_http_mcp_example() -> None:
    registry = ToolRegistry()
    executor = ToolExecutor(registry)

    # Internally creates an owned httpx2.AsyncClient with connect/write/pool
    # timeout=30.0s and streaming read_timeout=300.0s. Redirects are governed by
    # MCP SDK v2's Streamable HTTP transport (same-origin, method-preserving only).
    transport = StreamableHTTPTransportConfig(
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer YOUR_TOKEN"},
        timeout=30.0,
        read_timeout=300.0,
    )

    async with MCPClient("remote_api", transport=transport) as client:
        registered = await register_mcp_tools(
            client,
            registry,
            prefix="remote__",
        )
        if registered:
            result = await executor.execute_async(registered[0], {})
            print(result)
```

### Strict JSON Schema Validation Semantics

`convert_mcp_tool()` builds a strict dynamic Pydantic input model that preserves the original MCP `input_schema` metadata while validating arguments locally before any remote MCP call is made:

- **Optional vs. nullable & serialization:** Non-required properties may be omitted, but explicit `null` is rejected unless the schema permits `"null"` (for example `{"type": ["string", "null"]}`). Arguments are serialized with `exclude_unset=True` so omitted optional fields are not sent while explicit `null` values on nullable properties are preserved.
- **Strict typing & defaults:** Strict validation prevents inappropriate coercions (`bool` is rejected for `integer`/`number`, numeric strings are rejected for `integer`/`number`, strings/ints are rejected for `boolean`, while JSON `number` accepts both `int` and `float`). Declared JSON Schema `default` values are validated at conversion time.
- **Supported validation keywords:** `type`, `enum`, `const`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`, `maxLength`, `pattern`, array `items` / `minItems` / `maxItems`, nested `object` `properties` / `required`, and boolean `additionalProperties`. Pure annotation keywords (`title`, `description`, `default`, `examples`, `$schema`, `$id`, `$comment`, `readOnly`, `writeOnly`, `deprecated`) are preserved as metadata.
- **Unsupported keywords rejected explicitly:** Any other validation or structural keyword (such as `$ref`, `oneOf`, `anyOf`, `allOf`, `not`, `if`/`then`/`else`, `patternProperties`, `dependentRequired`, `prefixItems`, `contains`, `uniqueItems`, `multipleOf`, `format`, or schema-valued `additionalProperties`) raises `MCPToolConversionError` during conversion rather than silently bypassing validation.

### MCP Error Handling & Security Considerations

- **Optional dependency isolation:** Connecting via `StdioTransportConfig` or `StreamableHTTPTransportConfig` without `mcp>=2.0.0,<3` (or `httpx2` for Streamable HTTP) raises `MCPDependencyError` with installation instructions. Missing SDK submodules or internal import failures in an installed SDK raise `MCPConfigurationError` instead of masking the failure.
- **Ordered content preservation:** Remote MCP tool responses preserve text (`TextContent`), base64 images (`ImageContent`), embedded binary resources (`FileContent`), resource links (`ResourceContent`), structured content, errors (`ErrorContent`), and raw JSON metadata for unsupported content types in response order.
- **Public MCP exception hierarchy:** All MCP client errors inherit from `MCPError`: `MCPDependencyError`, `MCPConfigurationError`, `MCPConnectionError`, `MCPSessionError`, `MCPToolError`, and `MCPToolConversionError`. `asyncio.CancelledError` is propagated without being swallowed.
- **Collision protection & safe unregistration:** Registering conflicting tool names raises `DuplicateToolError` (from `simpletool.errors`) unless `namespace_tools=True` (`<server_name>__<tool_name>`), `prefix="..."`, or `replace=True` is used. Failed batch registration rolls back only newly added tools and restores any replaced entries. `unregister_mcp_tools()` removes only framework-generated MCP adapter instances and verifies `server_name` ownership when supplied, preserving ordinary local tools and other servers' tools.
- **Secret safety, redirects & resource ownership:** `StdioTransportConfig.env` and `StreamableHTTPTransportConfig.headers` use `repr=False` so secrets never appear in `repr()` output. Streamable HTTP redirect handling is controlled by MCP SDK v2's same-origin, method-preserving redirect policy. Caller-injected `session` and `http_client` instances are never closed by `MCPClient`; internally owned transports and `httpx2.AsyncClient` instances are closed once on disconnect or connection failure.

## Current Scope & Limitations

SimpleTool currently implements core tool definitions, validation, JSON Schema generation, `ToolRegistry`, `ToolExecutor`, `ExecutionContext`, `ToolLifecycle`, four official AI provider adapters (`OpenAIProvider`, `AnthropicProvider`, `GeminiProvider`, `OllamaProvider`), and optional MCP client integration (`simpletool.mcp`).

Planned for future milestones (not yet implemented):
- Streaming responses and multimodal media inputs/outputs
- Autonomous AI agent loops and multi-agent orchestration
- MCP server exposure, resources/prompts APIs, and legacy SSE transport (planned for M3.1+)
- Dynamic plugin discovery and installation
- Distributed execution, provider routing, and persistent storage

## Running Tests

```bash
python -m pytest -v --cov=simpletool --cov-report=term-missing tests/
```

## License

This project is licensed under the MIT License — see the [LICENSE](./LICENSE) file for details.

Copyright (c) 2025 Nchekwa
