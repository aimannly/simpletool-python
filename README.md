# SimpleTool Python

SimpleTool is a lightweight, provider-independent Python framework for defining, registering, executing, and managing type-safe synchronous and asynchronous tools with Pydantic v2 input/output validation, JSON Schema generation, execution context propagation, and deterministic resource lifecycle management.

## Requirements

- **Python:** 3.10, 3.11, 3.12, or 3.13 (`python_requires >= 3.10`)
- **Runtime dependencies:**
  - `pydantic >= 2.10.4`
  - `psutil >= 5.9.0`
  - `typing-extensions`

## Installation

Install from source (or wheel):

```bash
pip install .
```

For development and running tests:

```bash
pip install -e . -r requirements-dev.txt
```

## Core Concepts

- **Tool Base Classes:**
  - `SimpleTool` (`from simpletool import SimpleTool`) for synchronous tools.
  - `AsyncSimpleTool` (`from simpletool import AsyncSimpleTool`, or `from simpletool.asyncio import SimpleTool`) for asynchronous tools with configurable timeouts (`timeout` keyword argument, default `60` seconds).
- **Input Models:** Subclass `SimpleInputModel` (`from simpletool.models import SimpleInputModel` or `from simpletool import SimpleInputModel`) using Pydantic v2 fields and `Field(description=...)`.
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

Direct tool invocation (`tool(arguments)` and `await async_tool(arguments)`) continues to work without requiring `ToolRegistry`, `ToolExecutor`, or `ToolLifecycle`.

## Basic Synchronous Usage

Define an input model and subclass `SimpleTool`, implementing `run()` with a `Sequence[...]` or `List[...]` return type annotation. Invoke the tool instance directly (`tool(arguments)`) to run input validation, execution, and output validation:

```python
from typing import Sequence
from pydantic import Field
from simpletool import SimpleTool, SimpleInputModel, TextContent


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
def greet_fn(arguments: GreetInput) -> Sequence[TextContent]:
    return [TextContent(text=f"Hello, {arguments.name}!")]

tool = SimpleTool.create(
    name="greeting_tool",
    description="Returns a greeting for the given name",
    input_model=GreetInput,
    run_fn=greet_fn,
)
```

## Basic Asynchronous Usage

Use `AsyncSimpleTool` (re-exported from `simpletool` and defined as `SimpleTool` in `simpletool.asyncio`):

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


async def main():
    async with AsyncGreetTool(timeout=10.0) as tool:
        result = await tool({"name": "World"})
        print(result[0].text)


asyncio.run(main())
```

## Core Architecture Integration (Registry, Executor, Context, Lifecycle)

### Import Paths

```python
from simpletool import (
    SimpleTool,
    AsyncSimpleTool,
    ToolRegistry,
    ToolExecutor,
    ExecutionContext,
    ToolLifecycle,
    LifecycleState,
    get_current_execution_context,
)
```

Direct submodule imports are also supported (`simpletool.registry`, `simpletool.executor`, `simpletool.context`, `simpletool.lifecycle`, `simpletool.errors`).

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


tool = EchoTool()
registry = ToolRegistry()
registry.register(tool)
executor = ToolExecutor(registry)

lifecycle = ToolLifecycle(tool)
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


async def main():
    tool = AsyncEchoTool(timeout=10.0)
    registry = ToolRegistry()
    registry.register(tool)
    executor = ToolExecutor(registry)

    lifecycle = ToolLifecycle(tool)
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

See [docs/architecture/m1-core-architecture.md](./docs/architecture/m1-core-architecture.md) for the full architecture specification and lifecycle state machine.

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
from simpletool.schema import NoTitleDescriptionJsonSchema

compact_schema = GreetInput.model_json_schema(schema_generator=NoTitleDescriptionJsonSchema)
# or via the tool helper:
compact_schema = tool.to_json(GreetInput, schema="no_title_description")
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
# Recommended: scope to a specific prefix or allowlist
env = tool.get_env(arguments, prefix="MYAPP_")
env = tool.get_env(arguments, allowed_keys=["MYAPP_API_KEY"])

# Or isolate completely from os.environ (only read arguments["env"])
env = tool.get_env(arguments, include_os_environ=False)
```

Calling `get_env()` without `prefix`, `allowed_keys`, or an explicit `include_os_environ` flag emits a `DeprecationWarning`.

## Current Scope & Limitations

SimpleTool currently implements core tool definitions, validation, schema generation, `ToolRegistry`, `ToolExecutor`, `ExecutionContext`, and `ToolLifecycle`.

Planned for future milestones (not yet implemented):
- AI provider adapters (OpenAI, Anthropic, Gemini, Ollama)
- MCP client/server integration
- Dynamic plugin discovery and installation
- Distributed execution, retries, or orchestration engines

## Running Tests

```bash
python -m pytest -v --cov=simpletool --cov-report=term-missing tests/
```

## License

This project is licensed under the MIT License — see the [LICENSE](./LICENSE) file for details.

Copyright (c) 2025 Nchekwa
