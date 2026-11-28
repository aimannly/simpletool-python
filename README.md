# SimpleTool Python

SimpleTool is a lightweight Python framework for defining and running type-safe synchronous and asynchronous tools with Pydantic v2 input/output validation, JSON Schema generation, timeout control, and deterministic resource cleanup.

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

## Synchronous Usage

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

## Asynchronous Usage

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

## Input and Output Validation

- **Input validation:** Calling `tool(arguments)` validates `arguments` against `input_model` using Pydantic v2 (`model_validate`). Invalid arguments (wrong types, missing required fields, or non-mapping inputs) return `[ErrorContent(code=400, ...)]`.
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
  - `ValidationError(field, reason)` (subclass of `SimpleToolError`, `code=400`)
- **Structured `__call__` error responses:**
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

## Resource Management

Both `SimpleTool` (`with tool:`) and `AsyncSimpleTool` (`async with tool:`) act as context managers. Registered resources (context managers, `close()`, `aclose()`, or `__aclose__()`) are closed once in LIFO order on exit, while preserving reusable tool metadata (`input_schema`, `output_schema`) for subsequent runs.

## Running Tests

```bash
python -m pytest -v --cov=simpletool --cov-report=term-missing tests/
```

## License

This project is licensed under the MIT License — see the [LICENSE](./LICENSE) file for details.

Copyright (c) 2025 Nchekwa
