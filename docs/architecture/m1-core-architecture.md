# SimpleTool Python — M1 Core Architecture

This document describes the M1 core architecture of SimpleTool Python. It extends the stabilized M0 foundation (`SimpleTool` and `AsyncSimpleTool`) with four composable, optional components while keeping direct tool invocation (`tool(arguments)` / `await async_tool(arguments)`) 100% backward-compatible.

## 1. Component Responsibilities

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| `ExecutionContext` & `get_current_execution_context()` | `simpletool/context.py` | Immutable per-execution metadata (`execution_id`, `tool_name`, `started_at`, read-only `metadata`, `parent_execution_id`) propagated safely via `contextvars.ContextVar`. |
| `ToolRegistry` | `simpletool/registry.py` | Thread-safe (`threading.RLock`) in-memory registry storing `SimpleTool` and `AsyncSimpleTool` instances by exact name with defensive metadata snapshots. |
| `ToolExecutor` | `simpletool/executor.py` | Centralized sync (`execute`) and async (`execute_async`) execution entry point with registry lookup, strict sync/async type enforcement, and automatic `ExecutionContext` binding/restoration. |
| `ToolLifecycle` & `LifecycleState` | `simpletool/lifecycle.py` | Explicit deterministic state-machine coordinator (`NEW → STARTING → ACTIVE → STOPPING → CLOSED` / `FAILED`) around existing tool context managers (`__enter__`/`__exit__`, `__aenter__`/`__aexit__`). |
| Framework Errors | `simpletool/errors.py` | Unified `SimpleToolError` hierarchy extended with `ToolNotFoundError` (404), `DuplicateToolError` (409), and `ToolLifecycleError` (409). |

## 2. Module Dependency Graph (No Circular Imports)

```text
simpletool/errors.py          (leaf — stdlib only)
simpletool/context.py         (leaf — stdlib contextvars/dataclasses/datetime/uuid)
        │
        ├── simpletool/asyncio/__init__.py  (AsyncSimpleTool)
        ├── simpletool/registry.py          (ToolRegistry; lazy runtime check for SimpleTool)
        ├── simpletool/executor.py          (ToolExecutor; uses registry + context)
        └── simpletool/lifecycle.py         (ToolLifecycle, LifecycleState)
                    │
                    ▼
        simpletool/__init__.py (defines SimpleTool, then re-exports M1 public API)
```

- `errors.py` and `context.py` have zero internal package dependencies.
- `registry.py`, `executor.py`, and `lifecycle.py` resolve `SimpleTool` lazily at runtime validation boundaries, and `simpletool/__init__.py` re-exports all M1 symbols after `class SimpleTool` is defined, preventing circular imports in any import order.

## 3. Public API

Top-level imports (`simpletool.__all__`):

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

Direct submodule imports:

```python
from simpletool.context import ExecutionContext, get_current_execution_context
from simpletool.registry import ToolRegistry
from simpletool.executor import ToolExecutor
from simpletool.lifecycle import ToolLifecycle, LifecycleState
from simpletool.errors import (
    SimpleToolError,
    ValidationError,
    ToolNotFoundError,
    DuplicateToolError,
    ToolLifecycleError,
)
```

## 4. Synchronous & Asynchronous Execution Flows

### Synchronous (`ToolExecutor.execute`)
1. Resolve `tool_or_name`: if `str`, look up via `ToolRegistry.get(name)` (releasing the registry lock immediately); if instance, validate type.
2. Reject `AsyncSimpleTool` with `ValidationError` (synchronous `execute()` never runs an event loop implicitly).
3. Read active parent context via `get_current_execution_context()` and construct an immutable `ExecutionContext` with `parent_execution_id` populated for nested calls.
4. Bind the context via `_bind_execution_context(context)` (`ContextVar.set` + `finally: ContextVar.reset(token)`).
5. Invoke `tool(arguments)` (`SimpleTool.__call__`), preserving Pydantic v2 input validation, output validation, memory checks, and `ErrorContent` responses.
6. Restore the previous context in `finally` regardless of normal return, `ErrorContent`, or exception.

### Asynchronous (`ToolExecutor.execute_async`)
1. Resolve `tool_or_name` and reject synchronous `SimpleTool` with `ValidationError`.
2. Build `ExecutionContext` (capturing `parent_execution_id` if nested).
3. Bind context with `ContextVar` token and `await tool(arguments)` (`AsyncSimpleTool.__call__`).
4. Preserve async timeout (`408 ErrorContent`), validation, and `asyncio.CancelledError` propagation; restore context in `finally`.

## 5. Context Propagation & Isolation

- Backed by a single module-level `ContextVar[Optional[ExecutionContext]]` (no global mutable dicts or thread-locals).
- Concurrent `asyncio.Task`s automatically copy their `contextvars.Context` on creation, preventing cross-task leakage.
- `ExecutionContext` is `@dataclass(frozen=True)` with `metadata` wrapped in `types.MappingProxyType(dict(metadata))` (top-level read-only defensive copy).
- `ExecutionContext` never automatically captures raw credentials, process environment variables, tool arguments, or tool outputs.

## 6. Registry Lifecycle & Concurrency

- `ToolRegistry` uses `threading.RLock` around dict mutations (`register`, `unregister`, `clear`) and snapshot reads (`get`, `contains`, `list_tools`, `list_names`).
- `list_info()` snapshots tool references under the lock, releases the lock, and returns `copy.deepcopy(tool.info)` for each tool so locks are never held during user code execution and callers cannot mutate internal tool schemas.
- `clear()` removes registrations without implicitly shutting down or closing tool instances.
- No global singleton registry exists; callers instantiate and pass `ToolRegistry` explicitly.

## 7. Tool Lifecycle State Machine

```text
          start() / astart()                 __enter__() / __aenter__() succeeds
  NEW ─────────────────────────► STARTING ──────────────────────────────────────► ACTIVE
   │                                │                                               │
   │ shutdown()                     │ startup raises BaseException                  │ shutdown() / ashutdown()
   ▼                                ▼                                               ▼
 CLOSED ◄─── shutdown() ──────── FAILED ◄─── __exit__()/__aexit__() raises ───── STOPPING
   ▲                                                                                │
   └───────────────────────── __exit__() / __aexit__() succeeds ────────────────────┘
```

- **Idempotent shutdown:** Calling `shutdown()` / `ashutdown()` on a `CLOSED` lifecycle is a no-op returning `False` (never double-closes tool resources).
- **No silent restart:** Calling `start()` / `astart()` from `CLOSED`, `ACTIVE`, `FAILED`, `STARTING`, or `STOPPING` raises `ToolLifecycleError`.
- **Exception & cancellation safety:** `__exit__` / `__aexit__` return `False` so user exceptions and `asyncio.CancelledError` always propagate.
- **No hidden automation:** `ToolLifecycle` does not implement `__del__`, and `ToolExecutor` does not implicitly start or shut down lifecycles.

## 8. Extension Points for Future Milestones (Not Implemented in M1)

The M1 abstractions establish clean seams for future milestones without coupling the core to external providers:
- **AI Provider Adapters:** Read tool metadata via `registry.list_info()` and dispatch calls through `ToolExecutor`.
- **MCP Integration:** Expose registered tools via `ToolRegistry` and route incoming calls through `ToolExecutor` + `ExecutionContext`.
- **Middleware / Observability:** Correlate logs and traces via `ExecutionContext.execution_id` and `parent_execution_id`.
- **Plugin Discovery:** Populate a `ToolRegistry` instance with discovered `SimpleTool` / `AsyncSimpleTool` instances.
