import gc
import inspect
import json
import logging
import os
import random
import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence as ABCSequence
from contextlib import AsyncExitStack
from functools import wraps
from typing import get_args, get_origin
from typing import List, Dict, Any, Union, Type, Literal, ClassVar, Sequence, Tuple, TypeVar, Optional, Callable
from typing import AnyStr, Awaitable, Coroutine, TypeAlias   # noqa: F401, F403
from weakref import WeakMethod, ref, WeakSet

# Import the real asyncio module and re-export it
import asyncio as _asyncio

# Third-party imports
import psutil
from pydantic import BaseModel
from pydantic import Field  # noqa: F401
from pydantic import ValidationError as PydanticValidationError
from pydantic.fields import FieldInfo

# Local imports
from simpletool.types import (
    Content, TextContent, ImageContent, FileContent,
    ResourceContent, BoolContent, ErrorContent
)
from simpletool.models import SimpleInputModel, SimpleToolResponseModel
from simpletool.schema import NoTitleDescriptionJsonSchema
from simpletool.errors import ValidationError

# Re-export all public attributes from the real asyncio module
# This makes simpletool.asyncio behave like the real asyncio module
_this_module = sys.modules[__name__]
for _name in dir(_asyncio):
    if not _name.startswith('_'):  # Only export public attributes
        setattr(_this_module, _name, getattr(_asyncio, _name))

# Add any simpletool.asyncio specific functionality below this line

# When using asyncio in this module, use _asyncio to refer to the original module
# For example: _asyncio.create_task() instead of asyncio.create_task()

# Type for input arguments - can be dict or any model inheriting from SimpleInputModel
T = TypeVar('T', Dict[str, Any], SimpleInputModel)

# Define a type alias for content types instead of using a TypeVar
ContentType: TypeAlias = Union[Content, TextContent, ImageContent, FileContent, ResourceContent, BoolContent, ErrorContent]

# Define a type alias for response types that can be either Sequence or List of ContentType
ResponseType: TypeAlias = Union[Sequence[ContentType], List[ContentType]]

# Threshold for what we consider a "large" object (1MB)
LARGE_OBJECT_THRESHOLD = 1024 * 1024  # 1MB in bytes


def get_valid_content_types() -> Tuple[Type, ...]:
    """Directly return the types from the ContentType definition as a tuple"""
    return get_args(ContentType)


def _validate_output_items(result: Any) -> ResponseType:
    """Validate that a tool result is a list or tuple of valid ContentType items."""
    if not isinstance(result, (list, tuple)):
        raise ValidationError("output", "Tool output must be a list or tuple")

    valid_types = get_valid_content_types()
    for item in result:
        if not any(isinstance(item, t) for t in valid_types):
            raise ValidationError(
                "output_type",
                f"Invalid output type: {type(item)}. Expected one of {[t.__name__ for t in valid_types]}"
            )
    return result


def validate_tool_output(func):
    if getattr(func, "_validates_output", False):
        return func

    @wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> ResponseType:
        result = func(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return _validate_output_items(result)

    wrapper._validates_output = True  # type: ignore[attr-defined]
    return wrapper


def set_timeout(seconds):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await _asyncio.wait_for(func(*args, **kwargs), timeout=seconds)
            except _asyncio.TimeoutError:
                return [ErrorContent(
                    code=408,  # Request Timeout
                    error=f"Tool execution timed out after {seconds} seconds",
                    data={"timeout": seconds}
                )]
        return wrapper
    return decorator


class SimpleTool(ABC):
    """Base class for all simple async tools."""
    # Default timeout - 60 seconds
    DEFAULT_TIMEOUT = 60

    # Default memory limit - 200MB
    DEFAULT_MEMORY_LIMIT = 200 * 1024 * 1024  # 200MB in bytes

    # Class attributes that must be defined by subclasses
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[Type[SimpleInputModel]]  # This is a class variable, not an instance field

    # Private attributes with type hints
    _timeout: float
    _memory_limit: int
    _process: psutil.Process
    _large_objects: WeakSet
    _callbacks: List
    _resources: List
    _exit_stack: AsyncExitStack
    input_schema: Dict[str, Any]
    output_schema: Optional[Dict[str, Any]]
    output_model: Optional[Type[SimpleInputModel]]

    def __new__(cls, *args, **kwargs):
        """
        Create and initialize SimpleTool instance.
        This runs BEFORE any __init__, so our initialization is guaranteed.
        """
        # Validate required class attributes
        if not hasattr(cls, 'name') or not isinstance(cls.name, str):
            raise ValueError(f"Class {cls.__name__} must define 'name' as a string")
        if not hasattr(cls, 'description') or not isinstance(cls.description, str):
            raise ValueError(f"Class {cls.__name__} must define 'description' as a string")
        if not hasattr(cls, 'input_model') or not issubclass(cls.input_model, SimpleInputModel):
            raise ValueError(f"Class {cls.__name__} must define 'input_model' as a subclass of SimpleInputModel")

        instance = super().__new__(cls)

        # Get timeout from kwargs or use default
        timeout = kwargs.get('timeout', cls.DEFAULT_TIMEOUT)
        instance._timeout = timeout if timeout is not None else cls.DEFAULT_TIMEOUT

        # Initialize memory monitoring
        instance._memory_limit = cls.DEFAULT_MEMORY_LIMIT
        instance._process = psutil.Process(os.getpid())

        # Initialize memory tracking
        instance._large_objects = WeakSet()  # Track large objects without creating strong references

        # Initialize callbacks with weak references
        instance._callbacks = []

        # Initialize resource management
        instance._resources = []
        instance._exit_stack = AsyncExitStack()

        # Initialize schemas
        instance.input_schema = instance._sort_input_schema(
            cls.input_model.model_json_schema()
        )

        # Get the return type annotation of the run method
        run_method = cls.run
        if not hasattr(run_method, '__annotations__') or 'return' not in run_method.__annotations__:
            raise ValidationError(
                "run_return_type",
                f"Method 'run' in {cls.__name__} must declare return type annotation"
            )

        return_type = run_method.__annotations__['return']
        origin = get_origin(return_type)

        if origin not in (list, tuple, Sequence, ABCSequence) and return_type not in (list, tuple, Sequence, ABCSequence):
            raise ValidationError(
                "run_return_type",
                f"Method 'run' in {cls.__name__} must return List or Sequence. Got {return_type}"
            )

        instance.output_model = return_type

        # Generate output schema from output model if available
        if instance.output_model is not None:
            type_args = get_args(instance.output_model)
            if not type_args:
                inner_types = []
            else:
                inner_type = type_args[0]  # Get the type inside Sequence/List
                # Extract types from Union or UnionType
                if get_origin(inner_type) is Union or str(type(inner_type)) == "<class 'types.UnionType'>":
                    inner_types = list(get_args(inner_type))
                else:
                    inner_types = [inner_type]

            # Filter only types that have model_json_schema
            valid_types = [t for t in inner_types if hasattr(t, 'model_json_schema')]
            if valid_types:
                instance.output_schema = {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            t.model_json_schema() for t in valid_types
                        ]
                    }
                }
            else:
                instance.output_schema = None
        else:
            instance.output_schema = None

        return instance

    def __init__(self, *, timeout: Optional[float] = None):
        """
        Initialize SimpleTool.

        Args:
            timeout (float, optional): Custom timeout value in seconds. If not provided, uses DEFAULT_TIMEOUT.
        """
        if timeout is not None:
            self._timeout = timeout

    async def __call__(self, arguments: Dict[str, Any]) -> ResponseType:
        """
        Execute the tool with memory management and validation.
        This is the main entry point that handles all the memory management.
        Users should implement run() instead of overriding this method.
        """
        try:
            # Monitor memory before execution
            self._monitor_memory()

            # Check memory pressure before execution
            await self._release_memory_under_pressure()

            # Auto-track arguments
            self._auto_track_large_object(arguments)

            try:
                # Validate arguments
                validated_arguments = self.input_model.model_validate(arguments)
            except (PydanticValidationError, ValidationError) as e:
                return [ErrorContent(
                    code=400,  # Bad Request
                    error=f"Input validation error: {e}",
                    data={"validation_error": str(e)}
                )]

            # Execute with timeout if needed
            try:
                coro = self.run(validated_arguments)
                if inspect.isawaitable(coro):
                    if self._timeout > 0:
                        raw_result = await _asyncio.wait_for(coro, timeout=self._timeout)
                    else:
                        raw_result = await coro
                else:
                    raw_result = coro

                result = _validate_output_items(raw_result)

                # Auto-track results
                for item in result:
                    self._auto_track_large_object(item)

                return result

            except _asyncio.TimeoutError:
                return [ErrorContent(
                    code=408,  # Request Timeout
                    error=f"Tool execution timed out after {self._timeout} seconds",
                    data={"timeout": self._timeout}
                )]
            except ValidationError as e:
                return [ErrorContent(
                    code=500,  # Internal Server Error
                    error=f"Output validation error: {e}",
                    data={"validation_error": str(e)}
                )]
            except Exception as e:
                return [ErrorContent(
                    code=500,  # Internal Server Error
                    error=f"Tool execution error: {str(e)}",
                    data={"error": str(e)}
                )]

        except Exception as e:
            logging.error("Error during tool execution: %s", e)
            raise
        finally:
            # Post-execution memory checks and callback cleanup
            await self._release_memory_under_pressure()
            self._monitor_memory()
            self._clean_callbacks()

    @abstractmethod
    @validate_tool_output
    async def run(self, arguments: T) -> ResponseType:
        """
        Execute the tool with the given arguments.
        This is the method that tool developers should implement.

        Args:
            arguments: Input arguments. Can be either a dict or SimpleInputModel instance.

        Returns:
            Tool execution results. Must be a sequence of valid content types.
        """
        raise NotImplementedError("Subclass must implement run()")

    def _auto_track_large_object(self, obj: Any) -> None:
        """
        Automatically track object if it exceeds the size threshold.
        This is called internally - no user intervention needed.
        """
        try:
            obj_size = sys.getsizeof(obj)
            if obj_size > LARGE_OBJECT_THRESHOLD:
                self._large_objects.add(obj)
                logging.debug(
                    "Auto-tracking large object of type %s (size: %.2fMB)",
                    type(obj).__name__,
                    obj_size / 1024 / 1024
                )
        except Exception as e:
            logging.debug("Error checking object size: %s", e)

    async def _register_resource(self, resource: Any) -> None:
        """
        Register a resource for automatic cleanup.
        Resources will be cleaned up in reverse order of registration (LIFO) without double-closing.

        Args:
            resource: The resource to register. Supports async/sync context managers,
                __aclose__(), aclose(), and close() methods.
        """
        if resource is None:
            return

        is_async_cm = hasattr(resource, '__aenter__') and hasattr(resource, '__aexit__')
        has_aclose = hasattr(resource, '__aclose__') or hasattr(resource, 'aclose')
        is_sync_cm = hasattr(resource, '__enter__') and hasattr(resource, '__exit__')
        has_close = hasattr(resource, 'close')

        if not (is_async_cm or has_aclose or is_sync_cm or has_close):
            logging.warning("Resource %s has no close, aclose, __aclose__, or context manager protocol", resource)
            return

        if any(r is resource for r in self._resources):
            return

        if is_async_cm:
            await self._exit_stack.enter_async_context(resource)
        elif has_aclose:
            self._exit_stack.push_async_callback(self._close_resource, resource)
        elif is_sync_cm:
            self._exit_stack.enter_context(resource)
        else:
            self._exit_stack.callback(self._close_sync_resource, resource)

        self._resources.append(resource)
        logging.debug("Registered resource: %s", resource)

    def _close_sync_resource(self, resource: Any) -> None:
        """Safely close a single synchronous resource."""
        try:
            if hasattr(resource, 'close'):
                resource.close()
        except Exception as e:
            logging.error("Error closing resource %s: %s", resource, e)

    async def _close_resource(self, resource: Any) -> None:
        """
        Safely close a single resource.

        Args:
            resource: The resource to close
        """
        try:
            if hasattr(resource, '__aclose__'):
                res = resource.__aclose__()
                if inspect.isawaitable(res):
                    await res
            elif hasattr(resource, 'aclose'):
                res = resource.aclose()
                if inspect.isawaitable(res):
                    await res
            elif hasattr(resource, 'close'):
                res = resource.close()
                if inspect.isawaitable(res):
                    await res
        except Exception as e:
            logging.error("Error closing resource %s: %s", resource, e)

    async def _close_all_resources(self) -> None:
        """
        Close all registered resources in reverse order (LIFO) without double-closing.
        Ensures all resources are attempted to be closed even if some fail.
        """
        try:
            await self._exit_stack.aclose()
        except Exception as e:
            logging.error("Error during resource cleanup: %s", e)
        finally:
            self._resources.clear()
            self._exit_stack = AsyncExitStack()

    async def __aenter__(self):
        """
        Async context manager entry point for resource initialization
        - Proper initialization of resources
        - Guaranteed cleanup of resources, even if exceptions occur
        - Deterministic resource lifecycle management
        """
        await self._exit_stack.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        """
        Async context manager exit point for resource cleanup.
        Ensures all resources are properly closed in reverse order.

        Args:
            exc_type: Exception type if an exception occurred
            exc_val: Exception value if an exception occurred
            exc_tb: Exception traceback if an exception occurred

        Returns:
            bool: False to propagate exceptions, True to suppress them
        """
        exit_error = None
        try:
            # Close registered resources in LIFO order via AsyncExitStack (single close)
            try:
                await self._exit_stack.__aexit__(exc_type, exc_val, exc_tb)
            except Exception as e:
                exit_error = e
                logging.error("Error closing resources in __aexit__: %s", e)

            # Run explicit memory/callback cleanup (preserving reusable metadata)
            try:
                await self.cleanup()
            except Exception as e:
                if exit_error is None:
                    exit_error = e
                logging.error("Error during cleanup in __aexit__: %s", e)

            if exit_error is not None and exc_type is None:
                raise exit_error
        finally:
            self._resources.clear()
            self._exit_stack = AsyncExitStack()

        # Don't suppress exceptions (including CancelledError)
        return False

    async def cleanup(self) -> None:
        """Explicit cleanup of transient resources, caches, callbacks, and memory."""
        try:
            # First try to release memory under pressure
            await self._release_memory_under_pressure()

            # Clean callbacks first
            self._clean_callbacks()

            # Clear any cached properties (preserve reusable tool metadata like input_schema/output_schema)
            cached_attrs = [attr for attr in list(self.__dict__) if attr.startswith('_cached_')]
            for attr in cached_attrs:
                delattr(self, attr)

            # Clear callbacks
            self._callbacks.clear()

            # Clear large objects tracking
            self._large_objects.clear()

            # Force garbage collection
            gc.collect()

            # Final memory check
            self._monitor_memory()

        except Exception as e:
            logging.error("Error during cleanup: %s", e)
            raise

    def _sort_input_schema(self, input_schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sort input_schema keys with a specified order.

        The order prioritizes: type, properties, required
        Any additional keys are added after these in their original order.

        Args:
            input_schema (Dict[str, Any]): The input schema to be sorted

        Returns:
            Dict[str, Any]: A sorted version of the input schema
        """
        # Define the desired key order
        priority_keys = ['type', 'properties', 'required']

        # Create a new dictionary with prioritized keys
        sorted_schema = {}

        # Add priority keys if they exist in the original schema
        for key in priority_keys:
            if key in input_schema:
                sorted_schema[key] = input_schema[key]

        # Add remaining keys in their original order
        for key, value in input_schema.items():
            if key not in priority_keys:
                sorted_schema[key] = value

        return sorted_schema

    def __str__(self) -> str:
        """Return a one-line JSON string representation of the tool."""
        sorted_input_schema = self._sort_input_schema(self.input_schema)
        return json.dumps(
            {
                "name": str(self.name),
                "description": str(self.description),
                "input_schema": sorted_input_schema,
                "output_schema": self.output_schema
            },
            ensure_ascii=False,
        )

    def __repr__(self):
        # Create a SimpleToolResponseModel internally
        response_model = SimpleToolResponseModel(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            output_schema=self.output_schema
        )
        # Get the original repr
        original_repr = repr(response_model)
        # Replace with the actual child class name
        return original_repr.replace("SimpleToolResponseModel", self.__class__.__name__)

    def add_callback(self, callback: Callable) -> None:
        """Add callback using weak reference to prevent memory leaks"""
        if callback is None:
            return
        # Use WeakMethod for bound methods, ref for regular functions
        weak_cb = WeakMethod(callback) if hasattr(callback, '__self__') else ref(callback)
        self._callbacks.append(weak_cb)

    def _clean_callbacks(self) -> None:
        """Clean up dead callback references"""
        self._callbacks = [cb for cb in self._callbacks if cb() is not None]

    def _monitor_memory(self) -> None:
        """Monitor memory usage and log warning if exceeding limit"""
        try:
            mem_info = self._process.memory_info()
            if mem_info.rss > self._memory_limit:
                logging.warning(
                    "Memory usage warning: Current usage %.2fMB exceeds limit %.2fMB",
                    mem_info.rss / 1024 / 1024,
                    self._memory_limit / 1024 / 1024
                )
        except Exception as e:
            logging.error("Error monitoring memory: %s", e)

    async def _release_memory_under_pressure(self) -> None:
        """
        Release memory when under pressure.
        This method is called automatically when memory usage exceeds 90% of the limit.
        """
        current_memory = self._process.memory_info().rss
        if current_memory > self._memory_limit * 0.9:  # 90% of limit
            logging.warning(
                "Memory pressure detected: Current usage %.2fMB exceeds 90%% of limit %.2fMB",
                current_memory / 1024 / 1024,
                self._memory_limit / 1024 / 1024
            )

            # Force collection of all generations
            for generation in range(3):
                gc.collect(generation)

            # Clear any dead references in our tracking sets
            self._clean_callbacks()

            # Log remaining large objects
            remaining_objects = len(self._large_objects)
            if remaining_objects > 0:
                logging.warning("Still tracking %d large objects after cleanup", remaining_objects)

    def to_json(self, input_model: Type[BaseModel], schema: Literal["full", "no_title_description"] = "no_title_description"):
        """Convert the InputModel to JSON schema."""
        if schema == "no_title_description":
            return input_model.model_json_schema(schema_generator=NoTitleDescriptionJsonSchema)
        return input_model.model_json_schema()

    @property
    def info(self) -> Dict[str, Any]:
        """Return a dictionary representation of the tool."""
        sorted_input_schema = self._sort_input_schema(self.input_schema)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": sorted_input_schema,
            "output_schema": self.output_schema
        }

    @property
    def to_dict(self) -> Dict[str, Any]:
        """Convert content to a dictionary representation"""
        sorted_input_schema = self._sort_input_schema(self.input_schema)
        return {
            "name": self.name,
            "description": str(self.description),
            "input_schema": sorted_input_schema,
            "output_schema": self.output_schema,
        }

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        # Validate 'name' - check if 'name' is a FieldInfo and extract its value
        raw_name = getattr(cls, 'name', None)
        if isinstance(raw_name, FieldInfo):
            name = raw_name.default
        else:
            name = raw_name

        # Ensure name is defined and is a non-empty string
        if not name or not isinstance(name, str) or not name.strip():
            raise ValidationError("name", f"Subclass {cls.__name__} must define a non-empty 'name' string attribute")

        # Validate 'description' - check if 'description' is a FieldInfo and extract its value
        raw_description = getattr(cls, 'description', None)
        if isinstance(raw_description, FieldInfo):
            description = raw_description.default
        else:
            description = raw_description

        if not description or not isinstance(description, str) or not description.strip():
            raise ValidationError("description", f"Subclass {cls.__name__} must define a non-empty 'description' string attribute")

        # Validate input_model is defined and is a subclass of SimpleInputModel
        raw_input_model = getattr(cls, 'input_model', None)
        if not isinstance(raw_input_model, type) or not issubclass(raw_input_model, SimpleInputModel):
            raise ValidationError("input_model", f"Subclass {cls.__name__} must define a class-level 'input_model' as a subclass of SimpleInputModel")

        # Prevent manual input_schema definition
        if hasattr(cls, 'input_schema'):
            raise ValidationError("input_schema", f"Subclass {cls.__name__} cannot manually define 'input_schema'. It will be automatically generated from 'input_model'.")

        # Ensure custom run() implementations cannot bypass output validation
        if 'run' in cls.__dict__:
            run_attr = cls.__dict__['run']
            if isinstance(run_attr, staticmethod):
                raw_fn = run_attr.__func__
                if not getattr(raw_fn, '_validates_output', False) and not getattr(raw_fn, '__isabstractmethod__', False):
                    cls.run = staticmethod(validate_tool_output(raw_fn))
            elif callable(run_attr):
                if not getattr(run_attr, '_validates_output', False) and not getattr(run_attr, '__isabstractmethod__', False):
                    cls.run = validate_tool_output(run_attr)

    def __reduce__(self):
        """Make SimpleTool picklable without mutating global class metadata."""
        return (self.__class__, (), {
            'input_schema': getattr(self, 'input_schema', None),
            'output_schema': getattr(self, 'output_schema', None),
            '_memory_limit': getattr(self, '_memory_limit', self.DEFAULT_MEMORY_LIMIT),
            '_timeout': getattr(self, '_timeout', self.DEFAULT_TIMEOUT),
        })

    def __setstate__(self, state):
        """Restore state after unpickling."""
        for key, value in state.items():
            setattr(self, key, value)

    def _select_random_api_key(self, env_name: str, env_value: str) -> str:
        """ Select random api key from env_value only if env_name contains 'API' and 'KEY' """
        if 'API' in env_name.upper() and 'KEY' in env_name.upper():
            api_keys = list(filter(bool, [key.strip() for key in env_value.split(',')]))
            if not api_keys:
                return ""
            return api_keys[0] if len(api_keys) == 1 else random.choice(api_keys)
        return env_value  # return original value if not an API key

    def get_env(
        self,
        arguments: Union[Dict[str, Any], SimpleInputModel, None] = None,
        prefix: Union[str, Sequence[str], None] = None,
        *,
        allowed_keys: Optional[Sequence[str]] = None,
        include_os_environ: Optional[bool] = None,
    ) -> Dict[str, str]:
        """
        Retrieve environment variables merged from os.environ and arguments['env'].

        To avoid exposing sensitive process environment variables, pass ``prefix``,
        ``allowed_keys``, or ``include_os_environ=False``. Calling ``get_env()`` without
        any filter or explicit ``include_os_environ`` is deprecated.
        """
        prefixes: Optional[List[str]] = None
        if isinstance(prefix, str):
            prefixes = [prefix] if prefix else []
        elif isinstance(prefix, ABCSequence):
            prefixes = [p for p in prefix if isinstance(p, str) and p]

        allowed_set = set(allowed_keys) if allowed_keys is not None else None
        has_filter = bool(prefixes) or allowed_set is not None

        if include_os_environ is None:
            if not has_filter:
                warnings.warn(
                    "Calling get_env() without 'prefix', 'allowed_keys', or explicit "
                    "'include_os_environ' exposes all process environment variables and is "
                    "deprecated. Pass 'prefix', 'allowed_keys', or 'include_os_environ=False'.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            read_os_env = True
        else:
            read_os_env = bool(include_os_environ)

        envs: Dict[str, str] = {}

        # 1) Read process environment variables only when allowed
        if read_os_env:
            for key, value in os.environ.items():
                envs[key] = value

        # 2) Read explicit env overrides from arguments (dict or SimpleInputModel)
        arg_env: Any = None
        if isinstance(arguments, Mapping):
            arg_env = arguments.get('env')
        elif arguments is not None:
            arg_env = getattr(arguments, 'env', None)

        if isinstance(arg_env, Mapping):
            for key, value in arg_env.items():
                envs[str(key)] = str(value)

        # 3) Apply explicit prefix and allowlist filters
        if prefixes is not None:
            envs = {k: v for k, v in envs.items() if any(k.startswith(pre) for pre in prefixes)}
        if allowed_set is not None:
            envs = {k: v for k, v in envs.items() if k in allowed_set}

        # 4) Select random API key when value is a comma-separated list
        for key, value in envs.items():
            envs[key] = self._select_random_api_key(key, value)

        return envs

    @classmethod
    def create(
        cls,
        name: str,
        description: str,
        input_model: Type[SimpleInputModel],
        run_fn: Callable[[SimpleInputModel], Awaitable[ResponseType]],
        *,
        timeout: Optional[float] = None,
    ) -> 'SimpleTool':
        """
        Create an async SimpleTool instance without subclassing.

        Args:
            name: Name of the tool
            description: Description of the tool
            input_model: Input model class (must inherit from SimpleInputModel)
            run_fn: Async function that implements the tool's logic
            timeout: Optional timeout in seconds

        Returns:
            SimpleTool instance
        """
        # Create a new dynamic class
        tool_cls = type(
            f"Dynamic{name.title()}Tool",
            (cls,),
            {
                "name": name,
                "description": description,
                "input_model": input_model,
                "run": staticmethod(validate_tool_output(run_fn))
            }
        )

        # Return an instance
        return tool_cls(timeout=timeout)


__all__ = [
    'SimpleTool',
    'Content',
    'TextContent',
    'ImageContent',
    'FileContent',
    'ResourceContent',
    'BoolContent',
    'ErrorContent',
    'ContentType',
    'ResponseType',
    'List',
    'Dict',
    'Any',
    'Union',
    'Optional',
    'get_valid_content_types',
    'validate_tool_output',
    'set_timeout'
]
