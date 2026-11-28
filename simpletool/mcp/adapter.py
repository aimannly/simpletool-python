"""
Adapter converting discovered MCP tools into AsyncSimpleTool instances for ToolRegistry & ToolExecutor.

Implements strict JSON Schema semantics:
- Optional non-nullable properties may be omitted but reject explicit ``null``.
- Nullable properties preserve explicit ``null`` in serialized arguments via ``exclude_unset=True``.
- Strict scalar/array/object typing prevents inappropriate coercions (e.g. ``bool`` -> ``int``,
  numeric strings -> numbers, strings -> booleans).
- Declared JSON Schema ``default`` values are validated at conversion time.
- Unsupported validation keywords are explicitly rejected with ``MCPToolConversionError``.
"""
import asyncio
from collections.abc import Mapping
import copy
import json
import re
from typing import Annotated, Any, Dict, List, Optional, Sequence, Tuple, Type, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    Strict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError as PydanticValidationError,
    create_model,
)

from simpletool.asyncio import SimpleTool as AsyncSimpleTool
from simpletool.errors import ValidationError
from simpletool.mcp.client import MCPClient
from simpletool.mcp.errors import MCPError, MCPToolConversionError
from simpletool.mcp.models import MCPToolMetadata, MCPToolResult
from simpletool.models import SimpleInputModel
from simpletool.registry import ToolRegistry
from simpletool.types import Content, ErrorContent, TextContent


class _MCPAdapterMixin:
    """Module-private mixin identifying framework-generated MCP adapter tools."""

    mcp_server_name: str = ""
    mcp_tool_name: str = ""


class _UnsetSentinel:
    """Private sentinel distinguishing omitted optional fields from explicit None."""


_UNSET = _UnsetSentinel()

_SUPPORTED_VALIDATION_KEYWORDS = frozenset(
    {
        "type",
        "enum",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "items",
        "minItems",
        "maxItems",
        "properties",
        "required",
        "additionalProperties",
    }
)

_ANNOTATION_ONLY_KEYWORDS = frozenset(
    {
        "title",
        "description",
        "default",
        "examples",
        "$schema",
        "$id",
        "$comment",
        "readOnly",
        "writeOnly",
        "deprecated",
    }
)

_ALLOWED_SCHEMA_KEYWORDS = _SUPPORTED_VALIDATION_KEYWORDS | _ANNOTATION_ONLY_KEYWORDS

_STRICT_SCALAR_TYPE_MAP: Dict[str, Any] = {
    "string": StrictStr,
    "integer": StrictInt,
    "number": Union[StrictInt, StrictFloat],
    "boolean": StrictBool,
    "null": type(None),
}


def _safe_identifier(value: str, fallback: str = "MCP") -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", value).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}"
    return cleaned


def _is_mcp_adapter_tool(tool: Any) -> bool:
    """Return True strictly for framework-generated MCP adapter instances."""
    return isinstance(tool, _MCPAdapterMixin)


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality where bool never equals int (True != 1, False != 0)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def _check_allowed_keywords(
    schema: Mapping[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> None:
    for kw in schema:
        if kw not in _ALLOWED_SCHEMA_KEYWORDS:
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' uses unsupported JSON Schema keyword '{kw}'",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )


def _build_const_or_enum_type(
    prop_schema: Mapping[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Optional[Any]:
    if "const" in prop_schema:
        const_val = copy.deepcopy(prop_schema["const"])

        def _validate_const(v: Any) -> Any:
            if not _json_equal(v, const_val):
                raise ValueError(f"Input must equal {const_val!r}")
            return v

        return Annotated[Any, AfterValidator(_validate_const)]

    if "enum" in prop_schema:
        enum_vals = prop_schema["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' has invalid or empty 'enum'",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        allowed = copy.deepcopy(enum_vals)

        def _validate_enum(v: Any) -> Any:
            if not any(_json_equal(v, candidate) for candidate in allowed):
                raise ValueError(f"Input must be one of {allowed!r}")
            return v

        return Annotated[Any, AfterValidator(_validate_enum)]
    return None


def _apply_scalar_constraints(
    prop_schema: Mapping[str, Any],
    field_kwargs: Dict[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> None:
    constraint_map = (
        ("minimum", "ge"),
        ("maximum", "le"),
        ("exclusiveMinimum", "gt"),
        ("exclusiveMaximum", "lt"),
        ("minLength", "min_length"),
        ("maxLength", "max_length"),
    )
    for schema_key, field_key in constraint_map:
        if schema_key in prop_schema:
            field_kwargs[field_key] = prop_schema[schema_key]

    if "pattern" in prop_schema:
        pat = prop_schema["pattern"]
        if not isinstance(pat, str):
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' has non-string 'pattern'",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        try:
            re.compile(pat)
        except re.error as exc:
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' has invalid regex 'pattern': {exc}",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            ) from exc
        field_kwargs["pattern"] = pat


def _build_array_type(
    prop_schema: Mapping[str, Any],
    field_kwargs: Dict[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Any:
    if "minItems" in prop_schema:
        field_kwargs["min_length"] = prop_schema["minItems"]
    if "maxItems" in prop_schema:
        field_kwargs["max_length"] = prop_schema["maxItems"]
    items_schema = prop_schema.get("items")
    if items_schema is None:
        return Annotated[List[Any], Strict()]
    if not isinstance(items_schema, Mapping):
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}.items' must be a mapping",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        )
    item_type, item_kwargs = _build_field_type_and_constraints(
        items_schema,
        metadata=metadata,
        path=f"{path}[]",
    )
    item_kwargs.pop("description", None)
    if item_kwargs:
        item_type = Annotated[item_type, Field(**item_kwargs)]
    return Annotated[List[item_type], Strict()]  # type: ignore[valid-type]


def _build_single_type(
    json_type: str,
    prop_schema: Mapping[str, Any],
    field_kwargs: Dict[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Any:
    if json_type in _STRICT_SCALAR_TYPE_MAP:
        return _STRICT_SCALAR_TYPE_MAP[json_type]
    if json_type == "array":
        return _build_array_type(prop_schema, field_kwargs, metadata=metadata, path=path)
    if json_type == "object":
        if "properties" in prop_schema or prop_schema.get("additionalProperties") is False:
            return _build_object_model(
                prop_schema,
                metadata=metadata,
                model_name=f"MCP_{_safe_identifier(metadata.server_name)}_{_safe_identifier(path)}",
                base_cls=BaseModel,
                path=path,
                preserve_root_schema=False,
            )
        return Annotated[Dict[str, Any], Strict()]
    raise MCPToolConversionError(
        f"MCP tool '{metadata.name}' schema at '{path}' has unsupported type {json_type!r}",
        server_name=metadata.server_name,
        tool_name=metadata.name,
    )


def _build_union_type(
    json_types: List[Any],
    prop_schema: Mapping[str, Any],
    field_kwargs: Dict[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Any:
    if not json_types:
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}' has empty 'type' list",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        )
    member_types: List[Any] = []
    for t in json_types:
        if not isinstance(t, str):
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' has non-string type entry {t!r}",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        member_types.append(
            _build_single_type(t, prop_schema, field_kwargs, metadata=metadata, path=path)
        )
    return Union[tuple(member_types)]  # type: ignore[valid-type]


def _build_field_type_and_constraints(
    prop_schema: Mapping[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Convert a supported JSON Schema property definition into a strict Python/Pydantic
    type and Field constraint kwargs.
    """
    _check_allowed_keywords(prop_schema, metadata=metadata, path=path)

    field_kwargs: Dict[str, Any] = {}
    description = prop_schema.get("description")
    if isinstance(description, str):
        field_kwargs["description"] = description

    literal_type = _build_const_or_enum_type(prop_schema, metadata=metadata, path=path)
    if literal_type is not None:
        return literal_type, field_kwargs

    _apply_scalar_constraints(prop_schema, field_kwargs, metadata=metadata, path=path)
    json_type = prop_schema.get("type")

    if isinstance(json_type, list):
        return _build_union_type(json_type, prop_schema, field_kwargs, metadata=metadata, path=path), field_kwargs
    if json_type is None:
        return Any, field_kwargs
    if isinstance(json_type, str):
        return _build_single_type(json_type, prop_schema, field_kwargs, metadata=metadata, path=path), field_kwargs

    raise MCPToolConversionError(
        f"MCP tool '{metadata.name}' schema at '{path}' has unsupported type {json_type!r}",
        server_name=metadata.server_name,
        tool_name=metadata.name,
    )


def _validate_declared_default(
    py_type: Any,
    field_kwargs: Dict[str, Any],
    default_val: Any,
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Any:
    """Validate a JSON Schema 'default' against the property's strict type and constraints."""
    constraint_kwargs = {k: v for k, v in field_kwargs.items() if k != "description"}
    annotated = Annotated[py_type, Field(**constraint_kwargs)] if constraint_kwargs else py_type
    try:
        return TypeAdapter(annotated).validate_python(default_val)
    except PydanticValidationError as exc:
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}' has invalid default value {default_val!r}: {exc}",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        ) from exc


def _build_object_model(
    schema: Mapping[str, Any],
    *,
    metadata: MCPToolMetadata,
    model_name: str,
    base_cls: Type[BaseModel],
    path: str,
    preserve_root_schema: bool,
) -> Type[Any]:
    _check_allowed_keywords(schema, metadata=metadata, path=path)

    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' has non-mapping 'properties' at '{path}'",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        )

    additional_props = schema.get("additionalProperties")
    if additional_props is not None and not isinstance(additional_props, bool):
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}' uses schema-valued 'additionalProperties' "
            f"(only boolean additionalProperties is supported)",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        )

    required_raw = schema.get("required", ())
    if not isinstance(required_raw, (list, tuple)):
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}' has non-list 'required'",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        )
    required_fields = set(required_raw)
    field_definitions: Dict[str, Any] = {}

    for field_name, prop_schema in properties.items():
        if not isinstance(prop_schema, Mapping):
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' property '{path}.{field_name}' schema must be a mapping",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        field_path = f"{path}.{field_name}"
        py_type, field_kwargs = _build_field_type_and_constraints(
            prop_schema,
            metadata=metadata,
            path=field_path,
        )
        if "default" in prop_schema:
            validated_default = _validate_declared_default(
                py_type,
                field_kwargs,
                prop_schema["default"],
                metadata=metadata,
                path=field_path,
            )
            if field_name in required_fields:
                field_definitions[field_name] = (py_type, Field(..., **field_kwargs))
            else:
                field_definitions[field_name] = (
                    py_type,
                    Field(default=copy.deepcopy(validated_default), **field_kwargs),
                )
        elif field_name in required_fields:
            field_definitions[field_name] = (py_type, Field(..., **field_kwargs))
        else:
            # Optional non-nullable property: omitted -> _UNSET (excluded via exclude_unset=True),
            # explicit None -> validated strictly against py_type (rejected unless null is allowed).
            field_definitions[field_name] = (py_type, Field(default=_UNSET, **field_kwargs))

    extra_policy = "forbid" if additional_props is False else "allow"
    original_schema = copy.deepcopy(dict(schema))

    if preserve_root_schema:

        class _ObjectBase(base_cls):  # type: ignore[valid-type, misc]
            model_config = ConfigDict(extra=extra_policy, strict=True)

            @classmethod
            def model_json_schema(cls, *args, **kwargs):
                return copy.deepcopy(original_schema)

    else:

        class _ObjectBase(base_cls):  # type: ignore[valid-type, misc]
            model_config = ConfigDict(extra=extra_policy, strict=True)

    return create_model(model_name, __base__=_ObjectBase, **field_definitions)


def _build_input_model_from_schema(metadata: MCPToolMetadata) -> Type[SimpleInputModel]:
    """
    Build a strict dynamic SimpleInputModel subclass from an MCP tool's JSON Schema.

    Enforces strict JSON Schema semantics locally before any remote MCP call is made,
    rejects unsupported validation keywords with ``MCPToolConversionError``, and
    preserves the exact original ``metadata.input_schema`` on ``model_json_schema()``.
    """
    model_name = f"MCP_{_safe_identifier(metadata.server_name)}_{_safe_identifier(metadata.name)}_Input"
    return _build_object_model(
        metadata.input_schema,
        metadata=metadata,
        model_name=model_name,
        base_cls=SimpleInputModel,
        path="$",
        preserve_root_schema=True,
    )


def _convert_mcp_result_to_content(result: MCPToolResult) -> List[Content]:
    """Convert normalized MCPToolResult into SimpleTool Content objects without losing errors or structure."""
    if result.is_error:
        error_text = "\n".join(result.text_items) if result.text_items else f"MCP tool '{result.tool_name}' returned an error"
        error_data: Dict[str, Any] = {
            "server_name": result.server_name,
            "tool_name": result.tool_name,
        }
        if result.structured_content is not None:
            error_data["structured_content"] = copy.deepcopy(result.structured_content)
        if result.raw_items:
            error_data["items"] = copy.deepcopy(list(result.raw_items))
        return [ErrorContent(code=500, error=error_text, data=error_data)]

    contents: List[Content] = []
    for text in result.text_items:
        contents.append(TextContent(text=text))

    if result.structured_content is not None:
        contents.append(TextContent(text=json.dumps(result.structured_content, ensure_ascii=False)))

    if not contents and result.raw_items:
        contents.append(TextContent(text=json.dumps(list(result.raw_items), ensure_ascii=False)))

    if not contents:
        contents.append(TextContent(text=""))

    return contents


def resolve_registered_tool_name(
    metadata: MCPToolMetadata,
    *,
    namespace_tools: bool = False,
    prefix: Optional[str] = None,
) -> str:
    """Compute a deterministic registry name for a discovered MCP tool."""
    if prefix is not None:
        return f"{prefix}{metadata.name}"
    if namespace_tools:
        return f"{metadata.server_name}__{metadata.name}"
    return metadata.name


def convert_mcp_tool(
    client: MCPClient,
    metadata: MCPToolMetadata,
    *,
    namespace_tools: bool = False,
    prefix: Optional[str] = None,
    timeout: Optional[float] = None,
) -> AsyncSimpleTool:
    """
    Convert a single MCPToolMetadata into a SimpleTool-compatible AsyncSimpleTool instance.

    Preserves original remote tool name (``mcp_tool_name``), server identity
    (``mcp_server_name``), and original MCP input schema metadata.
    """
    registered_name = resolve_registered_tool_name(
        metadata,
        namespace_tools=namespace_tools,
        prefix=prefix,
    )
    tool_description = (
        metadata.description.strip()
        if metadata.description and metadata.description.strip()
        else f"MCP tool '{metadata.name}' from server '{metadata.server_name}'"
    )
    built_input_model = _build_input_model_from_schema(metadata)

    class _MCPAsyncTool(_MCPAdapterMixin, AsyncSimpleTool):
        name = registered_name
        description = tool_description
        input_model = built_input_model  # type: ignore[assignment]

        mcp_server_name = metadata.server_name
        mcp_tool_name = metadata.name

        async def run(self, arguments: SimpleInputModel) -> Sequence[Content]:
            if isinstance(arguments, SimpleInputModel):
                args_dict = arguments.model_dump(exclude_unset=True)
            elif isinstance(arguments, Mapping):
                args_dict = dict(arguments)
            else:
                raise ValidationError("arguments", f"Expected mapping or SimpleInputModel, got {type(arguments).__name__}")

            try:
                mcp_result = await client.call_tool(self.mcp_tool_name, args_dict)
            except asyncio.CancelledError:
                raise
            except MCPError as exc:
                return [
                    ErrorContent(
                        code=exc.code,
                        error=exc.message,
                        data=copy.deepcopy(exc.details),
                    )
                ]

            return _convert_mcp_result_to_content(mcp_result)

    _MCPAsyncTool.__name__ = f"MCPTool_{_safe_identifier(registered_name)}"
    return _MCPAsyncTool(timeout=timeout)


async def register_mcp_tools(
    client: MCPClient,
    registry: ToolRegistry,
    *,
    namespace_tools: bool = False,
    prefix: Optional[str] = None,
    replace: bool = False,
    timeout: Optional[float] = None,
) -> List[str]:
    """
    Discover tools from ``client``, convert them, and register them into ``registry``.

    Atomic rollback on failure: if registration fails midway, only tools added during
    this call are removed (and any replaced originals are restored), so unrelated local
    tools and tools owned by other MCP servers are never removed.
    """
    if not isinstance(registry, ToolRegistry):
        raise ValidationError("registry", f"Expected ToolRegistry, got {type(registry).__name__}")

    discovered = await client.list_tools()
    converted = [
        convert_mcp_tool(
            client,
            meta,
            namespace_tools=namespace_tools,
            prefix=prefix,
            timeout=timeout,
        )
        for meta in discovered
    ]

    registered_names: List[str] = []
    replaced_originals: Dict[str, Any] = {}
    try:
        for tool in converted:
            if replace and registry.contains(tool.name):
                replaced_originals[tool.name] = registry.get(tool.name)
            registry.register(tool, replace=replace)
            registered_names.append(tool.name)
    except Exception:
        for name in reversed(registered_names):
            if name in replaced_originals:
                registry.register(replaced_originals[name], replace=True)
            elif registry.contains(name) and _is_mcp_adapter_tool(registry.get(name)):
                registry.unregister(name)
        raise

    return registered_names


def unregister_mcp_tools(
    registry: ToolRegistry,
    *,
    server_name: Optional[str] = None,
    tool_names: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Safely remove framework-generated MCP adapter tools from ``registry``.

    - Never removes ordinary local tools, even if their names appear in ``tool_names``
      or if they define custom attributes.
    - Never removes tools owned by other MCP servers when ``server_name`` is supplied.
    - When both ``server_name`` and ``tool_names`` are provided, removes only registered
      MCP adapter tools whose name is in ``tool_names`` AND whose ``mcp_server_name``
      matches ``server_name``.
    """
    if not isinstance(registry, ToolRegistry):
        raise ValidationError("registry", f"Expected ToolRegistry, got {type(registry).__name__}")
    if server_name is None and tool_names is None:
        raise ValidationError("server_name", "Provide 'server_name' or 'tool_names' to unregister MCP tools")

    to_remove: List[str] = []
    if tool_names is not None:
        for name in tool_names:
            if not registry.contains(name) or name in to_remove:
                continue
            tool = registry.get(name)
            if not _is_mcp_adapter_tool(tool):
                continue
            if server_name is not None and getattr(tool, "mcp_server_name", None) != server_name:
                continue
            to_remove.append(name)
    elif server_name is not None:
        for tool in registry.list_tools():
            if _is_mcp_adapter_tool(tool) and getattr(tool, "mcp_server_name", None) == server_name:
                to_remove.append(tool.name)

    removed: List[str] = []
    for name in to_remove:
        if registry.contains(name):
            registry.unregister(name)
            removed.append(name)
    return removed


__all__ = [
    "convert_mcp_tool",
    "register_mcp_tools",
    "unregister_mcp_tools",
    "resolve_registered_tool_name",
]
