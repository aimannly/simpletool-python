"""
Adapter converting discovered MCP tools into AsyncSimpleTool instances for ToolRegistry & ToolExecutor.

Implements strict JSON Schema semantics:
- Optional non-nullable properties may be omitted but reject explicit ``null``.
- Nullable properties preserve explicit ``null`` in serialized arguments via ``exclude_unset=True``.
- Strict scalar/array/object typing prevents inappropriate coercions (e.g. ``bool`` -> ``int``,
  numeric strings -> numbers, strings -> booleans).
- ``enum`` and ``const`` compose with declared ``type`` and all applicable constraints.
- ``required`` properties absent from ``properties`` are enforced (or rejected if contradictory
  with ``additionalProperties: false``).
- Schemas without an explicit ``type`` enforce applicable constraints conditionally per JSON Schema.
- Declared JSON Schema ``default`` values are validated at conversion time.
- Unsupported validation keywords and invalid schemas raise ``MCPToolConversionError``.
- Preserves ordered MCP content blocks (text, image, resource/file, structured, and raw fallback).
"""
import asyncio
import base64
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
    create_model,
    model_validator,
)

from simpletool.asyncio import SimpleTool as AsyncSimpleTool
from simpletool.errors import ValidationError
from simpletool.mcp.client import MCPClient
from simpletool.mcp.errors import MCPError, MCPToolConversionError
from simpletool.mcp.models import MCPToolMetadata, MCPToolResult
from simpletool.models import SimpleInputModel
from simpletool.registry import ToolRegistry
from simpletool.types import (
    Content,
    ErrorContent,
    FileContent,
    ImageContent,
    ResourceContent,
    TextContent,
)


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


def _is_json_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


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


def _validate_and_extract_scalar_constraints(
    prop_schema: Mapping[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Dict[str, Any]:
    """Validate constraint keyword value types at conversion time and return Pydantic Field kwargs."""
    constraints: Dict[str, Any] = {}
    for schema_key, field_key in (
        ("minimum", "ge"),
        ("maximum", "le"),
        ("exclusiveMinimum", "gt"),
        ("exclusiveMaximum", "lt"),
    ):
        if schema_key in prop_schema:
            val = prop_schema[schema_key]
            if not _is_json_number(val):
                raise MCPToolConversionError(
                    f"MCP tool '{metadata.name}' schema at '{path}' has non-numeric '{schema_key}': {val!r}",
                    server_name=metadata.server_name,
                    tool_name=metadata.name,
                )
            constraints[field_key] = val

    for schema_key, field_key in (("minLength", "min_length"), ("maxLength", "max_length")):
        if schema_key in prop_schema:
            val = prop_schema[schema_key]
            if not _is_non_negative_int(val):
                raise MCPToolConversionError(
                    f"MCP tool '{metadata.name}' schema at '{path}' has invalid '{schema_key}': {val!r}",
                    server_name=metadata.server_name,
                    tool_name=metadata.name,
                )
            constraints[field_key] = val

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
        constraints["pattern"] = pat

    return constraints


def _attach_const_or_enum_validators(
    base_type: Any,
    prop_schema: Mapping[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Any:
    """Compose const and/or enum checks ON TOP of base_type (never bypassing type or constraints)."""
    result_type = base_type

    if "const" in prop_schema:
        const_val = copy.deepcopy(prop_schema["const"])

        def _validate_const(v: Any) -> Any:
            if not _json_equal(v, const_val):
                raise ValueError(f"Input must equal {const_val!r}")
            return v

        result_type = Annotated[result_type, AfterValidator(_validate_const)]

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

        result_type = Annotated[result_type, AfterValidator(_validate_enum)]

    return result_type


def _build_array_type(
    prop_schema: Mapping[str, Any],
    field_kwargs: Dict[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Any:
    for schema_key, field_key in (("minItems", "min_length"), ("maxItems", "max_length")):
        if schema_key in prop_schema:
            val = prop_schema[schema_key]
            if not _is_non_negative_int(val):
                raise MCPToolConversionError(
                    f"MCP tool '{metadata.name}' schema at '{path}' has invalid '{schema_key}': {val!r}",
                    server_name=metadata.server_name,
                    tool_name=metadata.name,
                )
            field_kwargs[field_key] = val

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


def _check_numeric_bounds(value: Any, constraints: Mapping[str, Any]) -> None:
    if "ge" in constraints and value < constraints["ge"]:
        raise ValueError(f"Input should be greater than or equal to {constraints['ge']}")
    if "le" in constraints and value > constraints["le"]:
        raise ValueError(f"Input should be less than or equal to {constraints['le']}")
    if "gt" in constraints and value <= constraints["gt"]:
        raise ValueError(f"Input should be greater than {constraints['gt']}")
    if "lt" in constraints and value >= constraints["lt"]:
        raise ValueError(f"Input should be less than {constraints['lt']}")


def _check_string_bounds(value: str, constraints: Mapping[str, Any], compiled_pattern: Any) -> None:
    if "min_length" in constraints and len(value) < constraints["min_length"]:
        raise ValueError(f"String should have at least {constraints['min_length']} characters")
    if "max_length" in constraints and len(value) > constraints["max_length"]:
        raise ValueError(f"String should have at most {constraints['max_length']} characters")
    if compiled_pattern is not None and compiled_pattern.search(value) is None:
        raise ValueError(f"String should match pattern {compiled_pattern.pattern!r}")


def _check_list_bounds(
    value: List[Any],
    min_items: Optional[int],
    max_items: Optional[int],
    item_adapter: Optional[TypeAdapter[Any]],
) -> List[Any]:
    if min_items is not None and len(value) < min_items:
        raise ValueError(f"List should have at least {min_items} items")
    if max_items is not None and len(value) > max_items:
        raise ValueError(f"List should have at most {max_items} items")
    if item_adapter is not None:
        return [item_adapter.validate_python(el) for el in value]
    return value


def _build_untyped_conditional_type(
    prop_schema: Mapping[str, Any],
    scalar_constraints: Dict[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Any:
    """
    Build a JSON-Schema-compliant conditional validator for schemas without an explicit ``type``.

    Applies numeric bounds only to JSON numbers (non-bool int/float), string bounds/pattern
    only to strings, array bounds/items only to lists, and object constraints only to dicts.
    """
    min_items: Optional[int] = None
    max_items: Optional[int] = None
    for schema_key in ("minItems", "maxItems"):
        if schema_key in prop_schema:
            val = prop_schema[schema_key]
            if not _is_non_negative_int(val):
                raise MCPToolConversionError(
                    f"MCP tool '{metadata.name}' schema at '{path}' has invalid '{schema_key}': {val!r}",
                    server_name=metadata.server_name,
                    tool_name=metadata.name,
                )
            if schema_key == "minItems":
                min_items = val
            else:
                max_items = val

    item_adapter: Optional[TypeAdapter[Any]] = None
    if "items" in prop_schema:
        items_schema = prop_schema["items"]
        if not isinstance(items_schema, Mapping):
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}.items' must be a mapping",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        item_type, item_kwargs = _build_field_type_and_constraints(items_schema, metadata=metadata, path=f"{path}[]")
        item_kwargs.pop("description", None)
        item_adapter = TypeAdapter(Annotated[item_type, Field(**item_kwargs)] if item_kwargs else item_type)

    obj_model: Optional[Type[BaseModel]] = None
    if any(k in prop_schema for k in ("properties", "required", "additionalProperties")):
        obj_model = _build_object_model(
            prop_schema,
            metadata=metadata,
            model_name=f"MCP_{_safe_identifier(metadata.server_name)}_{_safe_identifier(path)}_Obj",
            base_cls=BaseModel,
            path=path,
            preserve_root_schema=False,
        )

    compiled_pattern = re.compile(scalar_constraints["pattern"]) if "pattern" in scalar_constraints else None

    def _validate_untyped(value: Any) -> Any:
        if _is_json_number(value):
            _check_numeric_bounds(value, scalar_constraints)
        elif isinstance(value, str):
            _check_string_bounds(value, scalar_constraints, compiled_pattern)
        elif isinstance(value, list):
            return _check_list_bounds(value, min_items, max_items, item_adapter)
        elif isinstance(value, dict) and obj_model is not None:
            obj_model.model_validate(value)
        return value

    has_constraint = bool(
        scalar_constraints or min_items is not None or max_items is not None or item_adapter or obj_model
    )
    return Annotated[Any, AfterValidator(_validate_untyped)] if has_constraint else Any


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
        if any(k in prop_schema for k in ("properties", "required")) or prop_schema.get("additionalProperties") is False:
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
    scalar_constraints: Dict[str, Any],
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
    seen_types: set[str] = set()
    member_types: List[Any] = []
    for t in json_types:
        if not isinstance(t, str):
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' has non-string type entry {t!r}",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        if t in seen_types:
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' has duplicate type entry {t!r}",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        seen_types.add(t)
        local_kwargs: Dict[str, Any] = {}
        member = _build_single_type(t, prop_schema, local_kwargs, metadata=metadata, path=path)
        if t in ("integer", "number"):
            num_kw = {k: v for k, v in scalar_constraints.items() if k in ("ge", "le", "gt", "lt")}
            if num_kw:
                member = Annotated[member, Field(**num_kw)]
        elif t == "string":
            str_kw = {k: v for k, v in scalar_constraints.items() if k in ("min_length", "max_length", "pattern")}
            if str_kw:
                member = Annotated[member, Field(**str_kw)]
        elif t == "array" and local_kwargs:
            member = Annotated[member, Field(**local_kwargs)]
        member_types.append(member)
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

    scalar_constraints = _validate_and_extract_scalar_constraints(prop_schema, metadata=metadata, path=path)
    json_type = prop_schema.get("type")

    if json_type is None:
        base_type = _build_untyped_conditional_type(prop_schema, scalar_constraints, metadata=metadata, path=path)
    elif isinstance(json_type, list):
        base_type = _build_union_type(json_type, prop_schema, scalar_constraints, metadata=metadata, path=path)
    elif isinstance(json_type, str):
        base_type = _build_single_type(json_type, prop_schema, field_kwargs, metadata=metadata, path=path)
        if json_type in ("integer", "number"):
            for k in ("ge", "le", "gt", "lt"):
                if k in scalar_constraints:
                    field_kwargs[k] = scalar_constraints[k]
        elif json_type == "string":
            for k in ("min_length", "max_length", "pattern"):
                if k in scalar_constraints:
                    field_kwargs[k] = scalar_constraints[k]
    else:
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}' has unsupported type {json_type!r}",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        )

    # Compose enum/const ON TOP of base_type + constraints so values must satisfy the entire schema
    constraint_kw = {k: v for k, v in field_kwargs.items() if k != "description"}
    if ("const" in prop_schema or "enum" in prop_schema) and constraint_kw:
        base_type = Annotated[base_type, Field(**constraint_kw)]
        field_kwargs = {"description": field_kwargs["description"]} if "description" in field_kwargs else {}

    final_type = _attach_const_or_enum_validators(base_type, prop_schema, metadata=metadata, path=path)
    return final_type, field_kwargs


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
    except Exception as exc:
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}' has invalid default value {default_val!r}: {exc}",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        ) from exc


def _parse_required_fields(
    schema: Mapping[str, Any],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Tuple[str, ...]:
    required_raw = schema.get("required", ())
    if not isinstance(required_raw, (list, tuple)):
        raise MCPToolConversionError(
            f"MCP tool '{metadata.name}' schema at '{path}' has non-list 'required'",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        )
    deduped: List[str] = []
    for entry in required_raw:
        if not isinstance(entry, str):
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' schema at '{path}' has invalid 'required' entry {entry!r}",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        if entry not in deduped:
            deduped.append(entry)
    return tuple(deduped)


def _build_object_field_definitions(
    properties: Mapping[str, Any],
    required_fields: set[str],
    *,
    metadata: MCPToolMetadata,
    path: str,
) -> Dict[str, Any]:
    field_definitions: Dict[str, Any] = {}
    for field_name, prop_schema in properties.items():
        if not isinstance(prop_schema, Mapping):
            raise MCPToolConversionError(
                f"MCP tool '{metadata.name}' property '{path}.{field_name}' schema must be a mapping",
                server_name=metadata.server_name,
                tool_name=metadata.name,
            )
        field_path = f"{path}.{field_name}"
        py_type, field_kwargs = _build_field_type_and_constraints(prop_schema, metadata=metadata, path=field_path)
        if "default" in prop_schema:
            validated_default = _validate_declared_default(
                py_type, field_kwargs, prop_schema["default"], metadata=metadata, path=field_path
            )
            default_spec = Field(..., **field_kwargs) if field_name in required_fields else Field(
                default=copy.deepcopy(validated_default), **field_kwargs
            )
            field_definitions[field_name] = (py_type, default_spec)
        elif field_name in required_fields:
            field_definitions[field_name] = (py_type, Field(..., **field_kwargs))
        else:
            field_definitions[field_name] = (py_type, Field(default=_UNSET, **field_kwargs))
    return field_definitions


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

    required_tuple = _parse_required_fields(schema, metadata=metadata, path=path)
    required_fields = set(required_tuple)
    missing_from_properties = tuple(req for req in required_tuple if req not in properties)

    field_definitions = _build_object_field_definitions(
        properties,
        required_fields,
        metadata=metadata,
        path=path,
    )

    extra_policy = "forbid" if additional_props is False else "allow"
    original_schema = copy.deepcopy(dict(schema))

    class _ObjectBase(base_cls):  # type: ignore[valid-type, misc]
        model_config = ConfigDict(extra=extra_policy, strict=True)

        @model_validator(mode="after")
        def _enforce_extra_required(self) -> "_ObjectBase":
            if missing_from_properties:
                extras = self.model_extra or {}
                for req_name in missing_from_properties:
                    if req_name not in extras:
                        raise ValueError(f"Missing required property '{req_name}'")
            return self

    if preserve_root_schema:

        @classmethod  # type: ignore[misc]
        def _preserved_json_schema(cls, *args, **kwargs):
            return copy.deepcopy(original_schema)

        _ObjectBase.model_json_schema = _preserved_json_schema  # type: ignore[assignment]

    try:
        return create_model(model_name, __base__=_ObjectBase, **field_definitions)
    except MCPToolConversionError:
        raise
    except Exception as exc:
        raise MCPToolConversionError(
            f"Failed to compile input model for MCP tool '{metadata.name}' at '{path}': {exc}",
            server_name=metadata.server_name,
            tool_name=metadata.name,
        ) from exc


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


def _is_valid_base64(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        base64.b64decode(value, validate=True)
        return True
    except Exception:
        return False


def _extract_mcp_extra_metadata(item: Mapping[str, Any], handled_keys: frozenset[str]) -> Dict[str, Any]:
    """
    Preserve non-primary MCP metadata (including explicit null-valued metadata such as
    ``annotations: None`` or custom extension fields) on Content extra fields via deep copy,
    while preventing collisions with native Content model fields.
    """
    return {k: copy.deepcopy(v) for k, v in item.items() if k not in handled_keys}


def _convert_embedded_resource_item(item: Mapping[str, Any], res: Mapping[str, Any]) -> Content:
    """Convert an MCP embedded resource block without dropping MIME, description, annotations, or blobs."""
    res_uri = res.get("uri")
    res_mime = res.get("mime_type") or res.get("mimeType")
    raw_desc = res["description"] if "description" in res else item.get("description")
    has_desc = "description" in res or "description" in item
    desc_str = raw_desc if isinstance(raw_desc, str) else None

    extra = _extract_mcp_extra_metadata(
        item,
        frozenset(
            {
                "type", "resource", "file", "file_name", "fileName",
                "mime_type", "mimeType", "description", "text", "uri", "name",
            }
        ),
    )
    res_extra = _extract_mcp_extra_metadata(
        res,
        frozenset(
            {"uri", "blob", "text", "mime_type", "mimeType", "file", "file_name", "fileName", "description", "type", "name"}
        ),
    )
    for k, v in res_extra.items():
        extra.setdefault(k, v)
    if isinstance(res_uri, str):
        extra.setdefault("mcp_resource_uri", res_uri)

    if "blob" in res:
        if _is_valid_base64(res["blob"]):
            return FileContent(
                file=res["blob"],
                mime_type=res_mime if isinstance(res_mime, str) else None,
                file_name=res_uri if isinstance(res_uri, str) else None,
                description=desc_str,
                **extra,
            )
        # Explicitly present null or invalid base64 blob: preserve complete raw block losslessly
        return TextContent(text=json.dumps(dict(item), ensure_ascii=False), mcp_raw_content=copy.deepcopy(dict(item)))

    if isinstance(res.get("text"), str):
        if isinstance(res_mime, str):
            extra.setdefault("mime_type", res_mime)
        if has_desc:
            extra.setdefault("description", copy.deepcopy(raw_desc))
        return TextContent(text=res["text"], **extra)

    if isinstance(res_uri, str):
        return ResourceContent(
            uri=res_uri,
            name=res_uri,
            description=desc_str,
            mime_type=res_mime if isinstance(res_mime, str) else None,
            **extra,
        )

    return TextContent(text=json.dumps(dict(item), ensure_ascii=False), mcp_raw_content=copy.deepcopy(dict(item)))


def _convert_single_raw_item(item: Mapping[str, Any]) -> Content:
    """Convert one normalized MCP content item into a SimpleTool Content model without dropping data."""
    item_type = item.get("type")
    mime_type = item.get("mime_type") or item.get("mimeType")

    if item_type == "text" and isinstance(item.get("text"), str):
        extra = _extract_mcp_extra_metadata(item, frozenset({"type", "text"}))
        return TextContent(text=item["text"], **extra)

    if item_type == "image":
        data = item.get("data")
        if _is_valid_base64(data):
            desc = item.get("description") if isinstance(item.get("description"), str) else None
            extra = _extract_mcp_extra_metadata(
                item, frozenset({"type", "data", "image", "mime_type", "mimeType", "description"})
            )
            return ImageContent(
                image=data,
                mime_type=mime_type if isinstance(mime_type, str) else None,
                description=desc,
                **extra,
            )
        return TextContent(text=json.dumps(dict(item), ensure_ascii=False), mcp_raw_content=copy.deepcopy(dict(item)))

    if item_type == "resource_link" and isinstance(item.get("uri"), str):
        uri = item["uri"]
        name = item.get("name") if isinstance(item.get("name"), str) and item.get("name") else uri
        desc = item.get("description") if isinstance(item.get("description"), str) else None
        extra = _extract_mcp_extra_metadata(
            item, frozenset({"type", "uri", "name", "description", "mime_type", "mimeType"})
        )
        return ResourceContent(
            uri=uri,
            name=name,
            description=desc,
            mime_type=mime_type if isinstance(mime_type, str) else None,
            **extra,
        )

    if item_type == "resource" and isinstance(item.get("resource"), Mapping):
        return _convert_embedded_resource_item(item, item["resource"])

    return TextContent(text=json.dumps(dict(item), ensure_ascii=False), mcp_raw_content=copy.deepcopy(dict(item)))


def _convert_mcp_result_to_content(result: MCPToolResult) -> List[Content]:
    """
    Convert normalized MCPToolResult into SimpleTool Content objects while preserving
    ordering, text, image, resource/file, structured content, errors, and raw metadata.
    """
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
    if result.raw_items:
        for item in result.raw_items:
            contents.append(_convert_single_raw_item(item))
    elif result.text_items:
        for text in result.text_items:
            contents.append(TextContent(text=text))

    if result.structured_content is not None:
        contents.append(
            TextContent(
                text=json.dumps(result.structured_content, ensure_ascii=False),
                mcp_structured_content=copy.deepcopy(result.structured_content),
            )
        )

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
