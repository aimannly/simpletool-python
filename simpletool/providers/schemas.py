"""
Bridge converting registered SimpleTool metadata into provider-independent ToolDefinition objects.
"""
from collections.abc import Mapping, Sequence
import copy
from typing import List, Optional

from simpletool.errors import ValidationError
from simpletool.providers.models import ToolDefinition
from simpletool.registry import ToolRegistry


def create_tool_definitions(
    registry: ToolRegistry,
    *,
    tool_names: Optional[Sequence[str]] = None,
) -> List[ToolDefinition]:
    """
    Build independent ToolDefinition objects from a ToolRegistry.

    Args:
        registry: ToolRegistry containing registered SimpleTool / AsyncSimpleTool instances.
        tool_names: Optional exact subset of registered tool names to include (in order).

    Returns:
        List of defensive-copied ToolDefinition objects.

    Raises:
        ValidationError: If registry is invalid or any tool has missing/malformed schema metadata.
        ToolNotFoundError: If any name in ``tool_names`` is not registered.
    """
    if not isinstance(registry, ToolRegistry):
        raise ValidationError(
            "registry",
            f"Expected a ToolRegistry instance, got {type(registry).__name__}",
        )

    if tool_names is not None:
        tools = [registry.get(name) for name in tool_names]
    else:
        tools = registry.list_tools()

    definitions: List[ToolDefinition] = []
    for tool in tools:
        info = copy.deepcopy(tool.info)
        if not isinstance(info, Mapping):
            raise ValidationError("info", f"Tool '{getattr(tool, 'name', tool)}' returned non-mapping info")

        name = info.get("name")
        description = info.get("description")
        input_schema = info.get("input_schema")

        if not isinstance(name, str) or not name.strip():
            raise ValidationError("name", "Tool info must contain a non-empty string 'name'")
        if not isinstance(description, str) or not description.strip():
            raise ValidationError("description", f"Tool '{name}' must define a non-empty string 'description'")
        if not isinstance(input_schema, Mapping) or not input_schema:
            raise ValidationError("input_schema", f"Tool '{name}' has a missing or malformed input_schema")

        try:
            definitions.append(
                ToolDefinition(
                    name=name,
                    description=description,
                    parameters=copy.deepcopy(dict(input_schema)),
                )
            )
        except Exception as exc:
            raise ValidationError(
                "input_schema",
                f"Invalid JSON Schema for tool '{name}': {exc}",
            ) from exc

    return definitions


__all__ = [
    "create_tool_definitions",
]
