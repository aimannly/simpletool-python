"""
Tests for simpletool.providers.schemas (ToolRegistry -> ToolDefinition bridge).
"""
from typing import Sequence

import pytest
from pydantic import Field

from simpletool import AsyncSimpleTool, SimpleInputModel, SimpleTool, TextContent, ToolRegistry
from simpletool.errors import ToolNotFoundError, ValidationError
from simpletool.providers.schemas import create_tool_definitions


class _WeatherInput(SimpleInputModel):
    city: str = Field(description="City name")


class _WeatherSyncTool(SimpleTool):
    name = "get_weather"
    description = "Get weather for a city"
    input_model = _WeatherInput

    def run(self, arguments: _WeatherInput) -> Sequence[TextContent]:
        return [TextContent(text=f"Sunny in {arguments.city}")]


class _ClockAsyncTool(AsyncSimpleTool):
    name = "get_time"
    description = "Get current time for a city"
    input_model = _WeatherInput

    async def run(self, arguments: _WeatherInput) -> Sequence[TextContent]:
        return [TextContent(text=f"12:00 in {arguments.city}")]


def test_create_tool_definitions_all_and_subset_and_defensive_copy():
    registry = ToolRegistry()
    weather = _WeatherSyncTool()
    clock = _ClockAsyncTool()
    registry.register(weather)
    registry.register(clock)

    all_defs = create_tool_definitions(registry)
    assert [d.name for d in all_defs] == ["get_weather", "get_time"]
    assert all_defs[0].description == "Get weather for a city"
    assert all_defs[0].parameters["properties"]["city"]["description"] == "City name"

    # Mutating returned schema must not mutate stored tool.input_schema
    all_defs[0].parameters["properties"]["city"]["description"] = "MUTATED"
    assert weather.input_schema["properties"]["city"]["description"] == "City name"

    # Subset by exact name preserves requested order
    subset = create_tool_definitions(registry, tool_names=["get_time"])
    assert [d.name for d in subset] == ["get_time"]


def test_create_tool_definitions_errors():
    registry = ToolRegistry()
    with pytest.raises(ValidationError):
        create_tool_definitions("not_a_registry")  # type: ignore[arg-type]

    with pytest.raises(ToolNotFoundError):
        create_tool_definitions(registry, tool_names=["missing"])

    # Malformed empty schema rejected
    weather = _WeatherSyncTool()
    weather.input_schema = {}
    registry.register(weather)
    with pytest.raises(ValidationError, match="input_schema"):
        create_tool_definitions(registry)
