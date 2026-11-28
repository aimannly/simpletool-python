""" Type definitions for the simpletool package."""
from collections.abc import Mapping
from typing import Union, Type, Optional
from pydantic import BaseModel, model_validator, Field


class SimpleInputModel(BaseModel):
    """Pydantic Input Base class for attributes."""

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        schema = super().model_json_schema(*args, **kwargs)
        # Remove noisy auto-generated titles while preserving field descriptions
        schema.pop('title', None)
        schema.pop('description', None)
        if 'properties' in schema and isinstance(schema['properties'], dict):
            for prop in schema['properties'].values():
                if isinstance(prop, dict):
                    prop.pop('title', None)
        if '$defs' in schema and isinstance(schema['$defs'], dict):
            for def_schema in schema['$defs'].values():
                if isinstance(def_schema, dict):
                    def_schema.pop('title', None)
                    if 'properties' in def_schema and isinstance(def_schema['properties'], dict):
                        for prop in def_schema['properties'].values():
                            if isinstance(prop, dict):
                                prop.pop('title', None)
        return schema

    @model_validator(mode='before')
    @classmethod
    def _convert_camel_to_snake_names(cls, data):
        if not isinstance(data, Mapping):
            return data
        if 'inputSchema' in data:
            converted = dict(data)
            converted['input_schema'] = converted.pop('inputSchema')
            return converted
        return data


class SimpleToolModel(BaseModel):
    name: str
    description: Union[str, None] = None
    input_model: Type[SimpleInputModel]


class SimpleToolResponseModel(BaseModel):
    """
    Response model for the tools endpoint.

    Attributes:
        name (str): The name of the tool.
        description (str): A description of the tool's functionality.
        input_schema (Optional[dict]): The input schema for the tool, if available.
    """
    name: str = Field(
        ...,
        description="Name of the tool",
        pattern="^[a-zA-Z0-9_-]+$",
        max_length=64
    )
    description: str = Field(
        ...,
        description="Description of the tool's functionality",
        max_length=1024
    )
    input_schema: Optional[dict] = Field(None, description="Input schema for the tool, if available")
    output_schema: Optional[dict] = Field(None, description="Output schema for the tool, if available")

    model_config = {
        "json_schema_extra": {
            "example": {
                "name": "example_tool",
                "description": "An example tool for demonstration",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "input": {"type": "string"}
                    }
                },
                "output_schema": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            {
                                "type": "object",
                                "title": "TextContent",
                                "description": "Text content for a message.",
                                "properties": {
                                    "type": {
                                        "const": "text",
                                        "default": "text",
                                        "title": "Type",
                                        "type": "string"
                                    },
                                    "text": {
                                        "title": "Text",
                                        "type": "string"
                                    }
                                },
                                "required": ["text"],
                                "additionalProperties": True,
                            }
                        ]
                    }
                }
            }
        },
        "from_attributes": True  # Enables serialization from other types
    }
