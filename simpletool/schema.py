"""
JSON Schema utilities for SimpleTool.
"""
from typing import Any
from pydantic import BaseModel
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode


class NoTitleDescriptionJsonSchema(GenerateJsonSchema):
    """A specialized JSON schema generator that removes title and description fields."""

    @classmethod
    def _strip_titles_and_descriptions(cls, json_schema: dict[str, Any]) -> dict[str, Any]:
        """Recursively strip title and description keys from a JSON schema dictionary."""
        json_schema.pop("title", None)
        json_schema.pop("description", None)

        properties = json_schema.get("properties")
        if isinstance(properties, dict):
            for prop in properties.values():
                if isinstance(prop, dict):
                    prop.pop("title", None)
                    prop.pop("description", None)

        defs = json_schema.get("$defs")
        if isinstance(defs, dict):
            for def_schema in defs.values():
                if isinstance(def_schema, dict):
                    cls._strip_titles_and_descriptions(def_schema)

        return json_schema

    def generate(self, schema: Any, mode: JsonSchemaMode = "validation") -> dict[str, Any]:
        """
        Generate JSON schema for a Pydantic CoreSchema or BaseModel class.

        Supports both Pydantic v2's ``Model.model_json_schema(schema_generator=...)``
        protocol (where ``schema`` is a ``CoreSchema`` dict) and direct legacy calls
        ``NoTitleDescriptionJsonSchema().generate(MyModel)``.
        """
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            json_schema = schema.model_json_schema(mode=mode)
            return self._strip_titles_and_descriptions(json_schema)

        json_schema = super().generate(schema, mode=mode)
        return self._strip_titles_and_descriptions(json_schema)
