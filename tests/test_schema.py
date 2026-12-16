import pytest
from pydantic import BaseModel, Field, ValidationError

from job_match_agent.chat import JsonObject
from job_match_agent.schema import compact_errors, model_schema, strip_titles


class Flat(BaseModel):
    name: str = Field(description="A name.")
    tags: list[str] = Field(default_factory=list)


class Nested(BaseModel):
    inner: Flat


def test_model_schema_strips_titles() -> None:
    assert model_schema(Flat) == {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "A name."},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name"],
    }


def test_model_schema_refuses_nested_models() -> None:
    with pytest.raises(ValueError, match="^Nested nests other models"):
        model_schema(Nested)


def test_strip_titles_keeps_a_field_named_title() -> None:
    schema: JsonObject = {
        "title": "Model",
        "type": "object",
        "properties": {"title": {"title": "Title", "type": "string"}},
        "required": ["title"],
    }
    assert strip_titles(schema) == {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }


def test_compact_errors_leave_out_input_values() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Nested.model_validate({"inner": {"name": 42, "tags": "SECRET-CV-LINE"}})

    message = compact_errors(exc_info.value)
    assert message == (
        "inner.name: Input should be a valid string; "
        "inner.tags: Input should be a valid list"
    )
    assert "SECRET" not in message


def test_compact_errors_for_invalid_json() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Flat.model_validate_json('{"name": SECRET')

    message = compact_errors(exc_info.value)
    assert message.startswith("Invalid JSON: ")
    assert "SECRET" not in message
