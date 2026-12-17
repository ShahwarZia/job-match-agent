"""JSON schemas and validation messages for the model.

Schemas go to the model as tool parameters and inside prompts, so they are
kept flat and free of the ``title`` keys Pydantic adds.
"""

from pydantic import BaseModel, JsonValue, ValidationError

from job_match_agent.llm.chat import JsonObject


def model_schema(model: type[BaseModel]) -> JsonObject:
    """``model``'s JSON schema without titles. Nested models are refused.

    A nested model would appear as ``$defs``/``$ref``. Flat schemas are easier
    for a small model to read, and Ollama's support for ``$ref`` in ``format``
    is unverified.
    """
    schema = model.model_json_schema()
    if "$defs" in schema:
        raise ValueError(
            f"{model.__name__} nests other models; build its schema from flat parts"
        )
    return strip_titles(schema)


def strip_titles(schema: JsonObject) -> JsonObject:
    """Drop the ``title`` keys Pydantic adds; they only cost prompt tokens.

    Keys inside ``properties`` are field names, so a field called ``title``
    is kept.
    """
    out: JsonObject = {}
    for key, value in schema.items():
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _without_titles(sub) for name, sub in value.items()}
        elif key != "title":
            out[key] = _without_titles(value)
    return out


def _without_titles(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return strip_titles(value)
    if isinstance(value, list):
        return [_without_titles(item) for item in value]
    return value


def compact_errors(exc: ValidationError) -> str:
    """``field: message; ...`` without the input values.

    Input values are left out because they may quote the model's output,
    which may quote the CV.
    """
    return "; ".join(error_lines(exc))


def error_lines(exc: ValidationError) -> list[str]:
    """One ``field: message`` per error, without the input values."""
    return [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        if error["loc"]
        else error["msg"]
        for error in exc.errors(include_url=False)
    ]
