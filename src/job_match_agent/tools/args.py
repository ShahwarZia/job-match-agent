"""The tool's name and its arguments: model, validation and length limits.

The length limits keep CV text out of BA queries.
"""

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from job_match_agent.llm.chat import ToolCall
from job_match_agent.schema import compact_errors

SEARCH_JOBS = "search_jobs"


class _Args(BaseModel):
    """Tool arguments: whitespace is stripped, unknown arguments are ignored.

    ``SearchTools`` tells the model which unknown arguments it ignored, which is
    cheaper on CPU than rejecting the call and spending another model turn.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")


# No docstring on the argument model: Pydantic would copy it into the
# schema as a top-level description, repeating the ToolSpec description.


class SearchJobsArgs(_Args):
    what: str = Field(
        min_length=2,
        max_length=80,
        description=(
            "Job title or skill keywords, e.g. 'Softwareentwickler Python'. "
            "Short search terms only."
        ),
    )
    where: str = Field(
        min_length=2,
        max_length=60,
        description="City or region in Germany, e.g. 'Hamburg'.",
    )
    radius_km: int = Field(
        default=25, ge=0, le=100, description="Search radius around 'where' in km."
    )


class _InvalidArguments(Exception):
    """Tool arguments failed validation. The message is the tool result."""


def _parse[A: _Args](model: type[A], call: ToolCall) -> A:
    """Validate ``call.arguments``; raise ``_InvalidArguments`` with a short text."""
    try:
        return model.model_validate(call.arguments)
    except ValidationError as exc:
        raise _InvalidArguments(
            f"Error: invalid arguments for {call.name}: {compact_errors(exc)}"
        ) from None
