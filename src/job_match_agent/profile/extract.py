"""Extraction: the one model call that sees the CV, and its prompt and schema.

The model's draft goes through ``check_profile`` before it becomes a profile.
"""

import json

from pydantic import BaseModel, ConfigDict, ValidationError

from job_match_agent.llm.chat import ChatModel, JsonObject, SystemMessage, UserMessage
from job_match_agent.profile.check import check_profile
from job_match_agent.profile.model import (
    DRAFT_BOUNDS,
    Bounds,
    Dropped,
    Profile,
    ProfileDraft,
    ProfileError,
)
from job_match_agent.schema import compact_errors

# A profile is longer than a report; DRAFT_BOUNDS are sized to fit this.
PROFILE_NUM_PREDICT = 1024


# Extraction: the one model call that sees the CV.


def profile_schema(bounds: Bounds = DRAFT_BOUNDS) -> JsonObject:
    """The draft's JSON schema, flat and bounded, for ``format`` and the prompt.

    Built by hand like the report schema: Pydantic would put the nested role
    and language models into ``$defs``.
    """

    def text(max_chars: int) -> JsonObject:
        return {"type": "string", "maxLength": max_chars}

    def nullable(schema: JsonObject) -> JsonObject:
        return {"anyOf": [schema, {"type": "null"}]}

    def array(items: JsonObject, max_items: int) -> JsonObject:
        return {"type": "array", "items": items, "maxItems": max_items}

    def obj(properties: JsonObject) -> JsonObject:
        return {"type": "object", "properties": properties, "required": [*properties]}

    year = nullable({"type": "integer"})
    return obj(
        {
            "search_terms": array(text(bounds.search_term_chars), bounds.search_terms)
            | {"minItems": 1},
            "city": nullable(text(bounds.city_chars)),
            "skills": array(text(bounds.skill_chars), bounds.skills),
            "roles": array(
                obj(
                    {
                        "title": text(bounds.role_title_chars),
                        "start_year": year,
                        "end_year": year,
                    }
                ),
                bounds.roles,
            ),
            "education": array(text(bounds.education_chars), bounds.education),
            "languages": array(
                obj(
                    {
                        "language": text(bounds.language_chars),
                        "level": nullable(text(bounds.level_chars)),
                    }
                ),
                bounds.languages,
            ),
        }
    )


def extraction_system_prompt(cv_text: str) -> str:
    """The instructions and the CV: the only prompt that ever holds the CV."""
    return (
        "You turn a CV into a short profile for a job search on the job board "
        "of the German Bundesagentur für Arbeit.\n"
        "- Copy every value except search_terms word for word from the CV, in "
        "its spelling and language.\n"
        "- Leave out names, contact details, addresses, dates of birth, "
        "nationality and employer names.\n\n"
        f"The CV:\n<cv>\n{cv_text}\n</cv>"
    )


def extraction_prompt(schema: JsonObject, bounds: Bounds = DRAFT_BOUNDS) -> str:
    """The request for the profile, with the schema."""
    schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return (
        "Write the profile now. Reply only with JSON that follows this schema:\n"
        f"{schema_json}\n"
        f"- search_terms: up to {bounds.search_terms} job titles for the search, "
        "German titles first, then English titles that job ads in Germany also "
        "use. Job titles only: never employer, project or product names.\n"
        "- city: the city the job seeker lives in or wants to work in, as in the "
        "CV; null if the CV names none.\n"
        f"- skills: up to {bounds.skills} skills, technologies and methods, as "
        "in the CV.\n"
        f"- roles: up to {bounds.roles} employments, each with its job title "
        "exactly as written in the CV, in the CV's language, without the "
        "employer; start_year and end_year are the years of that employment, as "
        "four-digit years; end_year null if it is ongoing. Projects within a job "
        "are not roles.\n"
        f"- education: up to {bounds.education} degrees, as in the CV: every "
        "degree in the CV, not only the highest.\n"
        f"- languages: up to {bounds.languages} spoken languages: every language "
        "in the CV, including the mother tongue. The language name exactly as "
        "written in the CV, in the CV's language, and the level the CV gives for "
        'that language, exactly as written (for example "mother tongue"); level '
        "null if the CV gives none.\n"
        "Only search_terms are translated. Every other value stays exactly as "
        "written in the CV, in the CV's language."
    )


class Extraction(BaseModel):
    """A checked profile, the dropped entries, and the call's stats. Never
    the reply text: it may quote the CV."""

    model_config = ConfigDict(frozen=True)

    profile: Profile
    dropped: tuple[Dropped, ...]
    duration_s: float
    prompt_tokens: int
    output_tokens: int


async def extract_profile(model: ChatModel, cv_text: str) -> Extraction:
    """One call without tools, constrained to ``profile_schema``; then the
    fact check. Give ``model`` ``PROFILE_NUM_PREDICT``.

    A cut-off reply raises ``ReplyCutOffError``; a reply that is not valid
    JSON for the schema, or leaves no search term, raises ``ProfileError``.
    Neither message contains the reply.
    """
    schema = profile_schema()
    messages = (
        SystemMessage(content=extraction_system_prompt(cv_text)),
        UserMessage(content=extraction_prompt(schema)),
    )
    result = await model.chat(messages, (), schema)
    try:
        draft = ProfileDraft.model_validate_json(result.message.content)
    except ValidationError as exc:
        raise ProfileError(
            f"The model's profile is not valid: {compact_errors(exc)}"
        ) from None
    profile, dropped = check_profile(draft, cv_text)
    return Extraction(
        profile=profile,
        dropped=dropped,
        duration_s=result.duration_s,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
    )
