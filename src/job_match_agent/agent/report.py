"""The report: its schema, the model's draft, and the fact check in code.

Report items survive only for jobs whose details were fetched; title,
employer and city come from those details.
"""

from collections.abc import Sequence
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from job_match_agent.base import _Frozen
from job_match_agent.language.check import LanguageCheck
from job_match_agent.llm.chat import JsonObject
from job_match_agent.schema import compact_errors, model_schema
from job_match_agent.tools.jobs import JobTools
from job_match_agent.tools.results import first_city

# Plain aliases, not ``type`` statements: Pydantic would give a ``type`` alias
# its own $defs entry, and the report schema must stay flat.
Fit = Literal["strong", "partial", "weak"]

# Report bounds, so the report fits num_predict=512 by design: a full item
# (5 + 5 skills of 20 characters, a 100-character reason) is about 115 tokens
# of compact JSON, so 4 items are about 460 (estimated, not measured).
MAX_SKILLS = 5
MAX_SKILL_CHARS = 20
MAX_REASON_CHARS = 100
_FIT_ORDER: dict[Fit, int] = {"strong": 0, "partial": 1, "weak": 2}


class AgentError(Exception):
    """The model's report could not be used."""


# The report as the model writes it. No docstring: Pydantic would put it into
# the schema the model reads. Its length limits are in the schema only
# (json_schema_extra); longer values are cut in code, not rejected.
class DraftItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    ref: str
    fit: Fit
    matched_skills: list[str] = Field(
        json_schema_extra={
            "maxItems": MAX_SKILLS,
            "items": {"type": "string", "maxLength": MAX_SKILL_CHARS},
        }
    )
    missing_skills: list[str] = Field(
        json_schema_extra={
            "maxItems": MAX_SKILLS,
            "items": {"type": "string", "maxLength": MAX_SKILL_CHARS},
        }
    )
    reason: str = Field(json_schema_extra={"maxLength": MAX_REASON_CHARS})


class ReportDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    items: list[DraftItem]


class ReportItem(_Frozen):
    """One ranked job. Title, employer and city come from the BA, not the
    model; the language checks come from code (step 4 of ``run_agent``)."""

    ref: str
    fit: Fit
    title: str
    employer: str
    city: str | None
    matched_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]
    reason: str
    languages: tuple[LanguageCheck, ...] = ()


def report_schema(refs: Sequence[str]) -> JsonObject:
    """The ``ReportDraft`` schema for exactly one item per ref in ``refs``.

    Ollama turns ``format`` into a grammar, so the model can use only these
    refs and must write one item per job (it could still repeat a ref).
    """
    item = model_schema(DraftItem)
    properties = cast(JsonObject, item["properties"])  # an object schema's fields
    properties["ref"] = {"type": "string", "enum": list(refs)}
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": item,
                "minItems": len(refs),
                "maxItems": len(refs),
            }
        },
        "required": ["items"],
    }


def parse_report(content: str) -> ReportDraft:
    """The model's report as a draft. Raises ``AgentError`` if it is not
    valid JSON for the schema; the message leaves out input values."""
    try:
        return ReportDraft.model_validate_json(content)
    except ValidationError as exc:
        raise AgentError(
            f"The model's report is not valid: {compact_errors(exc)}"
        ) from None


def _check_facts(
    draft: ReportDraft, tools: JobTools
) -> tuple[tuple[ReportItem, ...], tuple[str, ...], tuple[str, ...]]:
    """Keep items for fetched jobs, add facts from the BA, sort by fit.

    Unknown and repeated refs are dropped. Each kept ref is a distinct key of
    ``tools.details``, so at most ``max_details`` items survive. Returns the
    kept items, the dropped refs, and the fetched refs without a kept item.
    """
    kept: list[ReportItem] = []
    dropped: list[str] = []
    for item in draft.items:
        details = tools.details.get(item.ref)
        if details is None or any(k.ref == item.ref for k in kept):
            dropped.append(item.ref)
            continue
        kept.append(
            ReportItem(
                ref=item.ref,
                fit=item.fit,
                title=details.title,
                employer=details.employer,
                city=first_city(details),
                matched_skills=_cut_skills(item.matched_skills),
                missing_skills=_cut_skills(item.missing_skills),
                reason=_cut(item.reason, MAX_REASON_CHARS),
            )
        )
    kept_refs = {item.ref for item in kept}
    missing = tuple(ref for ref in tools.details if ref not in kept_refs)
    kept.sort(key=lambda item: _FIT_ORDER[item.fit])  # stable: model order per fit
    return tuple(kept), tuple(dropped), missing


def _cut_skills(skills: list[str]) -> tuple[str, ...]:
    return tuple(_cut(skill, MAX_SKILL_CHARS) for skill in skills[:MAX_SKILLS])


def _cut(text: str, limit: int) -> str:
    """``text`` shortened to ``limit`` characters, marked with an ellipsis."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"
