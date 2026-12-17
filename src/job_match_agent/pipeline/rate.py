"""Rating one job: the schema, the prompts, the call and the checks in code.

One model call per job, without tools. The system message holds the
instructions, the schema and the profile; it is identical for every job, so
Ollama caches it. The user message holds only the job. ``format`` gets the
schema on every call, so Ollama constrains the reply with a grammar.

Facts from code: title, employer and city come from the BA; a matched skill
must be a profile skill; a missing skill must occur in the ad and must not
be a profile skill; the reason is cut at a word boundary. A rating whose
missing skills mostly contradict these checks is marked suspect: live runs
listed profile skills the ad does not ask for as missing and rated the job
weak on that inverted reading.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from job_match_agent.agent.prompts import profile_text
from job_match_agent.base import _Frozen
from job_match_agent.language.check import LanguageCheck
from job_match_agent.llm.chat import (
    ChatModel,
    ChatResult,
    JsonObject,
    ReplyCutOffError,
    SystemMessage,
    UserMessage,
)
from job_match_agent.pipeline.links import ba_link
from job_match_agent.pipeline.prescore import Prescore, Prescored, ad_text
from job_match_agent.profile.model import Profile
from job_match_agent.schema import compact_errors
from job_match_agent.text import normalize, phrase_pattern
from job_match_agent.tools.results import job_city

Fit = Literal["strong", "partial", "weak"]
FIT_ORDER: dict[Fit, int] = {"strong": 0, "partial": 1, "weak": 2}

# Rating bounds, so the reply fits num_predict 256 by design. The worst case
# (fit "partial", 5 matched skills of 40 characters as stored, 5 missing
# skills of 20, a reason of 160) is 557 characters of compact JSON and 630
# pretty-printed, about 210 tokens at 3 characters per token (estimated, not
# measured).
RATING_NUM_PREDICT = 256
MAX_SKILLS = 5
MAX_MISSING_CHARS = 20
SCHEMA_REASON_CHARS = 160  # in the schema: the grammar would cut mid-word
MAX_REASON_CHARS = 100  # cut in code, at a word boundary
RATE_DESCRIPTION_CHARS = 3000


class CallStats(_Frozen):
    duration_s: float
    prompt_tokens: int
    cached_prompt_tokens: int
    output_tokens: int


class RatedJob(_Frozen):
    """One rated job. Title, employer and city come from the BA, the skills
    are checked in code, the language checks come from the run."""

    ref: str
    title: str
    employer: str
    city: str | None
    link: str  # the BA's page of the job
    external_url: str | None  # the employer's own page, as the BA gives it
    prescore: Prescore
    fit: Fit
    matched_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]
    missing_dropped: int  # missing skills the checks dropped
    rating_suspect: bool  # the missing skills contradict the checks
    reason: str
    languages: tuple[LanguageCheck, ...] = ()


@dataclass(frozen=True)
class Rated:
    job: RatedJob
    stats: CallStats


@dataclass(frozen=True)
class Skipped:
    """The reply could not be used; the job is left unrated, the run goes on."""

    ref: str
    reason: str  # never the reply text
    stats: CallStats


class _Draft(BaseModel):
    """The reply as the model writes it. The schema the model reads is
    ``rating_schema``, built by hand."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    fit: Fit
    matched_skills: list[str]
    missing_skills: list[str]
    reason: str


def rating_schema(skills: Sequence[str]) -> JsonObject:
    """Flat, by hand. ``matched_skills`` can name only the profile's skills
    exactly as stored; without profile skills it must stay empty."""
    names: list[JsonValue] = [*dict.fromkeys(skills)]  # an enum must not repeat
    matched: JsonObject = (
        {
            "type": "array",
            "items": {"type": "string", "enum": names},
            "maxItems": MAX_SKILLS,
        }
        if names
        else {"type": "array", "items": {"type": "string"}, "maxItems": 0}
    )
    return {
        "type": "object",
        "properties": {
            "fit": {"type": "string", "enum": ["strong", "partial", "weak"]},
            "matched_skills": matched,
            "missing_skills": {
                "type": "array",
                "items": {"type": "string", "maxLength": MAX_MISSING_CHARS},
                "maxItems": MAX_SKILLS,
            },
            "reason": {"type": "string", "maxLength": SCHEMA_REASON_CHARS},
        },
        "required": ["fit", "matched_skills", "missing_skills", "reason"],
    }


def rating_system_prompt(profile: Profile, schema: JsonObject) -> str:
    """Instructions, schema and profile: the same for every job of a run."""
    schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return (
        "You rate how well one job ad fits a job seeker's profile. Each message "
        "holds one ad. Reply only with JSON that follows this schema:\n"
        f"{schema_json}\n"
        "- fit: strong if the profile covers the ad's main requirements, partial "
        "if it covers some, weak if it covers few. A job built on another main "
        "technology or trade than the profile's is weak, even with a similar "
        "title.\n"
        f"- matched_skills: at most {MAX_SKILLS} profile skills the ad asks "
        "for, written exactly as in the schema. The ad may name them "
        "differently, for example in German.\n"
        f"- missing_skills: at most {MAX_SKILLS} skills the ad requires that "
        "are not in the profile, written as in the ad; never list a profile "
        "skill.\n"
        "- reason: one short sentence in English.\n\n"
        "The job seeker's profile:\n"
        f"<profile>\n{profile_text(profile)}\n</profile>"
    )


def rating_prompt(item: Prescored) -> str:
    """One job: title, employer, city and the description, cut."""
    details = item.ad.details
    description = details.description or ""
    if len(description) > RATE_DESCRIPTION_CHARS:
        description = description[: RATE_DESCRIPTION_CHARS - 1] + "…"
    lines = [
        f"Title: {details.title}",
        f"Employer: {details.employer}",
        f"City: {job_city(details, item.ad.place) or 'not given'}",
        f"<ad>\n{description}\n</ad>",
    ]
    return "\n".join(lines)


async def rate_job(
    model: ChatModel,
    system: str,
    schema: JsonObject,
    item: Prescored,
    skills: Sequence[str],
) -> Rated | Skipped:
    """One call for one job. A cut-off or invalid reply skips the job;
    ``OllamaError`` and other errors propagate."""
    messages = (
        SystemMessage(content=system),
        UserMessage(content=rating_prompt(item)),
    )
    ref = item.ad.ref
    try:
        result = await model.chat(messages, (), schema)
    except ReplyCutOffError as exc:
        stats = CallStats(
            duration_s=exc.duration_s,
            prompt_tokens=exc.prompt_tokens,
            cached_prompt_tokens=exc.cached_prompt_tokens,
            output_tokens=exc.output_tokens,
        )
        return Skipped(ref, "cut off at the token limit", stats)
    stats = _stats(result)
    try:
        draft = _Draft.model_validate_json(result.message.content)
    except ValidationError as exc:
        return Skipped(ref, f"invalid reply: {compact_errors(exc)}", stats)
    return Rated(_checked(draft, item, skills), stats)


def _stats(result: ChatResult) -> CallStats:
    return CallStats(
        duration_s=result.duration_s,
        prompt_tokens=result.prompt_tokens,
        cached_prompt_tokens=result.cached_prompt_tokens,
        output_tokens=result.output_tokens,
    )


# Facts from code


def _checked(draft: _Draft, item: Prescored, skills: Sequence[str]) -> RatedJob:
    details = item.ad.details
    missing = check_missing(draft.missing_skills, ad_text(item.ad), skills)
    return RatedJob(
        ref=item.ad.ref,
        title=details.title,
        employer=details.employer,
        city=job_city(details, item.ad.place),
        link=ba_link(item.ad.ref),
        external_url=details.external_url,
        prescore=item.prescore,
        fit=draft.fit,
        matched_skills=matched_skills(draft.matched_skills, skills),
        missing_skills=missing.kept,
        missing_dropped=len(draft.missing_skills) - len(missing.kept),
        rating_suspect=is_suspect(missing),
        reason=cut_reason(draft.reason),
    )


def matched_skills(written: Sequence[str], skills: Sequence[str]) -> tuple[str, ...]:
    """Profile skills only, each once, at most ``MAX_SKILLS``: a second guard
    behind the schema's enum."""
    known = set(skills)
    kept = dict.fromkeys(skill for skill in written if skill in known)
    return tuple(kept)[:MAX_SKILLS]


@dataclass(frozen=True)
class MissingCheck:
    kept: tuple[str, ...]
    distinct: int  # distinct written skills, repeats and empty ones left out
    contradicted: int  # distinct ones that are profile skills or not in the ad


def check_missing(
    written: Sequence[str], text: str, skills: Sequence[str]
) -> MissingCheck:
    """Each written skill, cut to ``MAX_MISSING_CHARS``, kept only if it
    occurs in the ad as a whole phrase and is not a profile skill; each once,
    at most ``MAX_SKILLS``. Repeats count neither as kept nor as
    contradicted."""
    plain = normalize(text)
    profile = {normalize(skill) for skill in skills}
    seen: set[str] = set()
    kept: list[str] = []
    for skill in written[:MAX_SKILLS]:
        cut = skill[:MAX_MISSING_CHARS].strip()
        key = normalize(cut)
        if not key or key in seen:
            continue
        seen.add(key)
        if key not in profile and phrase_pattern(cut).search(plain):
            kept.append(cut)
    return MissingCheck(tuple(kept), len(seen), len(seen) - len(kept))


def is_suspect(check: MissingCheck) -> bool:
    """The model's missing skills contradict the checks: at least 2 and more
    than half of them are profile skills or absent from the ad, so the fit
    may rest on an inverted reading of the ad."""
    return check.contradicted >= 2 and 2 * check.contradicted > check.distinct


def cut_reason(reason: str) -> str:
    """At most ``MAX_REASON_CHARS``, cut at a word boundary with "…"."""
    if len(reason) <= MAX_REASON_CHARS:
        return reason
    head = reason[: MAX_REASON_CHARS - 1]
    space = head.rfind(" ")
    if not reason[len(head)].isspace() and space > 0:
        head = head[:space]  # drop the word the cut went through
    return head.rstrip(" ,;:") + "…"
