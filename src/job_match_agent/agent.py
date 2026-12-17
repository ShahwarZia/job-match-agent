"""The agent loop: gather jobs with tools, then a report checked by code.

1. Gathering: the model calls tools until it replies without a tool call,
   the call limit is reached, the time left is only the report reserve, or a
   reply is cut off at the token limit.
2. Report: one call without tools, constrained to a JSON schema with one
   item per fetched job. Skipped when no job details were fetched.
3. Facts from code: report items survive only for jobs whose details were
   fetched; title, employer and city come from those details.
"""

import json
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from job_match_agent.llm.chat import (
    ChatModel,
    ChatResult,
    JsonObject,
    Message,
    ReplyCutOffError,
    SystemMessage,
    ToolSpec,
    UserMessage,
)
from job_match_agent.profile.model import Profile, Role
from job_match_agent.schema import compact_errors, model_schema
from job_match_agent.tools.jobs import JobTools
from job_match_agent.tools.results import first_city, is_error_result

# Plain aliases, not ``type`` statements: Pydantic would give a ``type`` alias
# its own $defs entry, and the report schema must stay flat.
Fit = Literal["strong", "partial", "weak"]
StopReason = Literal["model_done", "max_calls", "time_budget", "cut_off"]

# Report bounds, so the report fits num_predict=512 by design: a full item
# (5 + 5 skills of 20 characters, a 100-character reason) is about 115 tokens
# of compact JSON, so 4 items are about 460 (estimated, not measured).
MAX_SKILLS = 5
MAX_SKILL_CHARS = 20
MAX_REASON_CHARS = 100
TOOL_REMINDER = "Call another tool, or reply without a tool call if you have enough."
_FIT_ORDER: dict[Fit, int] = {"strong": 0, "partial": 1, "weak": 2}


class AgentError(Exception):
    """The model's report could not be used."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AgentLimits(_Frozen):
    """Bounds of one run. The last model call is always the report call."""

    max_model_calls: int = Field(default=6, ge=2)
    time_budget_s: float = Field(default=600.0, gt=0)
    report_reserve_s: float = Field(default=120.0, ge=0)
    tool_reminder: bool = True

    @model_validator(mode="after")
    def _reserve_fits_budget(self) -> Self:
        if self.report_reserve_s >= self.time_budget_s:
            raise ValueError("report_reserve_s must be less than time_budget_s")
        return self


DEFAULT_LIMITS = AgentLimits()


# Events. elapsed_s counts from the start of the run.


class ModelCallEvent(_Frozen):
    kind: Literal["model_call"] = "model_call"
    elapsed_s: float
    step: int
    purpose: Literal["gather", "report"]
    duration_s: float
    prompt_tokens: int
    cached_prompt_tokens: int
    output_tokens: int
    tool_calls: tuple[str, ...]
    cut_off: bool  # the reply hit the output token limit; its tool calls are lost


class ToolCallEvent(_Frozen):
    kind: Literal["tool_call"] = "tool_call"
    elapsed_s: float
    step: int
    name: str
    arguments: JsonObject
    error: bool
    repeat: bool  # answered from an earlier result, without a BA call
    result_chars: int


class StopEvent(_Frozen):
    kind: Literal["stop"] = "stop"
    elapsed_s: float
    reason: StopReason


class ReportSkippedEvent(_Frozen):
    """No job details were fetched, so there was no report call."""

    kind: Literal["report_skipped"] = "report_skipped"
    elapsed_s: float


class ReportEvent(_Frozen):
    kind: Literal["report"] = "report"
    elapsed_s: float
    items_kept: int
    refs_dropped: tuple[str, ...]
    refs_missing: tuple[str, ...]  # fetched, but no item kept


AgentEvent = Annotated[
    ModelCallEvent | ToolCallEvent | StopEvent | ReportSkippedEvent | ReportEvent,
    Field(discriminator="kind"),
]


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
    """One ranked job. Title, employer and city come from the BA, not the model."""

    ref: str
    fit: Fit
    title: str
    employer: str
    city: str | None
    matched_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]
    reason: str


class AgentResult(_Frozen):
    items: tuple[ReportItem, ...]
    events: tuple[AgentEvent, ...]
    stop_reason: StopReason
    report_skipped: bool  # no job details were fetched, so no job was rated
    duration_s: float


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


def system_prompt(profile: Profile) -> str:
    """Instructions and the profile, never the CV. Identical in every call, so
    Ollama caches it."""
    place = (
        "- The profile names no city; search where the request says.\n"
        if profile.city is None
        else f"- Search in {profile.city} with radius_km {profile.radius_km}, "
        "unless the request names another place.\n"
    )
    return (
        "You help a job seeker find suitable jobs on the job board of the German "
        "Bundesagentur für Arbeit. You work in a loop: call search_jobs and "
        "get_job_details as often as useful, and every tool result comes back "
        "to you. The tools have limits per run and tell you when one is reached.\n"
        "- Search with these job titles, German first: "
        f"{', '.join(profile.search_terms)}. Use one title per search.\n"
        f"{place}"
        "- Read the details of the most promising jobs before you judge them.\n"
        "- When you have enough information, reply with one short sentence and "
        "no tool call.\n\n"
        "The job seeker's profile:\n"
        f"<profile>\n{profile_text(profile)}\n</profile>"
    )


def report_prompt(schema: JsonObject, jobs: Sequence[tuple[str, str]]) -> str:
    """The request for the report: the schema, and the jobs as (ref, title)."""
    schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    job_lines = "".join(f"\n  - {ref}: {title}" for ref, title in jobs)
    return (
        "Write the report now. Reply only with JSON that follows this schema:\n"
        f"{schema_json}\n"
        f"- One item for each of these jobs, identified by its ref:{job_lines}\n"
        "- fit: strong, partial or weak, judged against the profile. "
        "Best fit first.\n"
        f"- matched_skills and missing_skills: at most {MAX_SKILLS} short "
        "entries each.\n"
        f"- reason: one sentence, at most {MAX_REASON_CHARS} characters."
    )


# The profile in a match run


def profile_text(profile: Profile) -> str:
    """The profile's CV facts for the match prompt, one line per field;
    empty fields are left out. Search terms, city and radius are
    instructions, not facts, so ``system_prompt`` states them itself."""
    languages = (
        entry.language if entry.level is None else f"{entry.language} ({entry.level})"
        for entry in profile.languages
    )
    fields = (
        ("Skills", ", ".join(profile.skills)),
        ("Roles", "; ".join(f"{r.title} ({_years(r)})" for r in profile.roles)),
        ("Education", "; ".join(profile.education)),
        ("Languages", "; ".join(languages)),
    )
    return "\n".join(f"{name}: {value}" for name, value in fields if value)


def _years(role: Role) -> str:
    if role.start_year is None:
        return "ongoing" if role.end_year is None else f"until {role.end_year}"
    end = "today" if role.end_year is None else str(role.end_year)
    return f"{role.start_year} to {end}"


def default_request(profile: Profile) -> str | None:
    """The request when none is given: the search terms in the city. None
    without a city: then the request must name the place."""
    if profile.city is None:
        return None
    *first, last = profile.search_terms
    titles = f"{', '.join(first)} or {last}" if first else last
    return f"Find jobs as {titles} in {profile.city}."


def _ignore(event: AgentEvent) -> None:
    """Default ``on_event``: drop the event."""


async def run_agent(
    model: ChatModel,
    tools: JobTools,
    profile: Profile,
    request: str,
    *,
    limits: AgentLimits = DEFAULT_LIMITS,
    on_event: Callable[[AgentEvent], None] = _ignore,
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    """Run one search for ``request`` and return the checked report.

    The model sees ``profile``, never the CV.

    ``OllamaError`` propagates. Tool problems reach the model as tool
    results. A gathering reply cut off at the token limit ends gathering;
    a cut-off report reply raises ``ReplyCutOffError``. Without fetched job
    details there is no report call. Raises ``AgentError`` if the report is
    not valid JSON for the schema.
    """
    start = clock()
    events: list[AgentEvent] = []
    messages: list[Message] = [
        SystemMessage(content=system_prompt(profile)),
        UserMessage(content=request),
    ]
    model_calls = 0

    def elapsed() -> float:
        return clock() - start

    def emit(event: AgentEvent) -> None:
        events.append(event)
        on_event(event)

    async def call_model(
        purpose: Literal["gather", "report"],
        specs: tuple[ToolSpec, ...],
        response_format: JsonObject | None,
    ) -> ChatResult:
        nonlocal model_calls
        model_calls += 1
        called_at = clock()
        try:
            result = await model.chat(tuple(messages), specs, response_format)
        except ReplyCutOffError as exc:
            # The trace shows the call before the caller decides what to do.
            emit(
                ModelCallEvent(
                    elapsed_s=elapsed(),
                    step=model_calls,
                    purpose=purpose,
                    duration_s=clock() - called_at,
                    prompt_tokens=exc.prompt_tokens,
                    cached_prompt_tokens=exc.cached_prompt_tokens,
                    output_tokens=exc.output_tokens,
                    tool_calls=(),
                    cut_off=True,
                )
            )
            raise
        emit(
            ModelCallEvent(
                elapsed_s=elapsed(),
                step=model_calls,
                purpose=purpose,
                duration_s=clock() - called_at,
                prompt_tokens=result.prompt_tokens,
                cached_prompt_tokens=result.cached_prompt_tokens,
                output_tokens=result.output_tokens,
                tool_calls=tuple(call.name for call in result.message.tool_calls),
                cut_off=False,
            )
        )
        return result

    # 1. Gathering: at most max_model_calls - 1 calls, the last one is the report.
    specs = tools.specs()
    stop_reason: StopReason = "max_calls"
    for step in range(1, limits.max_model_calls):
        if elapsed() >= limits.time_budget_s - limits.report_reserve_s:
            stop_reason = "time_budget"
            break
        reminded = step > 1 and limits.tool_reminder
        if reminded:
            # llama3.2 shows the tool list only inside the last user message.
            messages.append(UserMessage(content=TOOL_REMINDER))
        try:
            result = await call_model("gather", specs, None)
        except ReplyCutOffError:
            # The cut-off reply and its tool calls are lost. Drop the reminder
            # too: the report call never follows one, as after max_calls.
            if reminded:
                messages.pop()
            stop_reason = "cut_off"
            break
        messages.append(result.message)
        if not result.message.tool_calls:
            stop_reason = "model_done"
            break
        for call in result.message.tool_calls:
            repeats_before = tools.repeated_calls
            tool_message = await tools.dispatch(call)
            messages.append(tool_message)
            emit(
                ToolCallEvent(
                    elapsed_s=elapsed(),
                    step=step,
                    name=call.name,
                    arguments=call.arguments,
                    error=is_error_result(tool_message.content),
                    repeat=tools.repeated_calls > repeats_before,
                    result_chars=len(tool_message.content),
                )
            )
    emit(StopEvent(elapsed_s=elapsed(), reason=stop_reason))

    # 2. Report: one item per fetched job, no tools, constrained to the schema.
    jobs = [(ref, details.title) for ref, details in tools.details.items()]
    if not jobs:
        emit(ReportSkippedEvent(elapsed_s=elapsed()))
        return AgentResult(
            items=(),
            events=tuple(events),
            stop_reason=stop_reason,
            report_skipped=True,
            duration_s=elapsed(),
        )
    schema = report_schema([ref for ref, _ in jobs])
    messages.append(UserMessage(content=report_prompt(schema, jobs)))
    result = await call_model("report", (), schema)
    try:
        draft = ReportDraft.model_validate_json(result.message.content)
    except ValidationError as exc:
        raise AgentError(
            f"The model's report is not valid: {compact_errors(exc)}"
        ) from None

    # 3. Facts from code.
    items, dropped, missing = _check_facts(draft, tools)
    emit(
        ReportEvent(
            elapsed_s=elapsed(),
            items_kept=len(items),
            refs_dropped=dropped,
            refs_missing=missing,
        )
    )
    return AgentResult(
        items=items,
        events=tuple(events),
        stop_reason=stop_reason,
        report_skipped=False,
        duration_s=elapsed(),
    )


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
