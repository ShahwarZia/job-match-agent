"""The agent loops.

``gather`` (request mode of a match run): the model turns the request into
searches with ``search_jobs``; the run fetches and rates the jobs.

``run_agent`` (the old flow): gather jobs with tools, then a report checked
by code.

1. Gathering: the model calls tools until it replies without a tool call,
   the call limit is reached, the time left is only the report reserve, or a
   reply is cut off at the token limit.
2. Report: one call without tools, constrained to a JSON schema with one
   item per fetched job. Skipped when no job details were fetched.
3. Facts from code: report items survive only for jobs whose details were
   fetched; title, employer and city come from those details.
4. Language check in code: each item gets the language requirements of its
   untrimmed ad text, compared with the profile's languages.
"""

import time
from collections.abc import Callable, Sequence
from typing import Literal, Protocol

from job_match_agent.agent.events import (
    AgentEvent,
    AgentResult,
    GatherEvent,
    ModelCallEvent,
    ReportEvent,
    ReportSkippedEvent,
    StopEvent,
    StopReason,
    ToolCallEvent,
)
from job_match_agent.agent.limits import (
    DEFAULT_LIMITS,
    AgentLimits,
    report_reserve_reached,
)
from job_match_agent.agent.prompts import (
    add_reminder,
    drop_reminder,
    gather_system_prompt,
    report_prompt,
    system_prompt,
)
from job_match_agent.agent.report import _check_facts, parse_report, report_schema
from job_match_agent.budget import Budget
from job_match_agent.language.check import check_languages
from job_match_agent.llm.chat import (
    ChatModel,
    ChatResult,
    JsonObject,
    Message,
    ReplyCutOffError,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolSpec,
    UserMessage,
)
from job_match_agent.profile.model import Profile
from job_match_agent.tools.jobs import JobTools
from job_match_agent.tools.results import is_error_result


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
        if report_reserve_reached(limits, elapsed()):
            stop_reason = "time_budget"
            break
        reminded = add_reminder(messages, step, limits)
        try:
            result = await call_model("gather", specs, None)
        except ReplyCutOffError:
            # The cut-off reply and its tool calls are lost.
            drop_reminder(messages, reminded)
            stop_reason = "cut_off"
            break
        messages.append(result.message)
        if not result.message.tool_calls:
            stop_reason = "model_done"
            break
        await _run_tool_calls(
            tools, result.message.tool_calls, messages, step, emit, elapsed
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
    draft = parse_report(result.message.content)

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

    # 4. Language check in code, on the untrimmed ad text.
    items = tuple(
        item.model_copy(
            update={
                "languages": check_languages(
                    profile.languages, tools.details[item.ref].description
                )
            }
        )
        for item in items
    )
    return AgentResult(
        items=items,
        events=tuple(events),
        stop_reason=stop_reason,
        report_skipped=False,
        duration_s=elapsed(),
    )


async def gather(
    model: ChatModel,
    tools: Tools,
    profile: Profile,
    request: str,
    *,
    limits: AgentLimits,
    budget: Budget,
    on_event: Callable[[GatherEvent], None] = _ignore,
) -> StopReason:
    """Request mode: the model turns ``request`` into searches, and nothing
    else. At most ``limits.max_model_calls`` calls; it ends when the model
    replies without a tool call, a limit is reached, the time budget is
    spent, or a reply is cut off at the token limit (its tool calls are
    lost). The searches' jobs stay in ``tools``.

    The model sees ``profile``, never the CV. ``OllamaError`` propagates.
    """
    messages: list[Message] = [
        SystemMessage(content=gather_system_prompt(profile)),
        UserMessage(content=request),
    ]
    specs = tools.specs()
    stop_reason: StopReason = "max_calls"
    for step in range(1, limits.max_model_calls + 1):
        if budget.spent():
            stop_reason = "time_budget"
            break
        add_reminder(messages, step, limits)
        called_at = budget.elapsed()
        try:
            result = await model.chat(tuple(messages), specs, None)
        except ReplyCutOffError as exc:
            on_event(_model_call(step, budget, called_at, exc, ()))
            stop_reason = "cut_off"
            break
        calls = tuple(call.name for call in result.message.tool_calls)
        on_event(_model_call(step, budget, called_at, result, calls))
        messages.append(result.message)
        if not result.message.tool_calls:
            stop_reason = "model_done"
            break
        await _run_tool_calls(
            tools, result.message.tool_calls, messages, step, on_event, budget.elapsed
        )
    on_event(StopEvent(elapsed_s=budget.elapsed(), reason=stop_reason))
    return stop_reason


def _model_call(
    step: int,
    budget: Budget,
    called_at: float,
    stats: ChatResult | ReplyCutOffError,
    tool_calls: tuple[str, ...],
) -> ModelCallEvent:
    return ModelCallEvent(
        elapsed_s=budget.elapsed(),
        step=step,
        purpose="gather",
        duration_s=budget.elapsed() - called_at,
        prompt_tokens=stats.prompt_tokens,
        cached_prompt_tokens=stats.cached_prompt_tokens,
        output_tokens=stats.output_tokens,
        tool_calls=tool_calls,
        cut_off=isinstance(stats, ReplyCutOffError),
    )


class Tools(Protocol):
    """What the loop needs of a tool set."""

    @property
    def repeated_calls(self) -> int: ...

    def specs(self) -> tuple[ToolSpec, ...]: ...

    async def dispatch(self, call: ToolCall) -> ToolMessage: ...


async def _run_tool_calls(
    tools: Tools,
    calls: Sequence[ToolCall],
    messages: list[Message],
    step: int,
    emit: Callable[[ToolCallEvent], None],
    elapsed: Callable[[], float],
) -> None:
    """Run the model's tool calls in order. Each result goes to ``messages``
    and gets a ``ToolCallEvent``."""
    for call in calls:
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
