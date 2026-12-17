"""The agent loop: gather jobs with tools, then a report checked by code.

1. Gathering: the model calls tools until it replies without a tool call,
   the call limit is reached, the time left is only the report reserve, or a
   reply is cut off at the token limit.
2. Report: one call without tools, constrained to a JSON schema with one
   item per fetched job. Skipped when no job details were fetched.
3. Facts from code: report items survive only for jobs whose details were
   fetched; title, employer and city come from those details.
"""

import time
from collections.abc import Callable
from typing import Literal

from pydantic import ValidationError

from job_match_agent.agent.events import (
    AgentEvent,
    AgentResult,
    ModelCallEvent,
    ReportEvent,
    ReportSkippedEvent,
    StopEvent,
    StopReason,
    ToolCallEvent,
)
from job_match_agent.agent.limits import DEFAULT_LIMITS, AgentLimits
from job_match_agent.agent.prompts import TOOL_REMINDER, report_prompt, system_prompt
from job_match_agent.agent.report import (
    AgentError,
    ReportDraft,
    _check_facts,
    report_schema,
)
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
from job_match_agent.profile.model import Profile
from job_match_agent.schema import compact_errors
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
