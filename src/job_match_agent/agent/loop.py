"""The agent loop of request mode: the model turns the request into searches
with ``search_jobs``; the run then fetches and rates every job found.

It ends when the model replies without a tool call, the call limit is
reached, the run's time budget is spent, or a reply is cut off at the token
limit.
"""

from collections.abc import Callable, Sequence

from job_match_agent.agent.events import (
    GatherEvent,
    ModelCallEvent,
    StopEvent,
    StopReason,
    ToolCallEvent,
)
from job_match_agent.agent.limits import AgentLimits
from job_match_agent.agent.prompts import add_reminder, gather_system_prompt
from job_match_agent.budget import Budget
from job_match_agent.llm.chat import (
    ChatModel,
    ChatResult,
    Message,
    ReplyCutOffError,
    SystemMessage,
    ToolCall,
    UserMessage,
)
from job_match_agent.profile.model import Profile
from job_match_agent.tools.results import is_error_result
from job_match_agent.tools.search import SearchTools


def _ignore(event: GatherEvent) -> None:
    """Default ``on_event``: drop the event."""


async def gather(
    model: ChatModel,
    tools: SearchTools,
    profile: Profile,
    request: str,
    *,
    limits: AgentLimits,
    budget: Budget,
    on_event: Callable[[GatherEvent], None] = _ignore,
) -> StopReason:
    """Request mode: the model turns ``request`` into searches, and nothing
    else. At most ``limits.max_model_calls`` calls; a cut-off reply's tool
    calls are lost. The searches' jobs stay in ``tools``.

    The model sees ``profile``, never the CV. ``OllamaError`` propagates.
    Tool problems reach the model as tool results.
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
        duration_s=budget.elapsed() - called_at,
        prompt_tokens=stats.prompt_tokens,
        cached_prompt_tokens=stats.cached_prompt_tokens,
        output_tokens=stats.output_tokens,
        tool_calls=tool_calls,
        cut_off=isinstance(stats, ReplyCutOffError),
    )


async def _run_tool_calls(
    tools: SearchTools,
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
