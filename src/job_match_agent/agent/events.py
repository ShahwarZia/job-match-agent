"""What a run reports: one typed event per step, and the run's result."""

from typing import Annotated, Literal

from pydantic import Field

from job_match_agent.agent.report import ReportItem
from job_match_agent.base import _Frozen
from job_match_agent.llm.chat import JsonObject

StopReason = Literal["model_done", "max_calls", "time_budget", "cut_off"]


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


GatherEvent = ModelCallEvent | ToolCallEvent | StopEvent  # what ``gather`` emits

AgentEvent = Annotated[
    ModelCallEvent | ToolCallEvent | StopEvent | ReportSkippedEvent | ReportEvent,
    Field(discriminator="kind"),
]


class AgentResult(_Frozen):
    items: tuple[ReportItem, ...]
    events: tuple[AgentEvent, ...]
    stop_reason: StopReason
    report_skipped: bool  # no job details were fetched, so no job was rated
    duration_s: float
