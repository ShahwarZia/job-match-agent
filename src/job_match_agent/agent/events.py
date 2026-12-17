"""What ``gather`` reports: one typed event per model call and tool call,
and why it stopped."""

from typing import Literal

from job_match_agent.base import _Frozen
from job_match_agent.llm.chat import JsonObject

StopReason = Literal["model_done", "max_calls", "time_budget", "cut_off"]


# Events. elapsed_s counts from the start of the run.


class ModelCallEvent(_Frozen):
    kind: Literal["model_call"] = "model_call"
    elapsed_s: float
    step: int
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


GatherEvent = ModelCallEvent | ToolCallEvent | StopEvent
