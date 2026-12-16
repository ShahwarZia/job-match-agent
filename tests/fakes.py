"""Test doubles for the agent and the CLI: a scripted model and a fake clock."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

from job_match_agent.chat import (
    AssistantMessage,
    ChatResult,
    JsonObject,
    Message,
    ReplyCutOffError,
    ToolCall,
    ToolSpec,
)
from job_match_agent.profile import Profile, load_profile

SAMPLES = Path(__file__).parent.parent / "samples"
SAMPLE_CV = SAMPLES / "cv_sample.md"
SAMPLE_PROFILE = SAMPLES / "profile_sample.json"


def sample_profile() -> Profile:
    """The hand-written profile of the fictional Alex Muster."""
    return load_profile(SAMPLE_PROFILE)


class FakeClock:
    """A monotonic clock that only moves when told to."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass(frozen=True)
class Received:
    """What one ``chat`` call received."""

    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    response_format: JsonObject | None


class FakeModel:
    """``ChatModel`` that plays back scripted replies or raises scripted errors.

    Each call advances ``clock`` (if given) by ``seconds_per_call``.
    """

    def __init__(
        self,
        script: Sequence[ChatResult | Exception],
        *,
        clock: FakeClock | None = None,
        seconds_per_call: float = 10.0,
    ) -> None:
        self._script = list(script)
        self._clock = clock
        self._seconds_per_call = seconds_per_call
        self.received: list[Received] = []
        self.closed = False

    async def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_format: JsonObject | None = None,
    ) -> ChatResult:
        self.received.append(Received(tuple(messages), tuple(tools), response_format))
        if self._clock is not None:
            self._clock.advance(self._seconds_per_call)
        reply = self._script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.closed = True


def reply(content: str = "", *calls: ToolCall, prompt_tokens: int = 100) -> ChatResult:
    """A scripted model reply with text and/or tool calls."""
    return ChatResult(
        message=AssistantMessage(content=content, tool_calls=calls),
        done_reason="stop",
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=prompt_tokens // 2,
        output_tokens=20,
        duration_s=10.0,
    )


def draft_reply(profile: Profile) -> ChatResult:
    """A scripted extraction reply: ``profile`` as the model writes it."""
    fields = profile.model_dump(exclude={"version", "radius_km"})
    return reply(json.dumps(fields, ensure_ascii=False))


def cut_off_reply() -> ReplyCutOffError:
    """A scripted reply that hit num_predict: the model raises this error."""
    return ReplyCutOffError(
        "Reply from llama3.2:3b was cut off at the token limit "
        "(done_reason 'length', num_predict=512, num_ctx=8192)",
        duration_s=10.0,
        prompt_tokens=3500,
        cached_prompt_tokens=3000,
        output_tokens=512,
    )


def search_call(what: str = "Python", where: str = "Kiel") -> ToolCall:
    return ToolCall(name="search_jobs", arguments={"what": what, "where": where})


def details_call(ref: str) -> ToolCall:
    return ToolCall(name="get_job_details", arguments={"ref": ref})


def report_reply(*items: JsonObject) -> ChatResult:
    """A scripted report reply: ``{"items": [...]}`` as the message content."""
    return reply(json.dumps({"items": list(items)}))


def report_item(
    ref: str,
    fit: str = "strong",
    *,
    matched: Sequence[str] = ("Python",),
    missing: Sequence[str] = (),
    reason: str = "Good match.",
) -> JsonObject:
    return {
        "ref": ref,
        "fit": fit,
        "matched_skills": list(matched),
        "missing_skills": list(missing),
        "reason": reason,
    }
