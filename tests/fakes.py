"""Test doubles for the agent and the CLI: a scripted model, a fake job board
and a fake clock."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

from jobsuche_client import JobDetails, JobsucheError, JobSummary, SearchResult

from job_match_agent.llm import (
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
BA_FIXTURES = Path(__file__).parent / "fixtures" / "ba"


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


# The job board


def _fixture(name: str) -> str:
    return (BA_FIXTURES / name).read_text(encoding="utf-8")


_SEARCH = SearchResult.model_validate_json(_fixture("search_v6_arbeit.json"))
_DETAILS = JobDetails.model_validate_json(_fixture("details_v4.json"))


def job(ref: str, title: str | None = None) -> JobSummary:
    """A search hit from the recorded fixture, with its own ref and title."""
    return _SEARCH.jobs[0].model_copy(
        update={"reference_number": ref, "title": title or f"Job {ref}"}
    )


def search_result(*refs: str, total: int | None = None) -> SearchResult:
    """A search result with one hit per ref, in this order."""
    return _SEARCH.model_copy(
        update={
            "jobs": [job(ref) for ref in refs],
            "total": len(refs) if total is None else total,
        }
    )


def ad(ref: str, title: str | None = None, description: str | None = "") -> JobDetails:
    """A job ad from the recorded fixture, with its own ref, title and text."""
    return _DETAILS.model_copy(
        update={
            "reference_number": ref,
            "title": title or f"Job {ref}",
            "description": description,
        }
    )


def board_error(status_code: int | None = 503) -> JobsucheError:
    return JobsucheError(status_code, "https://example.invalid/")


@dataclass(frozen=True)
class SearchCall:
    what: str | None
    where: str | None
    radius_km: int | None
    size: int


class FakeBoard:
    """``JobBoard`` that answers searches in script order and details by ref.

    A ref without a scripted ad gets ``ad(ref)``. Each call advances ``clock``
    (if given) by ``seconds_per_call``.
    """

    def __init__(
        self,
        searches: Sequence[SearchResult | JobsucheError] = (),
        ads: Mapping[str, JobDetails | JobsucheError] | None = None,
        *,
        clock: FakeClock | None = None,
        seconds_per_call: float = 1.0,
    ) -> None:
        self._searches = list(searches)
        self._ads = dict(ads or {})
        self._clock = clock
        self._seconds_per_call = seconds_per_call
        self.searched: list[SearchCall] = []
        self.fetched: list[str] = []

    async def search(
        self,
        what: str | None = None,
        where: str | None = None,
        *,
        radius_km: int | None = None,
        size: int = 25,
    ) -> SearchResult:
        self.searched.append(SearchCall(what, where, radius_km, size))
        self._tick()
        answer = self._searches.pop(0)
        if isinstance(answer, JobsucheError):
            raise answer
        return answer

    async def details(self, reference_number: str) -> JobDetails:
        self.fetched.append(reference_number)
        self._tick()
        answer = self._ads.get(reference_number, ad(reference_number))
        if isinstance(answer, JobsucheError):
            raise answer
        return answer

    def _tick(self) -> None:
        if self._clock is not None:
            self._clock.advance(self._seconds_per_call)


# The model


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


def rating_reply(
    fit: str = "strong",
    *,
    matched: Sequence[str] = ("Python",),
    missing: Sequence[str] = (),
    reason: str = "Good match.",
    prompt_tokens: int = 1500,
) -> ChatResult:
    """A scripted rating reply for one job."""
    content = {
        "fit": fit,
        "matched_skills": list(matched),
        "missing_skills": list(missing),
        "reason": reason,
    }
    return reply(json.dumps(content), prompt_tokens=prompt_tokens)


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
