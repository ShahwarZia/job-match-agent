"""``gather``: request mode's searches, with a fake model and a fake board."""

import pytest
from fakes import (
    FakeBoard,
    FakeClock,
    FakeModel,
    cut_off_reply,
    reply,
    sample_profile,
    search_call,
    search_result,
)

from job_match_agent.agent import (
    TOOL_REMINDER,
    AgentLimits,
    GatherEvent,
    ModelCallEvent,
    StopEvent,
    ToolCallEvent,
    gather,
    gather_system_prompt,
    profile_text,
)
from job_match_agent.budget import Budget
from job_match_agent.llm import (
    ChatResult,
    OllamaError,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from job_match_agent.tools import SearchTools

pytestmark = pytest.mark.anyio

PROFILE = sample_profile()
REQUEST = "Python developer near Kiel"
LIMITS = AgentLimits(max_model_calls=3)


async def _gather(
    script: list[ChatResult | Exception],
    board: FakeBoard | None = None,
    *,
    seconds: float = 600.0,
    limits: AgentLimits = LIMITS,
) -> tuple[FakeModel, SearchTools, list[GatherEvent], str]:
    clock = FakeClock()
    model = FakeModel(script, clock=clock)
    tools = SearchTools(board or FakeBoard([search_result("A", "B")] * 3))
    events: list[GatherEvent] = []
    stop = await gather(
        model,
        tools,
        PROFILE,
        REQUEST,
        limits=limits,
        budget=Budget(seconds, clock),
        on_event=events.append,
    )
    return model, tools, events, stop


async def test_the_model_searches_until_it_is_done() -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Softwareentwickler")),
        reply("Done."),
    ]
    model, tools, events, stop = await _gather(script)
    assert stop == "model_done"
    first, second = model.received
    assert first.messages == (
        SystemMessage(content=gather_system_prompt(PROFILE)),
        UserMessage(content=REQUEST),
    )
    assert [spec.name for spec in first.tools] == ["search_jobs"]
    assert first.response_format is None
    assert isinstance(second.messages[3], ToolMessage)
    assert second.messages[4] == UserMessage(content=TOOL_REMINDER)
    assert [job.reference_number for job in tools.results[0]] == ["A", "B"]
    assert [type(event) for event in events] == [
        ModelCallEvent,
        ToolCallEvent,
        ModelCallEvent,
        StopEvent,
    ]
    call = events[0]
    assert isinstance(call, ModelCallEvent)
    assert (call.step, call.tool_calls, call.cut_off) == (1, ("search_jobs",), False)
    assert (call.elapsed_s, call.duration_s, call.prompt_tokens) == (10.0, 10.0, 100)
    tool = events[1]
    assert isinstance(tool, ToolCallEvent)
    assert (tool.name, tool.error, tool.repeat) == ("search_jobs", False, False)


async def test_stops_at_the_call_limit() -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Koch")),
        reply("", search_call("Bäcker")),
        reply("", search_call("Maler")),
    ]
    model, tools, events, stop = await _gather(script)
    assert stop == "max_calls"
    assert len(model.received) == 3
    assert len(tools.results) == 2  # the third search hits the search limit
    assert events[-1] == StopEvent(elapsed_s=30.0, reason="max_calls")


async def test_stops_when_the_time_budget_is_spent() -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Koch")),
        reply("Done."),
    ]
    model, _, events, stop = await _gather(script, seconds=10.0)
    assert stop == "time_budget"
    assert len(model.received) == 1
    assert events[-1] == StopEvent(elapsed_s=10.0, reason="time_budget")


async def test_a_spent_budget_makes_no_call() -> None:
    model, tools, events, stop = await _gather([], seconds=0.0)
    assert stop == "time_budget"
    assert model.received == []
    assert tools.results == ()
    assert events == [StopEvent(elapsed_s=0.0, reason="time_budget")]


async def test_a_cut_off_reply_ends_gathering() -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Koch")),
        cut_off_reply(),
    ]
    _, tools, events, stop = await _gather(script)
    assert stop == "cut_off"
    call = events[2]
    assert isinstance(call, ModelCallEvent)
    assert (call.step, call.cut_off, call.tool_calls) == (2, True, ())
    assert (call.prompt_tokens, call.output_tokens) == (3500, 512)
    assert len(tools.results) == 1


async def test_reminder_off() -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Koch")),
        reply("Done."),
    ]
    limits = AgentLimits(max_model_calls=3, tool_reminder=False)
    model, _, _, _ = await _gather(script, limits=limits)
    assert UserMessage(content=TOOL_REMINDER) not in model.received[1].messages


async def test_ollama_errors_propagate() -> None:
    with pytest.raises(OllamaError):
        await _gather([OllamaError("down")])


async def test_repeats_and_errors_are_marked() -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Koch"), search_call("Koch Kiel")),
        reply("", search_call(" koch ")),
        reply("Done."),
    ]
    _, _, events, _ = await _gather(script)
    tools_events = [e for e in events if isinstance(e, ToolCallEvent)]
    assert [(e.step, e.error, e.repeat) for e in tools_events] == [
        (1, False, False),
        (1, True, False),  # the place in what
        (2, False, True),
    ]
    assert tools_events[0].arguments == {"what": "Koch", "where": "Kiel"}
    assert tools_events[0].result_chars > 50


async def test_no_prompt_holds_cv_text() -> None:
    """Request mode sees only the profile: nothing from the CV beyond its
    checked entries, so no name and no contact details."""
    script: list[ChatResult | Exception] = [
        reply("", search_call("Koch")),
        reply("Done."),
    ]
    model, _, _, _ = await _gather(script)
    prompts = [m.content for call in model.received for m in call.messages]
    for marker in ("alex.muster@example.org", "Alex Muster", "<cv>"):
        assert all(marker not in prompt for prompt in prompts)


def test_limits() -> None:
    assert AgentLimits() == AgentLimits(max_model_calls=3, tool_reminder=True)
    with pytest.raises(ValueError, match="max_model_calls"):
        AgentLimits(max_model_calls=0)


def test_gather_prompt_names_terms_and_city() -> None:
    prompt = gather_system_prompt(PROFILE)
    assert "- what: one job title or skill per search, never a place." in prompt
    assert (
        "for example: Softwareentwickler, Python-Entwickler, Backend-Entwickler, "
        "Software Developer, Python Developer." in prompt
    )
    assert (
        "- where: Kiel with radius_km 25, unless the request names another place."
        in prompt
    )
    assert "get_job_details" not in prompt
    assert prompt.endswith(f"<profile>\n{profile_text(PROFILE)}\n</profile>")


def test_gather_prompt_without_city() -> None:
    prompt = gather_system_prompt(PROFILE.model_copy(update={"city": None}))
    assert "- where: the place the request names; the profile names no city." in (
        prompt
    )
