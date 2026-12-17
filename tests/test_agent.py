from collections.abc import Callable, Sequence
from typing import Any

import httpx
import pytest
from fakes import (
    FakeClock,
    FakeModel,
    cut_off_reply,
    details_call,
    reply,
    report_item,
    report_reply,
    sample_profile,
    search_call,
)
from jobsuche_client import JobsucheClient
from pydantic import ValidationError

from job_match_agent.agent import (
    DEFAULT_LIMITS,
    MAX_REASON_CHARS,
    TOOL_REMINDER,
    AgentError,
    AgentEvent,
    AgentLimits,
    AgentResult,
    ModelCallEvent,
    ReportEvent,
    ReportSkippedEvent,
    StopEvent,
    ToolCallEvent,
    profile_text,
    report_prompt,
    report_schema,
    run_agent,
    system_prompt,
)
from job_match_agent.llm import (
    AssistantMessage,
    ChatResult,
    ContextOverflowError,
    OllamaError,
    ReplyCutOffError,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from job_match_agent.tools import JobTools

pytestmark = pytest.mark.anyio

# Any: raw, untyped fixture JSON (see load_fixture in conftest.py).
Loader = Callable[[str], dict[str, Any]]
Handler = Callable[[httpx.Request], httpx.Response]

PROFILE = sample_profile()
REQUEST = "Python developer near Kiel"
# The first four refs of ba/search_v6_arbeit.json. The mock serves
# ba/details_v4.json (REF1's details) for every details request.
REF1, REF2, REF3, REF4 = (
    "13645-283946-S",
    "10001-1004060594-S",
    "10001-1004060379-S",
    "12362-CR047206_6620CS-S",
)
REF1_TITLE = "Softwareentwickler / Test Engineer C++ und Python (m/w/d)"


def ba_router(
    load_fixture: Loader, requests: list[httpx.Request] | None = None
) -> Handler:
    """Serve the recorded BA fixtures; record each request in ``requests``."""

    def route(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        if request.url.path.endswith("/pc/v6/jobs"):
            return httpx.Response(200, json=load_fixture("ba/search_v6_arbeit.json"))
        return httpx.Response(200, json=load_fixture("ba/details_v4.json"))

    return route


async def run(
    load_fixture: Loader,
    script: Sequence[ChatResult | Exception],
    *,
    limits: AgentLimits = DEFAULT_LIMITS,
    clock: FakeClock | None = None,
    requests: list[httpx.Request] | None = None,
) -> tuple[AgentResult, FakeModel, list[AgentEvent], JobTools]:
    """Run the agent against a scripted model and the recorded BA fixtures."""
    clock = clock or FakeClock()
    model = FakeModel(script, clock=clock)
    seen: list[AgentEvent] = []
    transport = httpx.MockTransport(ba_router(load_fixture, requests))
    async with JobsucheClient(transport=transport, max_retries=0) as client:
        tools = JobTools(client)
        result = await run_agent(
            model,
            tools,
            PROFILE,
            REQUEST,
            limits=limits,
            on_event=seen.append,
            clock=clock,
        )
    return result, model, seen, tools


# 1. A full run


async def test_full_run(load_fixture: Loader) -> None:
    result, model, seen, tools = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1), details_call(REF2)),
            reply("I have enough."),
            report_reply(report_item(REF2, "partial"), report_item(REF1, "strong")),
        ],
    )

    assert result.stop_reason == "model_done"
    assert [event.kind for event in result.events] == [
        "model_call",
        "tool_call",
        "model_call",
        "tool_call",
        "tool_call",
        "model_call",
        "stop",
        "model_call",
        "report",
    ]
    assert seen == list(result.events)
    assert result.duration_s == 40.0

    first, second, third, report = model.received
    # First call: stable system message with the profile, then the request.
    assert first.messages == (
        SystemMessage(content=system_prompt(PROFILE)),
        UserMessage(content=REQUEST),
    )
    assert first.tools == tools.specs()
    assert first.response_format is None
    # Tool results are appended, then the reminder before the next call.
    assert second.messages[2] == AssistantMessage(tool_calls=(search_call(),))
    search_result = second.messages[3]
    assert isinstance(search_result, ToolMessage)
    assert search_result.tool_name == "search_jobs"
    assert search_result.content.startswith('{"total":27,')
    assert second.messages[4:] == (UserMessage(content=TOOL_REMINDER),)
    assert [type(m) for m in third.messages[5:]] == [
        AssistantMessage,
        ToolMessage,
        ToolMessage,
        UserMessage,
    ]
    assert third.messages[-1] == UserMessage(content=TOOL_REMINDER)
    # Report call: no tools, the schema of the fetched jobs in fetch order, no
    # reminder before the report request. The mock serves REF1's details (and
    # so its title) for every ref.
    assert report.tools == ()
    assert report.response_format == report_schema([REF1, REF2])
    assert report.messages[-2] == AssistantMessage(content="I have enough.")
    assert report.messages[-1] == UserMessage(
        content=report_prompt(
            report_schema([REF1, REF2]), [(REF1, REF1_TITLE), (REF2, REF1_TITLE)]
        )
    )

    # Facts from code, best fit first.
    assert result.report_skipped is False
    assert [(item.ref, item.fit) for item in result.items] == [
        (REF1, "strong"),
        (REF2, "partial"),
    ]
    assert result.items[0].title == REF1_TITLE
    assert result.items[0].employer == "Cs2 ITEC"
    assert result.items[0].city == "Kiel"


async def test_language_check_reads_the_untrimmed_ad(load_fixture: Loader) -> None:
    details = load_fixture("ba/details_v4.json")  # a copy; the file stays as is
    details["stellenangebotsBeschreibung"] += (
        "\n" + "Wir bieten viel. " * 100 + "\nSehr gute Französischkenntnisse (C1)"
    )
    search = load_fixture("ba/search_v6_arbeit.json")

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pc/v6/jobs"):
            return httpx.Response(200, json=search)
        return httpx.Response(200, json=details)

    model = FakeModel(
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            reply("Done."),
            report_reply(report_item(REF1, "strong")),
        ],
        clock=FakeClock(),
    )
    transport = httpx.MockTransport(route)
    async with JobsucheClient(transport=transport, max_retries=0) as client:
        tools = JobTools(client)
        result = await run_agent(model, tools, PROFILE, REQUEST, clock=FakeClock())

    # The model saw the description cut to 1,500 characters, without French.
    tool_result = model.received[2].messages[6]
    assert isinstance(tool_result, ToolMessage)
    assert "Französisch" not in tool_result.content
    (item,) = result.items
    assert [
        (c.language, c.required_level, c.your_level, c.verdict) for c in item.languages
    ] == [
        ("German", "B2", "B2", "ok"),
        ("English", "B2", "C1", "ok"),
        ("French", "C1", None, "gap"),
    ]
    # The report schema the model fills is unchanged: no languages in it.
    assert "languages" not in str(report_schema([REF1]))


async def test_event_details(load_fixture: Loader) -> None:
    result, _, _, _ = await run(
        load_fixture,
        [
            reply("", search_call(), details_call("12345-1-S")),
            reply("", details_call(REF1)),
            reply("Done."),
            report_reply(report_item(REF1)),
        ],
    )

    (
        call1,
        search_event,
        bad_ref,
        call2,
        details_event,
        call3,
        stop,
        report_call,
        report,
    ) = result.events
    assert call1 == ModelCallEvent(
        elapsed_s=10.0,
        step=1,
        purpose="gather",
        duration_s=10.0,
        prompt_tokens=100,
        cached_prompt_tokens=50,
        output_tokens=20,
        tool_calls=("search_jobs", "get_job_details"),
        cut_off=False,
    )
    assert isinstance(search_event, ToolCallEvent)
    assert search_event.arguments == {"what": "Python", "where": "Kiel"}
    assert search_event.error is False
    assert search_event.result_chars > 100
    assert isinstance(bad_ref, ToolCallEvent)
    assert (bad_ref.step, bad_ref.name, bad_ref.arguments, bad_ref.error) == (
        1,
        "get_job_details",
        {"ref": "12345-1-S"},
        True,
    )
    assert isinstance(call2, ModelCallEvent)
    assert call2.tool_calls == ("get_job_details",)
    assert isinstance(details_event, ToolCallEvent)
    assert (details_event.step, details_event.error) == (2, False)
    assert isinstance(call3, ModelCallEvent) and call3.tool_calls == ()
    assert stop == StopEvent(elapsed_s=30.0, reason="model_done")
    assert isinstance(report_call, ModelCallEvent)
    assert (report_call.step, report_call.purpose) == (4, "report")
    assert report == ReportEvent(
        elapsed_s=40.0, items_kept=1, refs_dropped=(), refs_missing=()
    )


async def test_repeats_from_a_live_run(load_fixture: Loader) -> None:
    """A live run: one search twice, then the details of one ref three times."""
    requests: list[httpx.Request] = []
    same_search = ToolCall(
        name="search_jobs",
        arguments={"where": "Kiel", "radius_km": "25", "what": "Python"},
    )
    result, model, _, tools = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", same_search),
            reply("", details_call(REF1)),
            reply("", details_call(REF1)),
            reply("", details_call(REF1)),
            report_reply(report_item(REF1)),
        ],
        requests=requests,
    )

    # The BA got one search and one details request.
    assert len(requests) == 2
    assert requests[0].url.path.endswith("/pc/v6/jobs")
    assert "/pc/v4/jobdetails/" in requests[1].url.path
    tool_events = [e for e in result.events if isinstance(e, ToolCallEvent)]
    assert [(e.repeat, e.error) for e in tool_events] == [
        (False, False),
        (True, False),
        (False, False),
        (True, False),
        (True, False),
    ]
    assert tools.repeated_calls == 3
    assert result.stop_reason == "max_calls"
    # Each repeat note names the refs not fetched yet.
    report_messages = model.received[-1].messages
    notes = [m.content for m in report_messages if isinstance(m, ToolMessage)]
    assert notes[1] == (
        "Note: the results of this search were already returned earlier in this "
        "conversation. Refs not fetched yet: 13645-283946-S, 10001-1004060594-S, "
        "10001-1004060379-S, 12362-CR047206_6620CS-S, 10001-1004028442-S. "
        "Next: call get_job_details with one of them, search with other words, "
        "or reply without a tool call if you have enough."
    )
    details_note = (
        "Note: the details of 13645-283946-S were already returned earlier in this "
        "conversation. Refs not fetched yet: 10001-1004060594-S, "
        "10001-1004060379-S, 12362-CR047206_6620CS-S, 10001-1004028442-S, "
        "12362-TR301444_1530CS2-S. Next: call get_job_details with one of them, "
        "search with other words, or reply without a tool call if you have enough."
    )
    assert notes[3:] == [details_note, details_note]
    assert [item.ref for item in result.items] == [REF1]


async def test_reminder_off(load_fixture: Loader) -> None:
    _, model, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            reply("Done."),
            report_reply(report_item(REF1)),
        ],
        limits=AgentLimits(tool_reminder=False),
    )

    for received in model.received:
        assert UserMessage(content=TOOL_REMINDER) not in received.messages


# 2. Stop reasons


async def test_stops_when_model_replies_without_tool_call(load_fixture: Loader) -> None:
    result, model, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            reply("Done."),
            report_reply(report_item(REF1)),
        ],
    )

    assert result.stop_reason == "model_done"
    assert [event.kind for event in result.events][-4:] == [
        "model_call",
        "stop",
        "model_call",
        "report",
    ]
    assert len(model.received) == 4


async def test_stops_at_max_model_calls(load_fixture: Loader) -> None:
    result, model, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            report_reply(report_item(REF1)),
        ],
        limits=AgentLimits(max_model_calls=3),
    )

    assert result.stop_reason == "max_calls"
    assert len(model.received) == 3
    report = model.received[-1]
    assert report.tools == ()
    assert isinstance(report.messages[-2], ToolMessage)  # no reminder before it
    assert [item.ref for item in result.items] == [REF1]


async def test_stops_when_only_the_report_reserve_is_left(
    load_fixture: Loader,
) -> None:
    clock = FakeClock()
    result, model, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            report_reply(report_item(REF1)),
        ],
        limits=AgentLimits(time_budget_s=100.0, report_reserve_s=85.0),
        clock=clock,
    )

    # 10 s per call: the third gathering call would start at 20 s >= 100 - 85.
    assert result.stop_reason == "time_budget"
    assert len(model.received) == 3
    assert model.received[-1].tools == ()
    stop = result.events[-3]
    assert stop == StopEvent(elapsed_s=20.0, reason="time_budget")
    assert [item.ref for item in result.items] == [REF1]


async def test_cut_off_reply_ends_gathering(load_fixture: Loader) -> None:
    requests: list[httpx.Request] = []
    result, model, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1), details_call(REF2)),
            cut_off_reply(),
            report_reply(report_item(REF2, "partial"), report_item(REF1)),
        ],
        requests=requests,
    )

    assert result.stop_reason == "cut_off"
    cut_off, stop, report_call, report = result.events[5:]
    assert cut_off == ModelCallEvent(
        elapsed_s=30.0,
        step=3,
        purpose="gather",
        duration_s=10.0,
        prompt_tokens=3500,
        cached_prompt_tokens=3000,
        output_tokens=512,
        tool_calls=(),
        cut_off=True,
    )
    assert stop == StopEvent(elapsed_s=30.0, reason="cut_off")
    assert isinstance(report_call, ModelCallEvent)
    assert (report_call.purpose, report_call.cut_off) == ("report", False)
    assert isinstance(report, ReportEvent)
    # Only the earlier calls reached the BA: one search, two details.
    assert len(requests) == 3
    # The cut-off call got the reminder; the report call follows a tool result.
    gather3, report_received = model.received[2:]
    assert gather3.messages[-1] == UserMessage(content=TOOL_REMINDER)
    assert report_received.messages[:-1] == gather3.messages[:-1]
    assert isinstance(report_received.messages[-2], ToolMessage)
    assert report_received.response_format == report_schema([REF1, REF2])
    assert [(item.ref, item.fit) for item in result.items] == [
        (REF1, "strong"),
        (REF2, "partial"),
    ]


async def test_cut_off_first_call_skips_the_report(load_fixture: Loader) -> None:
    result, model, _, _ = await run(load_fixture, [cut_off_reply()])

    assert len(model.received) == 1  # no report call
    assert result.events == (
        ModelCallEvent(
            elapsed_s=10.0,
            step=1,
            purpose="gather",
            duration_s=10.0,
            prompt_tokens=3500,
            cached_prompt_tokens=3000,
            output_tokens=512,
            tool_calls=(),
            cut_off=True,
        ),
        StopEvent(elapsed_s=10.0, reason="cut_off"),
        ReportSkippedEvent(elapsed_s=10.0),
    )
    assert result.stop_reason == "cut_off"
    assert result.report_skipped is True
    assert result.items == ()


async def test_cut_off_report_reply_propagates(load_fixture: Loader) -> None:
    clock = FakeClock()
    model = FakeModel(
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            reply("Done."),
            cut_off_reply(),
        ],
        clock=clock,
    )
    seen: list[AgentEvent] = []
    transport = httpx.MockTransport(ba_router(load_fixture))
    async with JobsucheClient(transport=transport, max_retries=0) as client:
        with pytest.raises(ReplyCutOffError, match="cut off at the token limit"):
            await run_agent(
                model,
                JobTools(client),
                PROFILE,
                REQUEST,
                on_event=seen.append,
                clock=clock,
            )

    # The trace shows the cut-off report call before the error.
    assert seen[-1] == ModelCallEvent(
        elapsed_s=40.0,
        step=4,
        purpose="report",
        duration_s=10.0,
        prompt_tokens=3500,
        cached_prompt_tokens=3000,
        output_tokens=512,
        tool_calls=(),
        cut_off=True,
    )


# 3. The report and facts from code


def test_report_schema_for_two_fetched_refs() -> None:
    skills = {
        "type": "array",
        "maxItems": 5,
        "items": {"type": "string", "maxLength": 20},
    }
    assert report_schema(["13645-283946-S", "10001-1004060594-S"]) == {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "ref": {
                            "type": "string",
                            "enum": ["13645-283946-S", "10001-1004060594-S"],
                        },
                        "fit": {
                            "type": "string",
                            "enum": ["strong", "partial", "weak"],
                        },
                        "matched_skills": skills,
                        "missing_skills": skills,
                        "reason": {"type": "string", "maxLength": 100},
                    },
                    "required": [
                        "ref",
                        "fit",
                        "matched_skills",
                        "missing_skills",
                        "reason",
                    ],
                },
            }
        },
        "required": ["items"],
    }


def test_report_prompt_for_two_fetched_jobs() -> None:
    jobs = [
        ("13645-283946-S", "Softwareentwickler / Test Engineer C++ und Python (m/w/d)"),
        ("10001-1004060594-S", "Software Architekt (m/w/d)"),
    ]
    schema = report_schema([ref for ref, _ in jobs])

    assert report_prompt(schema, jobs) == (
        "Write the report now. Reply only with JSON that follows this schema:\n"
        '{"type":"object","properties":{"items":{"type":"array","items":'
        '{"properties":{"ref":{"type":"string","enum":["13645-283946-S",'
        '"10001-1004060594-S"]},"fit":{"enum":["strong","partial","weak"],'
        '"type":"string"},"matched_skills":{"items":{"maxLength":20,'
        '"type":"string"},"maxItems":5,"type":"array"},"missing_skills":'
        '{"items":{"maxLength":20,"type":"string"},"maxItems":5,"type":"array"},'
        '"reason":{"maxLength":100,"type":"string"}},"required":["ref","fit",'
        '"matched_skills","missing_skills","reason"],"type":"object"},'
        '"minItems":2,"maxItems":2}},"required":["items"]}\n'
        "- One item for each of these jobs, identified by its ref:\n"
        "  - 13645-283946-S: "
        "Softwareentwickler / Test Engineer C++ und Python (m/w/d)\n"
        "  - 10001-1004060594-S: Software Architekt (m/w/d)\n"
        "- fit: strong, partial or weak, judged against the profile. "
        "Best fit first.\n"
        "- matched_skills and missing_skills: at most 5 short entries each.\n"
        "- reason: one sentence, at most 100 characters."
    )


async def test_no_report_call_without_fetched_jobs(load_fixture: Loader) -> None:
    result, model, _, _ = await run(
        load_fixture, [reply("", search_call()), reply("Done.")]
    )

    assert len(model.received) == 2  # no report call
    assert result.events[-2:] == (
        StopEvent(elapsed_s=20.0, reason="model_done"),
        ReportSkippedEvent(elapsed_s=20.0),
    )
    assert result.report_skipped is True
    assert result.items == ()
    assert result.duration_s == 20.0


def test_system_prompt_holds_the_profile() -> None:
    assert system_prompt(PROFILE) == (
        "You help a job seeker find suitable jobs on the job board of the German "
        "Bundesagentur für Arbeit. You work in a loop: call search_jobs and "
        "get_job_details as often as useful, and every tool result comes back "
        "to you. The tools have limits per run and tell you when one is reached.\n"
        "- Search with these job titles, German first: Softwareentwickler, "
        "Python-Entwickler, Backend-Entwickler, Software Developer, Python "
        "Developer. Use one title per search.\n"
        "- Search in Kiel with radius_km 25, unless the request names another "
        "place.\n"
        "- Read the details of the most promising jobs before you judge them.\n"
        "- When you have enough information, reply with one short sentence and "
        "no tool call.\n\n"
        "The job seeker's profile:\n"
        f"<profile>\n{profile_text(PROFILE)}\n</profile>"
    )


def test_system_prompt_without_city() -> None:
    prompt = system_prompt(PROFILE.model_copy(update={"city": None}))
    assert (
        "Use one title per search.\n"
        "- The profile names no city; search where the request says.\n"
        "- Read the details"
    ) in prompt


async def test_no_prompt_holds_cv_text(load_fixture: Loader) -> None:
    """Match runs see only the profile: nothing from the CV beyond its
    checked entries, so no name and no contact details."""
    _, model, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            reply("Done."),
            report_reply(report_item(REF1)),
        ],
    )

    prompts = [m.content for call in model.received for m in call.messages]
    assert len(model.received) == 4
    for marker in ("alex.muster@example.org", "Alex Muster", "<cv>"):
        assert all(marker not in prompt for prompt in prompts)


async def test_unknown_and_repeated_refs_are_dropped(load_fixture: Loader) -> None:
    result, _, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            reply("Done."),
            report_reply(
                report_item(REF1),
                report_item("99999-1-S"),  # invented
                report_item(REF2),  # found, but details never read
                report_item(REF1, "weak"),  # repeated
            ),
        ],
    )

    assert [item.ref for item in result.items] == [REF1]
    assert result.items[0].fit == "strong"
    assert result.events[-1] == ReportEvent(
        elapsed_s=40.0,
        items_kept=1,
        refs_dropped=("99999-1-S", REF2, REF1),
        refs_missing=(),
    )


async def test_fetched_refs_missing_from_the_report(load_fixture: Loader) -> None:
    result, _, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1), details_call(REF2)),
            reply("Done."),
            report_reply(report_item(REF1), report_item(REF1, "weak")),  # REF1 twice
        ],
    )

    assert [item.ref for item in result.items] == [REF1]
    assert result.events[-1] == ReportEvent(
        elapsed_s=40.0, items_kept=1, refs_dropped=(REF1,), refs_missing=(REF2,)
    )


async def test_long_values_are_cut(load_fixture: Loader) -> None:
    long_reason = "Strong Python background, " * 10
    result, _, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", details_call(REF1)),
            reply("Done."),
            report_reply(
                report_item(
                    f"  {REF1} ",
                    matched=[
                        "Python",
                        "A very long skill name here",
                        "C",
                        "D",
                        "E",
                        "F",
                    ],
                    missing=["Rust"] * 7,
                    reason=long_reason,
                )
            ),
        ],
    )

    (item,) = result.items
    assert item.ref == REF1
    assert item.matched_skills == ("Python", "A very long skill n…", "C", "D", "E")
    assert item.missing_skills == ("Rust",) * 5
    assert len(item.reason) == MAX_REASON_CHARS
    assert item.reason.endswith("…")
    assert long_reason.startswith(item.reason[:-1])


async def test_sorted_by_fit_keeping_model_order(load_fixture: Loader) -> None:
    result, _, _, _ = await run(
        load_fixture,
        [
            reply("", search_call()),
            reply("", *(details_call(ref) for ref in (REF1, REF2, REF3, REF4))),
            reply("Done."),
            report_reply(
                report_item(REF1, "weak"),
                report_item(REF2, "strong"),
                report_item(REF3, "partial"),
                report_item(REF4, "strong"),
            ),
        ],
    )

    assert [(item.ref, item.fit) for item in result.items] == [
        (REF2, "strong"),
        (REF4, "strong"),
        (REF3, "partial"),
        (REF1, "weak"),
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            "Here is my report: CV-MARKER",
            "^The model's report is not valid: Invalid JSON",
        ),
        (
            '{"items": [{"ref": "1", "fit": "CV-MARKER", "matched_skills": [], '
            '"missing_skills": [], "reason": "x"}]}',
            "^The model's report is not valid: items.0.fit: Input should be "
            "'strong', 'partial' or 'weak'$",
        ),
        ('{"jobs": []}', "^The model's report is not valid: items: Field required$"),
    ],
)
async def test_invalid_report_raises_agent_error(
    load_fixture: Loader, content: str, message: str
) -> None:
    script = [
        reply("", search_call()),
        reply("", details_call(REF1)),
        reply("Done."),
        reply(content),
    ]
    with pytest.raises(AgentError, match=message) as exc_info:
        await run(load_fixture, script)

    assert "CV-MARKER" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


# 4. Model errors propagate


async def test_ollama_error_in_gathering_propagates(load_fixture: Loader) -> None:
    with pytest.raises(OllamaError, match="Cannot connect"):
        await run(load_fixture, [OllamaError("Cannot connect to Ollama")])


async def test_context_overflow_in_report_propagates(load_fixture: Loader) -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call()),
        reply("", details_call(REF1)),
        reply("Done."),
        ContextOverflowError("too long"),
    ]
    with pytest.raises(ContextOverflowError):
        await run(load_fixture, script)


# 5. Defaults and limits


async def test_defaults_use_the_real_clock(load_fixture: Loader) -> None:
    model = FakeModel([reply("Done.")])
    transport = httpx.MockTransport(ba_router(load_fixture))
    async with JobsucheClient(transport=transport, max_retries=0) as client:
        result = await run_agent(model, JobTools(client), PROFILE, REQUEST)

    assert result.stop_reason == "model_done"
    assert 0 <= result.duration_s < 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_model_calls": 1},
        {"time_budget_s": 0},
        {"report_reserve_s": -1},
        {"time_budget_s": 100, "report_reserve_s": 100},
    ],
)
def test_limits_are_validated(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        AgentLimits.model_validate(kwargs)
