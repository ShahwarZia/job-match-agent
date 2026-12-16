import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from jobsuche_client import JobsucheClient
from pydantic import ValidationError

from job_match_agent.chat import JsonObject, ToolCall, ToolMessage
from job_match_agent.tools import (
    JobDetailsArgs,
    JobTools,
    SearchJobsArgs,
    is_error_result,
)

pytestmark = pytest.mark.anyio

# Any: raw, untyped fixture JSON (see load_fixture in conftest.py).
Loader = Callable[[str], dict[str, Any]]
Handler = Callable[[httpx.Request], httpx.Response]

DETAILS_REF = "13645-283946-S"  # in details_v4.json and first in the search list
# ba/search_v6_arbeit.json lists these refs first, in this order:
# 13645-283946-S, 10001-1004060594-S, 10001-1004060379-S,
# 12362-CR047206_6620CS-S, 10001-1004028442-S, 12362-TR301444_1530CS2-S, ...
SEARCH_REPEAT = (
    "Note: the results of this search were already returned earlier "
    "in this conversation."
)


def fixture_router(load_fixture: Loader, search: str = "search_v6_arbeit") -> Handler:
    """Serve ``ba/<search>.json`` for searches and ``ba/details_v4.json`` else."""

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pc/v6/jobs"):
            return httpx.Response(200, json=load_fixture(f"ba/{search}.json"))
        return httpx.Response(200, json=load_fixture("ba/details_v4.json"))

    return route


def make_tools(
    handler: Handler,
    *,
    max_searches: int = 2,
    max_details: int = 4,
    max_description_chars: int = 1500,
) -> tuple[JobTools, JobsucheClient, list[httpx.Request]]:
    """Tools over a client whose transport records requests and calls ``handler``.

    ``max_retries=0``: the client's retry backoff would sleep for real.
    """
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = JobsucheClient(transport=httpx.MockTransport(record), max_retries=0)
    tools = JobTools(
        client,
        max_searches=max_searches,
        max_details=max_details,
        max_description_chars=max_description_chars,
    )
    return tools, client, requests


def search(what: str = "Python", where: str = "Kiel", **extra: str | int) -> ToolCall:
    arguments: JsonObject = {"what": what, "where": where}
    arguments.update(extra)
    return ToolCall(name="search_jobs", arguments=arguments)


def details(ref: str = DETAILS_REF) -> ToolCall:
    return ToolCall(name="get_job_details", arguments={"ref": ref})


def parse(message: ToolMessage) -> Any:  # Any: parsed JSON tool result.
    return json.loads(message.content)


# 1. Tool specs


async def test_specs_shape() -> None:
    async with JobsucheClient() as client:
        specs = JobTools(client).specs()

    assert [spec.name for spec in specs] == ["search_jobs", "get_job_details"]
    search_spec, details_spec = specs
    assert search_spec.description == (
        "Search the job board of the Bundesagentur für Arbeit (Germany). "
        "Returns at most 10 jobs as JSON: {total, jobs: [{ref, title, employer, "
        "city}]}. At most 2 calls per run."
    )
    assert details_spec.description == (
        "Get the ad of one job found by search_jobs, by its ref. Returns JSON: "
        "{ref, title, employer, city, description, truncated}. The description "
        "is cut to 1500 characters. At most 4 calls per run."
    )
    fields = SearchJobsArgs.model_fields
    assert search_spec.parameters == {
        "type": "object",
        "properties": {
            "what": {
                "type": "string",
                "minLength": 2,
                "maxLength": 80,
                "description": fields["what"].description,
            },
            "where": {
                "type": "string",
                "minLength": 2,
                "maxLength": 60,
                "description": fields["where"].description,
            },
            "radius_km": {
                "type": "integer",
                "minimum": 0,
                "maximum": 100,
                "default": 25,
                "description": fields["radius_km"].description,
            },
        },
        "required": ["what", "where"],
    }
    assert details_spec.parameters == {
        "type": "object",
        "properties": {
            "ref": {
                "type": "string",
                "minLength": 1,
                "description": JobDetailsArgs.model_fields["ref"].description,
            },
        },
        "required": ["ref"],
    }
    for spec in specs:
        assert '"title"' not in json.dumps(spec.parameters)
    for model in (SearchJobsArgs, JobDetailsArgs):
        assert all(field.description for field in model.model_fields.values())


async def test_specs_state_the_configured_limits() -> None:
    async with JobsucheClient() as client:
        tools = JobTools(
            client,
            max_searches=1,
            max_details=3,
            max_results=5,
            max_description_chars=800,
        )
        search_spec, details_spec = tools.specs()

    assert search_spec.description == (
        "Search the job board of the Bundesagentur für Arbeit (Germany). "
        "Returns at most 5 jobs as JSON: {total, jobs: [{ref, title, employer, "
        "city}]}. At most 1 call per run."
    )
    assert details_spec.description == (
        "Get the ad of one job found by search_jobs, by its ref. Returns JSON: "
        "{ref, title, employer, city, description, truncated}. The description "
        "is cut to 800 characters. At most 3 calls per run."
    )


async def test_specs_stay_the_same_as_calls_are_used(load_fixture: Loader) -> None:
    tools, client, _ = make_tools(fixture_router(load_fixture))
    before = tools.specs()
    async with client:
        await tools.dispatch(search())
        await tools.dispatch(details())

    assert tools.specs() == before


# 2. search_jobs


async def test_search_caps_results_and_records_refs(load_fixture: Loader) -> None:
    raw = load_fixture("ba/search_v6_arbeit.json")
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        message = await tools.dispatch(search(" Python Entwickler ", "Kiel"))

    assert message.tool_name == "search_jobs"
    result = parse(message)
    assert result["total"] == 27
    assert len(result["jobs"]) == 10
    assert result["jobs"][0] == {
        "ref": DETAILS_REF,
        "title": "Softwareentwickler / Test Engineer C++ und Python (m/w/d)",
        "employer": "Cs2 ITEC",
        "city": "Kiel",
    }
    first_ten = [job["referenznummer"] for job in raw["ergebnisliste"][:10]]
    assert [job["ref"] for job in result["jobs"]] == first_ten
    assert tools.seen_refs == tuple(first_ten)
    assert dict(requests[0].url.params) == {
        "was": "Python Entwickler",
        "wo": "Kiel",
        "umkreis": "25",
        "angebotsart": "1",
        "page": "1",
        "size": "10",
    }
    assert message.content == json.dumps(
        result, ensure_ascii=False, separators=(",", ":")
    )


async def test_second_search_does_not_duplicate_refs(load_fixture: Loader) -> None:
    tools, client, _ = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search())
        first = tools.seen_refs
        await tools.dispatch(search("Data", "Kiel"))

    assert tools.seen_refs == first


async def test_empty_search(load_fixture: Loader) -> None:
    tools, client, _ = make_tools(fixture_router(load_fixture, "search_empty"))
    async with client:
        message = await tools.dispatch(search("Xylophonbauer", "Kiel"))

    assert parse(message) == {"total": 0, "jobs": []}
    assert tools.seen_refs == ()


async def test_job_without_city(load_fixture: Loader) -> None:
    raw = load_fixture("ba/search_v6_arbeit.json")
    raw["ergebnisliste"][0]["stellenlokationen"] = [{"adresse": {"plz": "24103"}}]
    tools, client, _ = make_tools(lambda request: httpx.Response(200, json=raw))
    async with client:
        message = await tools.dispatch(search())

    assert parse(message)["jobs"][0]["city"] is None


async def test_radius_as_string_is_accepted(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        message = await tools.dispatch(search(radius_km="50"))

    assert message.content.startswith('{"total":27,')
    assert requests[0].url.params["umkreis"] == "50"


async def test_unknown_arguments_are_ignored_with_a_note(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        message = await tools.dispatch(search(page=2, sort="date"))

    note, body = message.content.split("\n", 1)
    assert note == "Note: ignored unknown arguments: page, sort."
    assert json.loads(body)["total"] == 27
    assert requests[0].url.params["page"] == "1"  # the ignored page=2 was not used


@pytest.mark.parametrize(
    "arguments",
    [
        {"where": "Kiel", "radius_km": "25", "what": "Python Entwickler"},
        {"what": "  python   ENTWICKLER ", "where": "KIEL"},
        {"what": "Python\tEntwickler", "where": "Kiel", "radius_km": 25},
    ],
)
async def test_repeated_search_does_not_reach_the_ba(
    load_fixture: Loader, arguments: JsonObject
) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search("Python Entwickler", "Kiel"))
        repeat = await tools.dispatch(ToolCall(name="search_jobs", arguments=arguments))
        other = await tools.dispatch(search("Data", "Kiel"))

    assert repeat.content == (
        "Note: the results of this search were already returned earlier in this "
        "conversation. Refs not fetched yet: 13645-283946-S, 10001-1004060594-S, "
        "10001-1004060379-S, 12362-CR047206_6620CS-S, 10001-1004028442-S. "
        "Next: call get_job_details with one of them, search with other words, "
        "or reply without a tool call if you have enough."
    )
    # The repeat took no search slot: the second of two still reached the BA.
    assert other.content.startswith('{"total":27,')
    assert len(requests) == 2
    assert (tools.job_board_calls, tools.repeated_calls) == (2, 1)


async def test_search_with_another_radius_is_not_a_repeat(
    load_fixture: Loader,
) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search())
        message = await tools.dispatch(search(radius_km=50))

    assert message.content.startswith('{"total":27,')
    assert len(requests) == 2


async def test_repeat_check_comes_before_the_limit_check(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture), max_searches=1)
    async with client:
        await tools.dispatch(search())
        message = await tools.dispatch(search())

    # No search slot is left, so the hint offers no new search.
    assert message.content == (
        "Note: the results of this search were already returned earlier in this "
        "conversation. Refs not fetched yet: 13645-283946-S, 10001-1004060594-S, "
        "10001-1004060379-S, 12362-CR047206_6620CS-S, 10001-1004028442-S. "
        "Next: call get_job_details with one of them, "
        "or reply without a tool call if you have enough."
    )
    assert len(requests) == 1


async def test_failed_search_is_not_remembered(load_fixture: Loader) -> None:
    succeed = fixture_router(load_fixture)
    failures = [httpx.Response(503)]

    def handler(request: httpx.Request) -> httpx.Response:
        return failures.pop() if failures else succeed(request)

    tools, client, requests = make_tools(handler)
    async with client:
        failed = await tools.dispatch(search())
        retried = await tools.dispatch(search())
        repeat = await tools.dispatch(search())

    assert failed.content == "Error: the job board returned HTTP 503."
    assert retried.content.startswith('{"total":27,')
    # Both search slots are used: the repeat is answered before the limit check.
    assert repeat.content.startswith(f"{SEARCH_REPEAT} Refs not fetched yet: ")
    assert len(requests) == 2
    assert (tools.job_board_calls, tools.job_board_errors) == (2, 1)
    assert tools.repeated_calls == 1  # the retry after the failure is no repeat


# 3. get_job_details


async def test_details_trimmed_and_full_details_kept(load_fixture: Loader) -> None:
    raw = load_fixture("ba/details_v4.json")
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search())
        message = await tools.dispatch(details())

    assert message.tool_name == "get_job_details"
    result = parse(message)
    full = raw["stellenangebotsBeschreibung"]
    assert len(full) == 2145
    assert result == {
        "ref": DETAILS_REF,
        "title": "Softwareentwickler / Test Engineer C++ und Python (m/w/d)",
        "employer": "Cs2 ITEC",
        "city": "Kiel",
        "description": full[:1500],
        "truncated": True,
    }
    assert tools.details[DETAILS_REF].description == full
    assert "/pc/v4/jobdetails/" in requests[1].url.path


async def test_details_not_truncated_when_short_enough(load_fixture: Loader) -> None:
    raw = load_fixture("ba/details_v4.json")
    tools, client, _ = make_tools(
        fixture_router(load_fixture), max_description_chars=5000
    )
    async with client:
        await tools.dispatch(search())
        result = parse(await tools.dispatch(details()))

    assert result["description"] == raw["stellenangebotsBeschreibung"]
    assert result["truncated"] is False


async def test_repeated_details_are_not_resent(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture), max_details=1)
    async with client:
        await tools.dispatch(search())
        await tools.dispatch(details())
        message = await tools.dispatch(details())

    # No detail slot is left, so a search would be useless: only replying remains.
    assert message.content == (
        "Note: the details of 13645-283946-S were already returned earlier in this "
        "conversation. Nothing more can be fetched in this run, so reply without "
        "a tool call."
    )
    assert len(requests) == 2  # one search, one details call


async def test_unknown_ref_before_any_search(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        message = await tools.dispatch(details("12345-1-S"))

    assert message.content == (
        "Error: unknown ref '12345-1-S'. No refs are known yet: call search_jobs first."
    )
    assert requests == []


async def test_unknown_ref_lists_valid_refs(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search())
        message = await tools.dispatch(details("12345-1-S"))

    assert message.content == (
        f"Error: unknown ref '12345-1-S'. Valid refs: {', '.join(tools.seen_refs)}."
    )
    assert len(requests) == 1


# 4. Errors returned to the model


async def test_unknown_tool(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        message = await tools.dispatch(ToolCall(name="apply_for_job", arguments={}))

    assert message.tool_name == "apply_for_job"
    assert message.content == (
        "Error: unknown tool 'apply_for_job'. "
        "Valid tools: search_jobs, get_job_details."
    )
    assert requests == []


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (
            search(radius_km=101),
            "radius_km: Input should be less than or equal to 100",
        ),
        (search(radius_km=-1), "radius_km: Input should be greater than or equal to 0"),
        (
            search(radius_km="far"),
            "radius_km: Input should be a valid integer, unable to parse string "
            "as an integer",
        ),
        (search(what="P"), "what: String should have at least 2 characters"),
        (search(what="   P   "), "what: String should have at least 2 characters"),
        (search(what="x" * 81), "what: String should have at most 80 characters"),
        (search(where="K"), "where: String should have at least 2 characters"),
        (search(where="x" * 61), "where: String should have at most 60 characters"),
        (
            ToolCall(name="search_jobs", arguments={}),
            "what: Field required; where: Field required",
        ),
        (
            ToolCall(name="get_job_details", arguments={}),
            "ref: Field required",
        ),
        (details(" "), "ref: String should have at least 1 character"),
    ],
)
async def test_invalid_arguments(
    load_fixture: Loader, call: ToolCall, expected: str
) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        message = await tools.dispatch(call)

    assert message.content == f"Error: invalid arguments for {call.name}: {expected}"
    assert requests == []


async def test_invalid_arguments_keep_the_note(load_fixture: Loader) -> None:
    tools, client, _ = make_tools(fixture_router(load_fixture))
    call = ToolCall(name="search_jobs", arguments={"query": "Python", "where": "Kiel"})
    async with client:
        message = await tools.dispatch(call)

    assert message.content == (
        "Note: ignored unknown arguments: query.\n"
        "Error: invalid arguments for search_jobs: what: Field required"
    )


async def test_invalid_arguments_do_not_count(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search(what="P"))
        await tools.dispatch(search())
        message = await tools.dispatch(search("Data", "Kiel"))

    assert message.content.startswith('{"total":27,')
    assert len(requests) == 2


async def test_search_limit(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search())
        await tools.dispatch(search("Data", "Kiel"))
        message = await tools.dispatch(search("Java", "Kiel"))

    assert message.content == (
        "Error: search limit reached (2 per run). Refs not fetched yet: "
        "13645-283946-S, 10001-1004060594-S, 10001-1004060379-S, "
        "12362-CR047206_6620CS-S, 10001-1004028442-S. "
        "Next: call get_job_details with one of them, "
        "or reply without a tool call if you have enough."
    )
    assert len(requests) == 2


async def test_details_limit(load_fixture: Loader) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture), max_details=1)
    async with client:
        await tools.dispatch(search())
        await tools.dispatch(details(tools.seen_refs[0]))
        message = await tools.dispatch(details(tools.seen_refs[1]))

    assert message.content == (
        "Error: details limit reached (1 per run). "
        "Nothing more can be fetched in this run, so reply without a tool call."
    )
    assert len(requests) == 2
    assert list(tools.details) == [tools.seen_refs[0]]


def refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("Connection refused")


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (
            lambda request: httpx.Response(404, json={"message": "not found"}),
            "Error: the job board returned HTTP 404.",
        ),
        (refuse, "Error: the job board did not respond."),
    ],
)
async def test_job_board_error(handler: Handler, expected: str) -> None:
    tools, client, _ = make_tools(handler)
    async with client:
        message = await tools.dispatch(search())

    assert message.content == expected
    assert "arbeitsagentur" not in message.content


async def test_failed_calls_count_toward_the_limits(load_fixture: Loader) -> None:
    succeed = fixture_router(load_fixture)

    def handler(request: httpx.Request) -> httpx.Response:
        if "/pc/v4/jobdetails/" in request.url.path:
            return httpx.Response(503)
        return succeed(request)

    tools, client, requests = make_tools(handler, max_searches=1, max_details=1)
    async with client:
        await tools.dispatch(search())
        failed = await tools.dispatch(details())
        again = await tools.dispatch(details())
        search_again = await tools.dispatch(search("Data", "Kiel"))

    assert failed.content == "Error: the job board returned HTTP 503."
    assert again.content.startswith("Error: details limit reached (1 per run).")
    assert search_again.content.startswith("Error: search limit reached (1 per run).")
    assert len(requests) == 2
    assert tools.details == {}
    assert (tools.job_board_calls, tools.job_board_errors) == (2, 1)


async def test_job_board_counters_skip_calls_that_never_reach_the_ba(
    load_fixture: Loader,
) -> None:
    tools, client, requests = make_tools(fixture_router(load_fixture))
    async with client:
        assert (tools.job_board_calls, tools.job_board_errors) == (0, 0)
        assert tools.repeated_calls == 0
        await tools.dispatch(search(what="P"))  # invalid arguments
        await tools.dispatch(details("12345-1-S"))  # unknown ref
        await tools.dispatch(search())
        await tools.dispatch(search())  # already searched
        await tools.dispatch(details())
        await tools.dispatch(details())  # already fetched

    assert len(requests) == 2
    assert (tools.job_board_calls, tools.job_board_errors) == (2, 0)
    assert tools.repeated_calls == 2


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"total":0,"jobs":[]}', False),
        ("Note: the details of 1-S were already returned earlier.", False),
        ("Note: ignored unknown arguments: page.\n{}", False),
        ("Error: unknown tool 'x'.", True),
        ("Note: ignored unknown arguments: query.\nError: invalid arguments", True),
        ('{"description":"Error: not at the start"}', False),
    ],
)
def test_is_error_result(content: str, expected: bool) -> None:
    assert is_error_result(content) is expected


# 5. Next steps in results without new data


async def test_hint_lists_five_unrequested_refs_in_first_seen_order(
    load_fixture: Loader,
) -> None:
    tools, client, _ = make_tools(fixture_router(load_fixture))
    async with client:
        await tools.dispatch(search())
        await tools.dispatch(details("10001-1004060379-S"))  # the third ref
        message = await tools.dispatch(details("10001-1004060379-S"))

    assert message.content == (
        "Note: the details of 10001-1004060379-S were already returned earlier in "
        "this conversation. Refs not fetched yet: 13645-283946-S, "
        "10001-1004060594-S, 12362-CR047206_6620CS-S, 10001-1004028442-S, "
        "12362-TR301444_1530CS2-S. Next: call get_job_details with one of them, "
        "search with other words, or reply without a tool call if you have enough."
    )


async def test_hint_skips_refs_whose_details_call_failed(
    load_fixture: Loader,
) -> None:
    succeed = fixture_router(load_fixture)

    def handler(request: httpx.Request) -> httpx.Response:
        if "/pc/v4/jobdetails/" in request.url.path:
            return httpx.Response(503)
        return succeed(request)

    tools, client, requests = make_tools(handler)
    async with client:
        await tools.dispatch(search())
        failed = await tools.dispatch(details("13645-283946-S"))
        repeat = await tools.dispatch(search())
        again = await tools.dispatch(details("13645-283946-S"))

    assert failed.content == "Error: the job board returned HTTP 503."
    assert repeat.content == (
        "Note: the results of this search were already returned earlier in this "
        "conversation. Refs not fetched yet: 10001-1004060594-S, "
        "10001-1004060379-S, 12362-CR047206_6620CS-S, 10001-1004028442-S, "
        "12362-TR301444_1530CS2-S. Next: call get_job_details with one of them, "
        "search with other words, or reply without a tool call if you have enough."
    )
    # The failed ref can still be requested: that reaches the BA and counts.
    assert again.content == "Error: the job board returned HTTP 503."
    assert len(requests) == 3
    assert (tools.job_board_calls, tools.job_board_errors) == (3, 2)


async def test_hint_offers_a_search_without_refs(load_fixture: Loader) -> None:
    tools, client, _ = make_tools(fixture_router(load_fixture, "search_empty"))
    async with client:
        await tools.dispatch(search("Xylophonbauer", "Kiel"))
        message = await tools.dispatch(search("Xylophonbauer", "Kiel"))

    assert message.content == (
        "Note: the results of this search were already returned earlier in this "
        "conversation. Next: search with other words, "
        "or reply without a tool call if you have enough."
    )


async def test_hint_offers_no_search_once_detail_slots_are_used_up(
    load_fixture: Loader,
) -> None:
    tools, client, _ = make_tools(fixture_router(load_fixture), max_details=1)
    async with client:
        await tools.dispatch(search())
        await tools.dispatch(details())
        message = await tools.dispatch(search())  # one search slot is still left

    assert message.content == (
        "Note: the results of this search were already returned earlier in this "
        "conversation. Nothing more can be fetched in this run, so reply without "
        "a tool call."
    )


# 6. Unexpected problems propagate


async def test_malformed_job_board_reply_propagates() -> None:
    """A broken BA reply is a bug to see, not an argument error for the model."""
    tools, client, _ = make_tools(lambda request: httpx.Response(200, json={"x": 1}))
    async with client:
        with pytest.raises(ValidationError):
            await tools.dispatch(search())


async def test_unexpected_exception_propagates() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("boom")

    tools, client, _ = make_tools(boom)
    async with client:
        with pytest.raises(RuntimeError, match="boom"):
            await tools.dispatch(search())


# 7. Construction


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_searches": 0}, "max_searches must be >= 1"),
        ({"max_details": 0}, "max_details must be >= 1"),
        ({"max_results": 0}, "max_results must be between 1 and 500"),
        ({"max_results": 501}, "max_results must be between 1 and 500"),
        ({"max_description_chars": 0}, "max_description_chars must be >= 1"),
    ],
)
async def test_constructor_rejects_invalid_limits(
    kwargs: dict[str, int], match: str
) -> None:
    async with JobsucheClient() as client:
        with pytest.raises(ValueError, match=match):
            JobTools(client, **kwargs)


async def test_max_details_is_exposed() -> None:
    async with JobsucheClient() as client:
        assert JobTools(client).max_details == 4
        assert JobTools(client, max_details=2).max_details == 2
