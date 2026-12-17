"""``SearchTools``: the one tool of request mode, with a fake job board."""

import json

import pytest
from fakes import FakeBoard, SearchCall, board_error, search_call, search_result

from job_match_agent.llm import ToolCall, ToolMessage
from job_match_agent.tools import SearchTools, is_error_result, search_next_steps

pytestmark = pytest.mark.anyio

REFS = tuple(f"R{i}" for i in range(25))
NEXT = "Next: search with other words, or reply without a tool call."
NO_MORE = "No more searches are possible in this run, so reply without a tool call."


async def _run(tools: SearchTools, call: ToolCall) -> str:
    message = await tools.dispatch(call)
    assert isinstance(message, ToolMessage) and message.tool_name == call.name
    return message.content


def test_one_spec_with_the_limits() -> None:
    [spec] = SearchTools(FakeBoard()).specs()
    assert spec.name == "search_jobs"
    assert spec.description == (
        "Search the job board of the Bundesagentur für Arbeit (Germany). Shows "
        "at most 10 jobs as JSON: {total, jobs: [{title, employer, city}]}. "
        "Every job found is read and rated after you finish. At most 2 calls "
        "per run."
    )
    assert set(spec.parameters["properties"]) == {  # type: ignore[arg-type]
        "what",
        "where",
        "radius_km",
    }
    [single] = SearchTools(FakeBoard(), max_searches=1).specs()
    assert single.description.endswith("At most 1 call per run.")


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"max_searches": 0}, "max_searches must be >= 1, got 0"),
        ({"search_size": 0}, "search_size must be between 1 and 500, got 0"),
        ({"search_size": 501}, "search_size must be between 1 and 500, got 501"),
        ({"shown_results": 0}, "shown_results must be >= 1, got 0"),
    ],
)
def test_settings_are_checked(settings: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SearchTools(FakeBoard(), **settings)


async def test_search_keeps_every_job_and_shows_ten_without_refs() -> None:
    board = FakeBoard([search_result(*REFS, total=140)])
    tools = SearchTools(board)
    content = await _run(tools, search_call("Koch", "Kiel"))
    shown = json.loads(content)
    assert shown["total"] == 140
    assert len(shown["jobs"]) == 10
    assert shown["jobs"][0] == {
        "title": "Job R0",
        "employer": "Cs2 ITEC",
        "city": "Kiel",
    }
    assert '"ref"' not in content
    assert board.searched == [SearchCall("Koch", "Kiel", 25, 25)]
    assert [job.reference_number for job in tools.results[0]] == list(REFS)
    assert (tools.job_board_calls, tools.job_board_errors) == (1, 0)


async def test_search_keeps_at_most_search_size_jobs() -> None:
    board = FakeBoard([search_result(*REFS)])
    tools = SearchTools(board, search_size=5, shown_results=2)
    content = await _run(tools, search_call())
    assert len(json.loads(content)["jobs"]) == 2
    assert len(tools.results[0]) == 5
    assert board.searched[0].size == 5


@pytest.mark.parametrize(
    ("what", "where"),
    [
        ("Softwareentwickler Kiel", "Kiel"),
        ("Koch in kiel", "Kiel"),
        ("Pflege Bad Segeberg", "Bad  Segeberg"),
    ],
)
async def test_the_place_must_not_be_in_what(what: str, where: str) -> None:
    board = FakeBoard()
    tools = SearchTools(board)
    content = await _run(tools, search_call(what, where))
    assert content == (
        "Error: what must not name the place. Put job titles or skills into "
        "what and the place into where only."
    )
    assert board.searched == []
    assert tools.job_board_calls == 0


async def test_a_place_inside_a_word_is_allowed() -> None:
    board = FakeBoard([search_result("A")])
    content = await _run(
        SearchTools(board), search_call("Kielwasser-Techniker", "Kiel")
    )
    assert not is_error_result(content)


async def test_repeats_cost_nothing() -> None:
    board = FakeBoard([search_result("A")])
    tools = SearchTools(board)
    await _run(tools, search_call("Koch", "Kiel"))
    content = await _run(tools, search_call(" koch ", "KIEL"))
    assert content == (
        "Note: the results of this search were already returned earlier in this "
        f"conversation. {NEXT}"
    )
    assert (tools.repeated_calls, tools.job_board_calls, len(tools.results)) == (
        1,
        1,
        1,
    )


async def test_the_search_limit() -> None:
    board = FakeBoard([search_result("A"), search_result("B")])
    tools = SearchTools(board)
    await _run(tools, search_call("Koch"))
    await _run(tools, search_call("Bäcker"))
    content = await _run(tools, search_call("Maler"))
    assert content == f"Error: search limit reached (2 per run). {NO_MORE}"
    repeat = await _run(tools, search_call("Koch"))
    assert repeat.endswith(NO_MORE)
    assert len(board.searched) == 2


async def test_a_failed_search_counts_and_may_be_tried_again() -> None:
    board = FakeBoard([board_error(503), search_result("A")])
    tools = SearchTools(board)
    first = await _run(tools, search_call())
    assert first == "Error: the job board returned HTTP 503."
    second = await _run(tools, search_call())
    assert not is_error_result(second)
    assert (tools.job_board_calls, tools.job_board_errors) == (2, 1)
    assert len(tools.results) == 1


async def test_unknown_tools_and_arguments() -> None:
    tools = SearchTools(FakeBoard([search_result("A")]))
    unknown = ToolCall(name="get_job_details", arguments={"ref": "A"})
    assert await _run(tools, unknown) == (
        "Error: unknown tool 'get_job_details'. Valid tools: search_jobs."
    )
    extra = ToolCall(
        name="search_jobs", arguments={"what": "Koch", "where": "Kiel", "page": 2}
    )
    content = await _run(tools, extra)
    assert content.startswith("Note: ignored unknown arguments: page.\n{")
    invalid = ToolCall(name="search_jobs", arguments={"what": "K", "where": "Kiel"})
    assert (await _run(tools, invalid)).startswith(
        "Error: invalid arguments for search_jobs: what: "
    )


def test_search_next_steps() -> None:
    assert search_next_steps(searches=1, max_searches=2) == NEXT
    assert search_next_steps(searches=2, max_searches=2) == NO_MORE
