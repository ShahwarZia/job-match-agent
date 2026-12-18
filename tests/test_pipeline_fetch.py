"""Profile searches and fetching every found ad, with a fake job board."""

import pytest
from fakes import (
    FakeBoard,
    FakeClock,
    SearchCall,
    ad,
    board_error,
    job,
    sample_profile,
    search_result,
)
from jobsuche_client import JobsucheClient, JobSummary

from job_match_agent.board import JobBoard
from job_match_agent.budget import Budget
from job_match_agent.pipeline import (
    DEFAULT_MATCH_LIMITS,
    MAX_RATE,
    FetchedAd,
    MatchLimits,
    Search,
    SearchEvent,
    fetch_ads,
    found_refs,
    pick_refs,
    profile_searches,
    ref_places,
    run_searches,
)

pytestmark = pytest.mark.anyio

PROFILE = sample_profile()


def _budget(clock: FakeClock | None = None, seconds: float = 600.0) -> Budget:
    return Budget(seconds, clock or FakeClock())


def _ignore(event: SearchEvent) -> None:
    pass


def test_the_client_is_a_job_board() -> None:
    board: JobBoard = JobsucheClient()
    assert board is not None


# Limits and the budget


def test_default_limits() -> None:
    assert DEFAULT_MATCH_LIMITS == MatchLimits(
        time_budget_s=600.0,
        profile_searches=4,
        search_results=25,
        max_ads=30,
        rate=5,
        gather_calls=3,
        gather_searches=2,
        shown_results=10,
    )


@pytest.mark.parametrize(
    "field",
    [
        "time_budget_s",
        "profile_searches",
        "search_results",
        "max_ads",
        "rate",
        "gather_calls",
        "gather_searches",
        "shown_results",
    ],
)
def test_limits_reject_zero(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        MatchLimits.model_validate({field: 0})


@pytest.mark.parametrize(
    ("field", "value"),
    [("search_results", 501), ("rate", MAX_RATE + 1)],
)
def test_limits_upper_and_lower_bounds(field: str, value: int) -> None:
    with pytest.raises(ValueError, match=field):
        MatchLimits.model_validate({field: value})


def test_budget_counts_from_its_start() -> None:
    clock = FakeClock()
    budget = Budget(10.0, clock)
    clock.advance(4.0)
    assert (budget.elapsed(), budget.left(), budget.spent()) == (4.0, 6.0, False)
    clock.advance(6.0)
    assert budget.spent()


def test_budget_uses_the_monotonic_clock_by_default() -> None:
    budget = Budget(600.0)
    assert 0 <= budget.elapsed() < 600.0


# Profile searches


def test_profile_searches_take_the_first_terms_in_the_city() -> None:
    assert PROFILE.search_terms[0] == "Softwareentwickler"
    assert profile_searches(PROFILE, DEFAULT_MATCH_LIMITS) == [
        Search(term, "Kiel", 25) for term in PROFILE.search_terms[:4]
    ]


def test_profile_searches_use_the_profile_radius() -> None:
    profile = PROFILE.model_copy(update={"radius_km": 50, "search_terms": ("Koch",)})
    assert profile_searches(profile, MatchLimits(profile_searches=2)) == [
        Search("Koch", "Kiel", 50)
    ]


def test_profile_searches_need_a_city() -> None:
    profile = PROFILE.model_copy(update={"city": None})
    assert profile_searches(profile, DEFAULT_MATCH_LIMITS) == []


async def test_run_searches_in_order_with_the_size() -> None:
    board = FakeBoard([search_result("A", "B", total=40), search_result("C")])
    events: list[SearchEvent] = []
    searched = await run_searches(
        board,
        [Search("Koch", "Kiel", 25), Search("Bäcker", "Kiel", 10)],
        size=25,
        budget=_budget(),
        emit=events.append,
    )
    assert searched.places == ("Kiel", "Kiel")
    assert board.searched == [
        SearchCall("Koch", "Kiel", 25, 25),
        SearchCall("Bäcker", "Kiel", 10, 25),
    ]
    assert [[j.reference_number for j in jobs] for jobs in searched.results] == [
        ["A", "B"],
        ["C"],
    ]
    assert (searched.calls, searched.errors) == (2, 0)
    assert [(e.what, e.results, e.total, e.error) for e in events] == [
        ("Koch", 2, 40, False),
        ("Bäcker", 1, 1, False),
    ]


async def test_run_searches_keep_at_most_size_jobs() -> None:
    board = FakeBoard([search_result("A", "B", "C")])
    searched = await run_searches(
        board, [Search("Koch", "Kiel", 25)], size=2, budget=_budget(), emit=_ignore
    )
    assert [j.reference_number for j in searched.results[0]] == ["A", "B"]


async def test_a_failed_search_is_counted_and_the_next_one_runs() -> None:
    board = FakeBoard([board_error(), search_result("C")])
    events: list[SearchEvent] = []
    searched = await run_searches(
        board,
        [Search("Koch", "Kiel", 25), Search("Bäcker", "Kiel", 25)],
        size=25,
        budget=_budget(),
        emit=events.append,
    )
    assert len(searched.results) == 1
    assert (searched.calls, searched.errors) == (2, 1)
    assert searched.places == ("Kiel",)
    assert [(e.what, e.results, e.total, e.error) for e in events] == [
        ("Koch", 0, 0, True),
        ("Bäcker", 1, 1, False),
    ]
    assert events[0].elapsed_s == 0.0


async def test_searches_stop_when_the_budget_is_spent() -> None:
    clock = FakeClock()
    board = FakeBoard(
        [search_result("A"), search_result("B")], clock=clock, seconds_per_call=10
    )
    searched = await run_searches(
        board,
        [Search("Koch", "Kiel", 25), Search("Bäcker", "Kiel", 25)],
        size=25,
        budget=_budget(clock, seconds=10.0),
        emit=_ignore,
    )
    assert len(board.searched) == 1
    assert (searched.calls, searched.errors, len(searched.results)) == (1, 0, 1)


# Picking refs


def _jobs(*refs: str) -> tuple[JobSummary, ...]:
    return tuple(job(ref) for ref in refs)


def test_pick_refs_round_robin_across_searches() -> None:
    results = [_jobs("A1", "A2", "A3"), _jobs("B1"), _jobs("C1", "C2")]
    assert pick_refs(results, 30) == ["A1", "B1", "C1", "A2", "C2", "A3"]


def test_pick_refs_skip_repeats() -> None:
    results = [_jobs("A", "B", "C"), _jobs("B", "A", "D")]
    assert pick_refs(results, 30) == ["A", "B", "C", "D"]


def test_one_search_cannot_fill_the_cap() -> None:
    big = _jobs(*(f"A{i}" for i in range(25)))
    small = _jobs("B1", "B2")
    picked = pick_refs([big, small], 5)
    assert picked == ["A0", "B1", "A1", "B2", "A2"]


def test_pick_refs_stop_at_the_cap_in_the_middle_of_a_round() -> None:
    assert pick_refs([_jobs("A1", "A2"), _jobs("B1", "B2")], 3) == ["A1", "B1", "A2"]


def test_pick_refs_without_results() -> None:
    assert pick_refs([], 30) == []
    assert pick_refs([()], 30) == []


def test_found_refs_counts_distinct_refs_before_the_cap() -> None:
    assert found_refs([_jobs("A", "B"), _jobs("B", "C")]) == 3
    assert found_refs([]) == 0


# Fetching


async def test_fetch_every_ad_in_order_untrimmed() -> None:
    long_ad = ad("A", description="x" * 5000)
    board = FakeBoard(ads={"A": long_ad})
    fetched = await fetch_ads(board, ["A", "B"], budget=_budget())
    assert board.fetched == ["A", "B"]
    assert fetched.ads == (FetchedAd("A", long_ad), FetchedAd("B", ad("B")))
    assert fetched.ads[0].details.description == "x" * 5000
    assert (fetched.failed, fetched.not_read) == ((), ())


def test_ref_places_take_the_first_search_that_found_the_ref() -> None:
    results = (_jobs("A", "B"), _jobs("B", "C"))
    assert ref_places(results, ("Kiel", "Hamburg")) == {
        "A": "Kiel",
        "B": "Kiel",
        "C": "Hamburg",
    }
    assert ref_places((), ()) == {}


async def test_fetched_ads_keep_their_place() -> None:
    board = FakeBoard()
    fetched = await fetch_ads(
        board, ["A", "B"], budget=_budget(), places={"A": "Hamburg"}
    )
    assert [(a.ref, a.place) for a in fetched.ads] == [("A", "Hamburg"), ("B", None)]


async def test_a_failed_ad_is_counted_and_never_retried() -> None:
    board = FakeBoard(ads={"B": board_error(None)})
    fetched = await fetch_ads(board, ["A", "B", "C"], budget=_budget())
    assert board.fetched == ["A", "B", "C"]
    assert [a.ref for a in fetched.ads] == ["A", "C"]
    assert fetched.failed == ("B",)
    assert fetched.gone == ()


async def test_an_ad_taken_down_is_failed_and_gone() -> None:
    board = FakeBoard(ads={"A": board_error(404), "B": board_error(503)})
    fetched = await fetch_ads(board, ["A", "B", "C"], budget=_budget())
    assert [a.ref for a in fetched.ads] == ["C"]
    assert fetched.failed == ("A", "B")
    assert fetched.gone == ("A",)


async def test_gone_ads_are_kept_when_the_budget_stops_fetching() -> None:
    clock = FakeClock()
    board = FakeBoard(ads={"A": board_error(404)}, clock=clock, seconds_per_call=4)
    budget = _budget(clock, seconds=8.0)
    fetched = await fetch_ads(board, ["A", "B", "C"], budget=budget)
    assert (fetched.failed, fetched.gone, fetched.not_read) == (("A",), ("A",), ("C",))


async def test_fetching_stops_when_the_budget_is_spent() -> None:
    clock = FakeClock()
    board = FakeBoard(clock=clock, seconds_per_call=4)
    fetched = await fetch_ads(
        board, ["A", "B", "C", "D"], budget=_budget(clock, seconds=8.0)
    )
    assert board.fetched == ["A", "B"]
    assert [a.ref for a in fetched.ads] == ["A", "B"]
    assert fetched.not_read == ("C", "D")


async def test_fetch_nothing() -> None:
    fetched = await fetch_ads(FakeBoard(), [], budget=_budget())
    assert (fetched.ads, fetched.failed, fetched.not_read, fetched.gone) == (
        (),
        (),
        (),
        (),
    )
