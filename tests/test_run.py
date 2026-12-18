"""``run_match``: the whole run with a fake model, a fake board and a fake
clock."""

import pytest
from fakes import (
    FakeBoard,
    FakeClock,
    FakeModel,
    ad,
    board_error,
    cut_off_reply,
    rating_reply,
    reply,
    sample_profile,
    search_call,
    search_result,
)
from jobsuche_client import JobDetails, JobsucheError

from job_match_agent.agent import ModelCallEvent, StopEvent, ToolCallEvent
from job_match_agent.llm import ChatResult, OllamaError
from job_match_agent.pipeline import (
    NO_FILTERS,
    FetchEvent,
    LanguageFilterEvent,
    MatchEvent,
    MatchFilters,
    MatchLimits,
    MatchResult,
    Prescore,
    PrescoreEvent,
    RatingEvent,
    RatingSkippedEvent,
    RatingStopEvent,
    SearchEvent,
    run_match,
)

pytestmark = pytest.mark.anyio

PROFILE = sample_profile()  # German B2, English C1; 15 skills
REQUEST = "Python developer near Kiel"
# Ads naming 0 to 3 profile skills.
ADS: dict[str, JobDetails | JobsucheError] = {
    "A1": ad("A1", "Koch", "Kochen und Backen."),
    "A2": ad("A2", "Python-Entwickler", "Python, SQL und Docker."),
    "B1": ad("B1", "Backend", "Python und Django. Sehr gute Deutschkenntnisse (C1)."),
    "B2": ad("B2", "Lager", "Staplerschein."),
}


def _board(clock: FakeClock | None = None, **kwargs: float) -> FakeBoard:
    return FakeBoard(
        [search_result("A1", "A2", total=80), search_result("B1", "A2", "B2")],
        ADS,
        clock=clock,
        **kwargs,
    )


async def _run(
    script: list[ChatResult | Exception],
    board: FakeBoard | None = None,
    *,
    request: str | None = None,
    clock: FakeClock | None = None,
    filters: MatchFilters = NO_FILTERS,
    **limits: float,
) -> tuple[MatchResult, list[MatchEvent], FakeModel]:
    clock = clock or FakeClock()
    model = FakeModel(script, clock=clock)
    events: list[MatchEvent] = []
    settings = {"profile_searches": 2, "rate": 3} | limits
    result = await run_match(
        model,
        board or _board(clock),
        PROFILE,
        request,
        limits=MatchLimits.model_validate(settings),
        filters=filters,
        on_event=events.append,
        clock=clock,
    )
    return result, events, model


async def test_profile_mode_runs_every_step_in_code_but_the_ratings() -> None:
    clock = FakeClock()
    board = _board(clock)
    script: list[ChatResult | Exception] = [
        rating_reply("strong", matched=["Python", "SQL"], reason="Close."),
        rating_reply("partial", reason="Python fits."),
        # Profile skills listed as missing: the rating is suspect.
        rating_reply("weak", matched=[], missing=["Python", "Django"]),
    ]
    result, events, model = await _run(script, board, clock=clock)

    # 1. Two searches by code: the first terms, the city and radius, size 25.
    assert [(s.what, s.where, s.radius_km, s.size) for s in board.searched] == [
        ("Softwareentwickler", "Kiel", 25, 25),
        ("Python-Entwickler", "Kiel", 25, 25),
    ]
    # 2. Every ad, round-robin across the searches, each once.
    assert board.fetched == ["A1", "B1", "A2", "B2"]
    # 3. Pre-score picks the top 3: A2 (3 skills), B1 (2), then A1 of the two
    # without a skill, by BA order.
    assert len(model.received) == 3
    assert [call.messages[1].content.split("\n")[0] for call in model.received] == [
        "Title: Python-Entwickler",
        "Title: Backend",
        "Title: Koch",
    ]
    # 4. Order: fit, then pre-score.
    assert [job.ref for job in result.jobs] == ["A2", "B1", "A1"]
    strong, partial, weak = result.jobs
    assert (strong.fit, partial.fit, weak.fit) == ("strong", "partial", "weak")
    # A suspect rating keeps its place: the order is fit, then pre-score.
    assert (strong.rating_suspect, weak.rating_suspect) == (False, True)
    assert strong.prescore == Prescore(hits=("Python", "SQL", "Docker"), total=15)
    assert partial.prescore == Prescore(hits=("Python", "Django"), total=15)
    # The language check runs on every ad, rated or not.
    [german] = partial.languages
    assert (german.language, german.required_level, german.verdict) == (
        "German",
        "C1",
        "gap",
    )
    assert strong.languages == ()
    [unrated] = result.unrated
    assert (unrated.ref, unrated.title, unrated.city) == ("B2", "Lager", "Kiel")
    assert unrated.prescore == Prescore(hits=(), total=15)
    # Links from code: the BA page from the ref, the employer's URL as given.
    detail_page = "https://www.arbeitsagentur.de/jobsuche/jobdetail/"
    assert (strong.link, unrated.link) == (detail_page + "A2", detail_page + "B2")
    fixture_url = ad("A2").external_url
    assert fixture_url is not None and fixture_url.startswith("https://")
    assert (strong.external_url, unrated.external_url) == (fixture_url, fixture_url)
    counts = result.counts
    assert counts.model_dump() == {
        "mode": "profile",
        "ba_calls": 6,
        "ba_errors": 0,
        "found": 4,
        "read": 4,
        "failed": 0,
        "gone": 0,
        "not_read": 0,
        "hidden_language": 0,
        "to_rate": 3,
        "rated": 3,
        "skipped": 0,
        "rating_stop": "done",
        "min_fit": None,
        "hidden_fit": 0,
    }
    assert result.hidden_by_fit == ()
    assert [type(e) for e in events] == [
        SearchEvent,
        SearchEvent,
        FetchEvent,
        PrescoreEvent,
        RatingEvent,
        RatingEvent,
        RatingEvent,
    ]
    assert events[0] == SearchEvent(
        elapsed_s=1.0,
        what="Softwareentwickler",
        where="Kiel",
        radius_km=25,
        results=2,
        total=80,
        error=False,
    )
    assert events[2] == FetchEvent(
        elapsed_s=6.0, found=4, picked=4, read=4, failed=(), gone=(), not_read=0
    )
    assert events[3] == PrescoreEvent(
        elapsed_s=6.0, ads=4, with_hits=2, best=3, skills=15
    )
    rating = events[4]
    assert isinstance(rating, RatingEvent)
    assert (rating.index, rating.count, rating.ref, rating.fit) == (
        1,
        3,
        "A2",
        "strong",
    )
    assert rating.stats.prompt_tokens == 1500
    assert not rating.suspect
    last = events[6]
    assert isinstance(last, RatingEvent)
    assert (last.ref, last.fit, last.suspect) == ("A1", "weak", True)
    assert result.events == tuple(events)
    assert result.duration_s == 36.0


HIDE_GAPS = MatchFilters(hide_language_gaps=True)


async def test_language_gaps_are_hidden_before_rating() -> None:
    """B1 requires German C1, the profile has B2: it leaves the pool, so the
    top 3 come from the ads left."""
    script: list[ChatResult | Exception] = [
        rating_reply("strong"),
        rating_reply("weak"),
        rating_reply("partial"),
    ]
    result, events, model = await _run(script, filters=HIDE_GAPS)
    rated_titles = [call.messages[1].content.split("\n")[0] for call in model.received]
    assert rated_titles == ["Title: Python-Entwickler", "Title: Koch", "Title: Lager"]
    assert [job.ref for job in result.jobs] == ["A2", "B2", "A1"]
    [hidden] = result.hidden
    assert (hidden.ref, hidden.title) == ("B1", "Backend")
    [german] = hidden.languages
    assert (german.required_level, german.verdict) == ("C1", "gap")
    assert result.unrated == ()
    assert (result.counts.hidden_language, result.counts.to_rate) == (1, 3)
    kinds = [event.kind for event in events]
    assert kinds[2:5] == ["fetch", "prescore", "language_filter"]
    assert events[4] == LanguageFilterEvent(elapsed_s=6.0, ads=4, hidden=1)


async def test_optional_and_unclear_gaps_stay() -> None:
    ads: dict[str, JobDetails | JobsucheError] = {
        "A1": ad("A1", "Optional", "Deutschkenntnisse (C1) von Vorteil."),
        "A2": ad("A2", "Unclear", "Deutschkenntnisse."),
        "B1": ad("B1", "Required", "Französischkenntnisse (B2)."),
        "B2": ad("B2", "None", "Staplerschein."),
    }
    board = FakeBoard(
        [search_result("A1", "A2"), search_result("B1", "B2")], ads, clock=FakeClock()
    )
    script: list[ChatResult | Exception] = [rating_reply()] * 3
    result, _, _ = await _run(script, board, filters=HIDE_GAPS)
    # French is not in the profile: a required gap.
    assert [job.ref for job in result.hidden] == ["B1"]
    assert sorted(job.ref for job in result.jobs) == ["A1", "A2", "B2"]
    verdicts = {
        job.ref: [(c.verdict, c.optional) for c in job.languages] for job in result.jobs
    }
    assert verdicts == {
        "A1": [("gap", True)],
        "A2": [("unclear", False)],
        "B2": [],
    }


async def test_without_the_filter_nothing_is_hidden() -> None:
    script: list[ChatResult | Exception] = [rating_reply()] * 3
    result, events, _ = await _run(script)
    assert result.hidden == ()
    assert result.counts.hidden_language == 0
    assert not any(isinstance(event, LanguageFilterEvent) for event in events)
    assert "B1" in [job.ref for job in result.jobs]


async def test_min_fit_hides_rated_jobs_but_never_a_suspect_one() -> None:
    script: list[ChatResult | Exception] = [
        rating_reply("partial"),  # A2
        rating_reply("weak"),  # B1
        # A1: profile skills listed as missing, so the rating is suspect.
        rating_reply("weak", matched=[], missing=["Python", "Django"]),
    ]
    result, _, _ = await _run(script, filters=MatchFilters(min_fit="partial"))
    assert [(job.ref, job.fit) for job in result.jobs] == [
        ("A2", "partial"),
        ("A1", "weak"),
    ]
    assert result.jobs[1].rating_suspect
    # The hidden job keeps its whole rating and is not listed as unrated.
    [hidden] = result.hidden_by_fit
    assert (hidden.ref, hidden.fit, hidden.reason) == ("B1", "weak", "Good match.")
    assert [check.language for check in hidden.languages] == ["German"]
    assert [job.ref for job in result.unrated] == ["B2"]
    counts = result.counts
    assert (counts.rated, counts.min_fit, counts.hidden_fit) == (3, "partial", 1)


async def test_request_mode_searches_with_the_agent() -> None:
    clock = FakeClock()
    board = _board(clock)
    script: list[ChatResult | Exception] = [
        reply("", search_call("Python-Entwickler", "Kiel")),
        reply("Done."),
        rating_reply(),
    ]
    result, events, model = await _run(
        script, board, request=REQUEST, clock=clock, rate=1
    )
    assert [s.what for s in board.searched] == ["Python-Entwickler"]
    assert board.fetched == ["A1", "A2"]
    assert result.counts.mode == "request"
    assert (result.counts.ba_calls, result.counts.found) == (3, 2)
    assert [job.ref for job in result.jobs] == ["A2"]
    assert [type(e) for e in events][:4] == [
        ModelCallEvent,
        ToolCallEvent,
        ModelCallEvent,
        StopEvent,
    ]
    assert [spec.name for spec in model.received[0].tools] == ["search_jobs"]
    assert model.received[2].tools == ()


async def test_request_mode_uses_the_gather_limits() -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Koch")),
        reply("", search_call("Bäcker")),
        rating_reply(),
    ]
    result, events, _ = await _run(script, request=REQUEST, gather_calls=2, rate=1)
    stop = [e for e in events if isinstance(e, StopEvent)]
    # Two calls of 10 s and two searches of 1 s.
    assert stop == [StopEvent(elapsed_s=22.0, reason="max_calls")]
    assert result.counts.rated == 1


async def test_profile_mode_needs_a_city() -> None:
    model = FakeModel([])
    profile = PROFILE.model_copy(update={"city": None})
    with pytest.raises(ValueError, match="profile mode needs a city"):
        await run_match(model, FakeBoard(), profile, None)


async def test_a_skipped_rating_leaves_the_job_unrated() -> None:
    script: list[ChatResult | Exception] = [
        cut_off_reply(),
        rating_reply(),
        reply("not JSON"),
    ]
    result, events, _ = await _run(script)
    assert [job.ref for job in result.jobs] == ["B1"]
    assert [job.ref for job in result.unrated] == ["A2", "A1", "B2"]
    assert (result.counts.rated, result.counts.skipped) == (1, 2)
    assert result.counts.rating_stop == "done"
    skips = [e for e in events if isinstance(e, RatingSkippedEvent)]
    assert [(s.index, s.ref) for s in skips] == [(1, "A2"), (3, "A1")]
    assert skips[0].reason == "cut off at the token limit"
    assert skips[1].reason.startswith("invalid reply: ")


async def test_rating_stops_when_the_next_call_would_not_fit() -> None:
    # Searches and ads take 1 s each (6 s), ratings 10 s each: after the
    # third rating at 36 s, 9 s are left, less than the last call took.
    script: list[ChatResult | Exception] = [rating_reply() for _ in range(5)]
    result, events, model = await _run(script, rate=5, time_budget_s=45)
    assert len(model.received) == 3
    assert result.counts.rated == 3
    assert result.counts.to_rate == 4  # only 4 ads were read
    assert result.counts.rating_stop == "time_budget"
    assert events[-1] == RatingStopEvent(elapsed_s=36.0, rated=3, count=4)
    assert [job.ref for job in result.unrated] == ["B2"]


async def test_the_first_rating_needs_only_some_time_left() -> None:
    script: list[ChatResult | Exception] = [rating_reply()]
    result, _, model = await _run(script, rate=1, time_budget_s=7)
    assert len(model.received) == 1
    assert result.counts.rating_stop == "done"
    assert result.duration_s == 16.0  # over the budget by one call at most


async def test_fetching_stops_at_the_budget_and_nothing_is_rated() -> None:
    result, events, model = await _run([], time_budget_s=4)
    assert model.received == []
    counts = result.counts
    assert (counts.read, counts.not_read, counts.ba_calls) == (2, 2, 4)
    assert (counts.to_rate, counts.rated, counts.rating_stop) == (
        2,
        0,
        "time_budget",
    )
    assert events[-1] == RatingStopEvent(elapsed_s=4.0, rated=0, count=2)


async def test_failures_at_the_ba_are_counted() -> None:
    board = FakeBoard(
        [board_error(), search_result("B1", "B2")], {"B2": board_error(None)}
    )
    script: list[ChatResult | Exception] = [rating_reply()]
    result, events, _ = await _run(script, board)
    counts = result.counts
    assert (counts.ba_calls, counts.ba_errors) == (4, 2)
    assert (counts.found, counts.read, counts.failed) == (2, 1, 1)
    assert isinstance(events[0], SearchEvent) and events[0].error
    assert isinstance(events[2], FetchEvent) and events[2].failed == ("B2",)


async def test_nothing_found() -> None:
    board = FakeBoard([search_result(), search_result()])
    result, events, model = await _run([], board)
    assert model.received == []
    assert (result.counts.found, result.counts.to_rate) == (0, 0)
    assert (result.jobs, result.unrated) == ((), ())
    assert events[3] == PrescoreEvent(
        elapsed_s=0.0, ads=0, with_hits=0, best=0, skills=15
    )


async def test_ollama_errors_propagate() -> None:
    with pytest.raises(OllamaError):
        await _run([OllamaError("down")])


async def test_defaults() -> None:
    board = FakeBoard([search_result("A2")] * 4, ADS)
    model = FakeModel([rating_reply()])
    result = await run_match(model, board, PROFILE, None)
    assert len(board.searched) == 4
    assert board.searched[0].size == 25
    assert [job.ref for job in result.jobs] == ["A2"]
    assert result.duration_s >= 0
