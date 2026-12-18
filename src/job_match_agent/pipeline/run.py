"""One match run: the agent only where judgment helps, code everywhere else.

1. Searches. Profile mode (no request): code searches the profile's first
   search terms in its city, without a model call. Request mode: the agent
   turns the request into searches with ``search_jobs``.
2. Fetch every ad found: deduplicated, at most ``max_ads``, round-robin
   across the searches, one after another.
3. Pre-score every ad by the profile skills it names, and check its
   language requirements against the profile. With ``hide_language_gaps``,
   ads with a required language gap leave the pool here.
4. Rate the top ``rate`` ads of the pool by pre-score, one model call each,
   while the time budget allows another call as long as the last one.
5. Order: fit (strong, partial, weak), then pre-score. With ``min_fit``,
   rated jobs below it are hidden here, but never a suspect rating.
"""

import time
from collections.abc import Callable, Sequence

from job_match_agent.agent.limits import AgentLimits
from job_match_agent.agent.loop import gather
from job_match_agent.board import JobBoard
from job_match_agent.budget import Budget
from job_match_agent.language.check import LanguageCheck, check_languages
from job_match_agent.llm.chat import ChatModel
from job_match_agent.pipeline.events import (
    Counts,
    FetchEvent,
    LanguageFilterEvent,
    MatchEvent,
    MatchResult,
    Mode,
    PrescoreEvent,
    RatingEvent,
    RatingSkippedEvent,
    RatingStop,
    RatingStopEvent,
    UnratedJob,
)
from job_match_agent.pipeline.fetch import (
    fetch_ads,
    found_refs,
    pick_refs,
    ref_places,
)
from job_match_agent.pipeline.filters import (
    NO_FILTERS,
    MatchFilters,
    has_required_gap,
    is_below_fit,
)
from job_match_agent.pipeline.limits import DEFAULT_MATCH_LIMITS, MatchLimits
from job_match_agent.pipeline.links import ba_link
from job_match_agent.pipeline.prescore import Prescored, prescore_ads, top
from job_match_agent.pipeline.rate import (
    FIT_ORDER,
    RatedJob,
    Skipped,
    rate_job,
    rating_schema,
    rating_system_prompt,
)
from job_match_agent.pipeline.search import Searched, profile_searches, run_searches
from job_match_agent.profile.model import Profile
from job_match_agent.tools.results import job_city
from job_match_agent.tools.search import SearchTools


def _ignore(event: MatchEvent) -> None:
    """Default ``on_event``: drop the event."""


async def run_match(
    model: ChatModel,
    board: JobBoard,
    profile: Profile,
    request: str | None,
    *,
    limits: MatchLimits = DEFAULT_MATCH_LIMITS,
    filters: MatchFilters = NO_FILTERS,
    on_event: Callable[[MatchEvent], None] = _ignore,
    clock: Callable[[], float] = time.monotonic,
) -> MatchResult:
    """Run one match. ``request`` None is profile mode, which needs a city.

    The model sees ``profile`` and one ad at a time, never the CV.
    ``OllamaError`` propagates; BA failures are counted; a rating reply that
    is cut off or invalid skips that job only.
    """
    if request is None and profile.city is None:
        raise ValueError("profile mode needs a city in the profile")
    budget = Budget(limits.time_budget_s, clock)
    events: list[MatchEvent] = []

    def emit(event: MatchEvent) -> None:
        events.append(event)
        on_event(event)

    # 1. Searches.
    mode: Mode = "profile" if request is None else "request"
    if request is None:
        searched = await run_searches(
            board,
            profile_searches(profile, limits),
            size=limits.search_results,
            budget=budget,
            emit=emit,
        )
    else:
        searched = await _request_searches(
            model, board, profile, request, limits, budget, emit
        )
    results, search_calls, search_errors = (
        searched.results,
        searched.calls,
        searched.errors,
    )

    # 2. Fetch every ad found, each with the place it was searched in.
    refs = pick_refs(results, limits.max_ads)
    places = ref_places(results, searched.places)
    fetched = await fetch_ads(board, refs, budget=budget, places=places)
    emit(
        FetchEvent(
            elapsed_s=budget.elapsed(),
            found=found_refs(results),
            picked=len(refs),
            read=len(fetched.ads),
            failed=fetched.failed,
            gone=fetched.gone,
            not_read=len(fetched.not_read),
        )
    )

    # 3. Pre-score and language check, on the untrimmed ad text.
    prescored = prescore_ads(fetched.ads, profile.skills)
    languages = {
        item.ad.ref: check_languages(profile.languages, item.ad.details.description)
        for item in prescored
    }
    scores = [item.prescore.score for item in prescored]
    emit(
        PrescoreEvent(
            elapsed_s=budget.elapsed(),
            ads=len(prescored),
            with_hits=sum(1 for score in scores if score),
            best=max(scores, default=0),
            skills=len(profile.skills),
        )
    )

    ranked = top(prescored, len(prescored))
    hidden: list[Prescored] = []
    pool = ranked
    if filters.hide_language_gaps:
        pool = []
        for item in ranked:
            gap = has_required_gap(languages[item.ad.ref])
            (hidden if gap else pool).append(item)
        emit(
            LanguageFilterEvent(
                elapsed_s=budget.elapsed(), ads=len(ranked), hidden=len(hidden)
            )
        )

    # 4. Rate the top ads of the pool.
    chosen = pool[: limits.rate]
    rated, skipped, rating_stop = await _rate(
        model, profile, chosen, languages, budget, emit
    )

    # 5. Order: fit, then pre-score (chosen is in pre-score order; sorted is
    # stable). With min_fit, jobs below it move to a list of their own.
    jobs: list[RatedJob] = []
    hidden_by_fit: list[RatedJob] = []
    for job in sorted(rated, key=lambda job: FIT_ORDER[job.fit]):
        below = filters.min_fit is not None and is_below_fit(job, filters.min_fit)
        (hidden_by_fit if below else jobs).append(job)
    rated_refs = {job.ref for job in rated}
    unrated = [
        _unrated(item, languages[item.ad.ref])
        for item in pool
        if item.ad.ref not in rated_refs
    ]
    counts = Counts(
        mode=mode,
        ba_calls=search_calls + len(refs) - len(fetched.not_read),
        ba_errors=search_errors + len(fetched.failed) - len(fetched.gone),
        found=found_refs(results),
        read=len(fetched.ads),
        failed=len(fetched.failed),
        gone=len(fetched.gone),
        not_read=len(fetched.not_read),
        hidden_language=len(hidden),
        to_rate=len(chosen),
        rated=len(rated),
        skipped=skipped,
        rating_stop=rating_stop,
        min_fit=filters.min_fit,
        hidden_fit=len(hidden_by_fit),
    )
    return MatchResult(
        counts=counts,
        jobs=tuple(jobs),
        unrated=tuple(unrated),
        hidden=tuple(_unrated(item, languages[item.ad.ref]) for item in hidden),
        hidden_by_fit=tuple(hidden_by_fit),
        events=tuple(events),
        duration_s=budget.elapsed(),
    )


async def _request_searches(
    model: ChatModel,
    board: JobBoard,
    profile: Profile,
    request: str,
    limits: MatchLimits,
    budget: Budget,
    emit: Callable[[MatchEvent], None],
) -> Searched:
    """The agent's searches: their jobs and places, BA calls and BA errors."""
    tools = SearchTools(
        board,
        max_searches=limits.gather_searches,
        search_size=limits.search_results,
        shown_results=limits.shown_results,
    )
    await gather(
        model,
        tools,
        profile,
        request,
        limits=AgentLimits(max_model_calls=limits.gather_calls),
        budget=budget,
        on_event=emit,
    )
    return Searched(
        results=tools.results,
        places=tools.places,
        calls=tools.job_board_calls,
        errors=tools.job_board_errors,
    )


async def _rate(
    model: ChatModel,
    profile: Profile,
    chosen: Sequence[Prescored],
    languages: dict[str, tuple[LanguageCheck, ...]],
    budget: Budget,
    emit: Callable[[MatchEvent], None],
) -> tuple[list[RatedJob], int, RatingStop]:
    """One call per chosen ad. A call starts only while the time left is
    more than the last call took, so the run ends near its budget."""
    schema = rating_schema(profile.skills)
    system = rating_system_prompt(profile, schema)
    rated: list[RatedJob] = []
    skipped = 0
    last_s = 0.0
    count = len(chosen)
    for index, item in enumerate(chosen, start=1):
        if budget.left() <= last_s:
            emit(
                RatingStopEvent(
                    elapsed_s=budget.elapsed(), rated=index - 1, count=count
                )
            )
            return rated, skipped, "time_budget"
        started = budget.elapsed()
        outcome = await rate_job(model, system, schema, item, profile.skills)
        last_s = budget.elapsed() - started
        ref = item.ad.ref
        if isinstance(outcome, Skipped):
            skipped += 1
            emit(
                RatingSkippedEvent(
                    elapsed_s=budget.elapsed(),
                    index=index,
                    count=count,
                    ref=ref,
                    reason=outcome.reason,
                    stats=outcome.stats,
                )
            )
            continue
        rated.append(outcome.job.model_copy(update={"languages": languages[ref]}))
        emit(
            RatingEvent(
                elapsed_s=budget.elapsed(),
                index=index,
                count=count,
                ref=ref,
                stats=outcome.stats,
                fit=outcome.job.fit,
                suspect=outcome.job.rating_suspect,
            )
        )
    return rated, skipped, "done"


def _unrated(item: Prescored, languages: tuple[LanguageCheck, ...]) -> UnratedJob:
    details = item.ad.details
    return UnratedJob(
        ref=item.ad.ref,
        title=details.title,
        employer=details.employer,
        city=job_city(details, item.ad.place),
        link=ba_link(item.ad.ref),
        external_url=details.external_url,
        prescore=item.prescore,
        languages=languages,
    )
