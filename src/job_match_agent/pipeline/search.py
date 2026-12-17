"""The searches of profile mode, run by code without a model call.

The first search terms of the profile, as stored (German first), each with
the profile's city and radius. Only these short terms and the city leave
the PC, as with the ``search_jobs`` tool.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from jobsuche_client import JobsucheError, JobSummary

from job_match_agent.board import JobBoard
from job_match_agent.budget import Budget
from job_match_agent.pipeline.events import SearchEvent
from job_match_agent.pipeline.limits import MatchLimits
from job_match_agent.profile.model import Profile


@dataclass(frozen=True)
class Search:
    what: str
    where: str
    radius_km: int


@dataclass(frozen=True)
class Searched:
    """The job lists of the successful searches, in search order, each in
    BA order, with the place of each, and how many searches reached the BA
    and failed."""

    results: tuple[tuple[JobSummary, ...], ...]
    places: tuple[str, ...]  # one per result
    calls: int
    errors: int


def profile_searches(profile: Profile, limits: MatchLimits) -> list[Search]:
    """The first ``limits.profile_searches`` search terms in the profile's
    city. Empty without a city: profile mode needs one."""
    if profile.city is None:
        return []
    return [
        Search(term, profile.city, profile.radius_km)
        for term in profile.search_terms[: limits.profile_searches]
    ]


async def run_searches(
    board: JobBoard,
    searches: Sequence[Search],
    *,
    size: int,
    budget: Budget,
    emit: Callable[[SearchEvent], None],
) -> Searched:
    """Run ``searches`` one after another until the time budget is spent.
    A failed search is counted and emitted, never retried here."""
    results: list[tuple[JobSummary, ...]] = []
    places: list[str] = []
    calls = errors = 0
    for search in searches:
        if budget.spent():
            break
        calls += 1
        try:
            found = await board.search(
                search.what, search.where, radius_km=search.radius_km, size=size
            )
        except JobsucheError:
            errors += 1
            emit(_event(search, budget, results=0, total=0, error=True))
            continue
        jobs = tuple(found.jobs[:size])
        results.append(jobs)
        places.append(search.where)
        emit(_event(search, budget, results=len(jobs), total=found.total, error=False))
    return Searched(tuple(results), tuple(places), calls, errors)


def _event(
    search: Search, budget: Budget, *, results: int, total: int, error: bool
) -> SearchEvent:
    return SearchEvent(
        elapsed_s=budget.elapsed(),
        what=search.what,
        where=search.where,
        radius_km=search.radius_km,
        results=results,
        total=total,
        error=error,
    )
