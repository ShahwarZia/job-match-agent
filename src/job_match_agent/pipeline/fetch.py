"""Fetching every found ad in code.

The refs are taken round-robin across the searches (the first of each, then
the second of each, ...), so one search term cannot fill the cap. Ads are
fetched one after another; a failure is counted, never retried beyond the
client's own retries. A 404 means the ad was taken down after the search
found it: it is a failure, but not an error of the BA. The descriptions stay
untrimmed.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from jobsuche_client import JobDetails, JobsucheError, JobSummary

from job_match_agent.board import JobBoard
from job_match_agent.budget import Budget

NOT_FOUND = 404  # the BA's answer for an ad that was taken down


@dataclass(frozen=True)
class FetchedAd:
    ref: str  # as found by the search
    details: JobDetails
    place: str | None = None  # where the first search that found it searched


@dataclass(frozen=True)
class Fetched:
    ads: tuple[FetchedAd, ...]  # in pick order
    failed: tuple[str, ...]  # refs whose details call failed
    not_read: tuple[str, ...]  # refs left when the time budget was spent
    gone: tuple[str, ...]  # the failed refs the BA no longer has (404)


def pick_refs(results: Sequence[Sequence[JobSummary]], cap: int) -> list[str]:
    """At most ``cap`` distinct refs, round-robin across ``results``."""
    picked: dict[str, None] = {}  # an ordered set
    longest = max((len(jobs) for jobs in results), default=0)
    for index in range(longest):
        for jobs in results:
            if len(picked) >= cap:
                return list(picked)
            if index < len(jobs):
                picked[jobs[index].reference_number] = None
    return list(picked)


def ref_places(
    results: Sequence[Sequence[JobSummary]], places: Sequence[str]
) -> dict[str, str]:
    """Each ref with the place of the first search that found it."""
    found: dict[str, str] = {}
    for jobs, place in zip(results, places, strict=True):
        for job in jobs:
            found.setdefault(job.reference_number, place)
    return found


def found_refs(results: Sequence[Sequence[JobSummary]]) -> int:
    """How many distinct refs the searches found, before the cap."""
    return len({job.reference_number for jobs in results for job in jobs})


async def fetch_ads(
    board: JobBoard,
    refs: Sequence[str],
    *,
    budget: Budget,
    places: Mapping[str, str] | None = None,
) -> Fetched:
    """The details of ``refs``, one after another, until the time budget is
    spent. Each ad keeps its place from ``places``, if there."""
    places = places or {}
    ads: list[FetchedAd] = []
    failed: list[str] = []
    gone: list[str] = []
    for position, ref in enumerate(refs):
        if budget.spent():
            return Fetched(
                tuple(ads), tuple(failed), tuple(refs[position:]), tuple(gone)
            )
        try:
            ads.append(FetchedAd(ref, await board.details(ref), places.get(ref)))
        except JobsucheError as exc:
            failed.append(ref)
            if exc.status_code == NOT_FOUND:
                gone.append(ref)
    return Fetched(tuple(ads), tuple(failed), (), tuple(gone))
