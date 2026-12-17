"""Fetching every found ad in code.

The refs are taken round-robin across the searches (the first of each, then
the second of each, ...), so one search term cannot fill the cap. Ads are
fetched one after another; a failure is counted, never retried beyond the
client's own retries. The descriptions stay untrimmed.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from jobsuche_client import JobDetails, JobsucheError, JobSummary

from job_match_agent.board import JobBoard
from job_match_agent.pipeline.limits import Budget


@dataclass(frozen=True)
class FetchedAd:
    ref: str  # as found by the search
    details: JobDetails


@dataclass(frozen=True)
class Fetched:
    ads: tuple[FetchedAd, ...]  # in pick order
    failed: tuple[str, ...]  # refs whose details call failed
    not_read: tuple[str, ...]  # refs left when the time budget was spent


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


def found_refs(results: Sequence[Sequence[JobSummary]]) -> int:
    """How many distinct refs the searches found, before the cap."""
    return len({job.reference_number for jobs in results for job in jobs})


async def fetch_ads(board: JobBoard, refs: Sequence[str], *, budget: Budget) -> Fetched:
    """The details of ``refs``, one after another, until the time budget is
    spent."""
    ads: list[FetchedAd] = []
    failed: list[str] = []
    for position, ref in enumerate(refs):
        if budget.spent():
            return Fetched(tuple(ads), tuple(failed), tuple(refs[position:]))
        try:
            ads.append(FetchedAd(ref, await board.details(ref)))
        except JobsucheError:
            failed.append(ref)
    return Fetched(tuple(ads), tuple(failed), ())
