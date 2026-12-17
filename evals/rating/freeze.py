"""Choosing the ads of the rating experiment.

The profile's search terms are searched in four cities. The ads found are
fetched round-robin across the searches, pre-scored and ranked, and the
picks are spread evenly across that ranking, so ads with many and with few
of the profile's skills all occur.
"""

from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date

from jobsuche_client import JobsucheError, JobSummary

from evals.rating.dataset import AdsFile, FrozenAd, Query
from job_match_agent.board import JobBoard
from job_match_agent.pipeline.fetch import FetchedAd, found_refs, pick_refs
from job_match_agent.pipeline.prescore import Prescored, prescore_ads, top
from job_match_agent.profile.model import Profile
from job_match_agent.text import normalize

CITIES = ("Kiel", "Hamburg", "Berlin", "München")
SEARCH_SIZE = 25
POOL_ADS = 150
PICKED_ADS = 50
MAX_PER_EMPLOYER = 3


class FreezeError(Exception):
    """The ads cannot be frozen. Nothing is written."""


@dataclass(frozen=True)
class Pool:
    """The fetched ads in round-robin order, and what happened to others."""

    ads: tuple[FetchedAd, ...]
    found: int  # distinct refs in all searches
    failed: int  # details calls that failed
    empty: int  # no description
    repeats: int  # the same text under another ref


def queries(profile: Profile) -> list[Query]:
    """Every search term of the profile in every city."""
    return [
        Query(what=term, where=city, radius_km=profile.radius_km, size=SEARCH_SIZE)
        for city in CITIES
        for term in profile.search_terms
    ]


async def fetch_pool(
    board: JobBoard, searches: Sequence[Query], *, size: int = POOL_ADS
) -> Pool:
    """Up to ``size`` ads with a description, each text once.

    A failed search raises: the file records every query as searched. A
    failed details call is only counted; the next ref takes its place.
    """
    results: list[Sequence[JobSummary]] = []
    for query in searches:
        try:
            result = await board.search(
                query.what, query.where, radius_km=query.radius_km, size=query.size
            )
        except JobsucheError as exc:
            raise FreezeError(
                f'the search "{query.what}" in {query.where} failed ({exc}); run again'
            ) from None
        results.append(result.jobs[: query.size])

    found = found_refs(results)
    ads: list[FetchedAd] = []
    texts: set[str] = set()
    failed = empty = repeats = 0
    for ref in pick_refs(results, cap=found):
        if len(ads) == size:
            break
        try:
            details = await board.details(ref)
        except JobsucheError:
            failed += 1
            continue
        text = normalize(details.description or "")
        if not text:
            empty += 1
        elif text in texts:
            repeats += 1
        else:
            texts.add(text)
            ads.append(FetchedAd(ref, details))
    return Pool(tuple(ads), found, failed, empty, repeats)


def pick_even(
    ranked: Sequence[Prescored],
    *,
    count: int = PICKED_ADS,
    max_per_employer: int = MAX_PER_EMPLOYER,
) -> list[Prescored]:
    """``count`` ads at evenly spaced ranks. A rank whose ad is taken, or
    whose employer has its share, is replaced by the nearest free one."""
    employers = [normalize(item.ad.details.employer) for item in ranked]
    taken: set[int] = set()
    used: Counter[str] = Counter()
    for index in range(count):
        target = (2 * index + 1) * len(ranked) // (2 * count)
        free = [
            rank
            for rank, employer in enumerate(employers)
            if rank not in taken and used[employer] < max_per_employer
        ]
        if not free:
            raise FreezeError(
                f"only {len(taken)} of {count} ads can be picked from {len(ranked)} "
                f"with at most {max_per_employer} per employer"
            )
        rank = _nearest(free, target)
        taken.add(rank)
        used[employers[rank]] += 1
    return [ranked[rank] for rank in sorted(taken)]


def _nearest(ranks: Collection[int], target: int) -> int:
    return min(ranks, key=lambda rank: (abs(rank - target), rank))


def freeze(
    pool: Pool, searches: Sequence[Query], skills: Sequence[str], today: date
) -> tuple[AdsFile, list[str]]:
    """The ads file, and the counts to print. The ads are sorted by ref, and
    the pre-score is not stored, so the labeler sees neither."""
    ranked = top(prescore_ads(pool.ads, skills), len(pool.ads))
    picked = pick_even(ranked)
    ads = sorted(
        (FrozenAd.from_fetched(item.ad) for item in picked), key=lambda ad: ad.ref
    )
    summary = [
        f"{pool.found} ads found, {len(ranked)} in the pool ({pool.failed} failed, "
        f"{pool.empty} without a description, {pool.repeats} repeats)",
        f"pool, {_spread(ranked)}",
        f"picked {len(picked)}, {_spread(picked)}",
    ]
    return AdsFile(frozen=today, queries=tuple(searches), ads=tuple(ads)), summary


def _spread(items: Sequence[Prescored]) -> str:
    counts = Counter(item.prescore.score for item in items)
    return "ads per pre-score: " + ", ".join(
        f"{score}: {counts[score]}" for score in sorted(counts)
    )
