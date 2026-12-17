"""The pre-score: which profile skills an ad names, counted in code.

Title plus description are searched for each profile skill as a whole
phrase, normalized as in the profile check. The score is the number of
skills found; it picks the ads the model rates and orders jobs of one fit.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from job_match_agent.base import _Frozen
from job_match_agent.pipeline.fetch import FetchedAd
from job_match_agent.text import PhraseMatcher


class Prescore(_Frozen):
    hits: tuple[str, ...]  # the profile skills the ad names, in profile order
    total: int  # the profile's skills

    @property
    def score(self) -> int:
        return len(self.hits)


@dataclass(frozen=True)
class Prescored:
    ad: FetchedAd
    prescore: Prescore


def ad_text(ad: FetchedAd) -> str:
    """Title and untrimmed description: the text the pre-score and the
    rating checks search."""
    return f"{ad.details.title or ''}\n{ad.details.description or ''}"


def prescore_ads(ads: Sequence[FetchedAd], skills: Sequence[str]) -> list[Prescored]:
    """Every ad with its pre-score, in the order given."""
    matcher = PhraseMatcher(skills)
    return [
        Prescored(ad, Prescore(hits=matcher.found_in(ad_text(ad)), total=len(skills)))
        for ad in ads
    ]


def top(prescored: Sequence[Prescored], count: int) -> list[Prescored]:
    """The ``count`` ads with the highest score; ties keep the order given,
    which is the round-robin BA order."""
    return sorted(prescored, key=lambda item: -item.prescore.score)[:count]
