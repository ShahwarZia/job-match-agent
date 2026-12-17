"""The frozen ads and their labels: file formats, loading and checks.

``data/evals/rating/ads.json`` holds the ads with their texts and stays on
this PC. ``evals/rating/labels.json`` holds one fit label per ad, with its
ref and title, and is committed.
"""

from collections import Counter
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Literal, Self

from jobsuche_client import JobDetails
from jobsuche_client.models import Address, Location
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.files import DatasetError, load_file
from job_match_agent.pipeline.fetch import FetchedAd
from job_match_agent.pipeline.rate import FIT_ORDER, Fit
from job_match_agent.tools.results import first_city

_ROOT = Path(__file__).resolve().parents[2]
ADS_PATH = _ROOT / "data" / "evals" / "rating" / "ads.json"
LABELS_PATH = _ROOT / "evals" / "rating" / "labels.json"
SAMPLE_PROFILE = _ROOT / "samples" / "profile_sample.json"


class _Strict(BaseModel):
    """The labels are edited by hand, so an unknown field is a typo."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Query(_Strict):
    what: str
    where: str
    radius_km: int
    size: int


class FrozenAd(_Strict):
    """The parts of an ad that the rating reads."""

    ref: str = Field(min_length=1)
    title: str
    employer: str
    city: str | None
    description: str

    @classmethod
    def from_fetched(cls, ad: FetchedAd) -> Self:
        return cls(
            ref=ad.ref,
            title=ad.details.title,
            employer=ad.details.employer,
            city=first_city(ad.details),
            description=ad.details.description or "",
        )

    def to_fetched(self) -> FetchedAd:
        """The ad as the rating code takes it: same prompt, same ad text."""
        locations = (
            [] if self.city is None else [Location(address=Address(city=self.city))]
        )
        details = JobDetails(
            reference_number=self.ref,
            title=self.title,
            employer=self.employer,
            offer_type="ARBEIT",
            locations=locations,
            description=self.description,
        )
        return FetchedAd(self.ref, details)


class AdsFile(_Strict):
    frozen: date
    queries: tuple[Query, ...]
    ads: tuple[FrozenAd, ...]

    @model_validator(mode="after")
    def _unique_refs(self) -> Self:
        _refuse_repeats(ad.ref for ad in self.ads)
        return self


class LabeledAd(_Strict):
    ref: str = Field(min_length=1)
    title: str
    label: Fit


class LabelsFile(_Strict):
    ads: tuple[LabeledAd, ...]

    @model_validator(mode="after")
    def _unique_refs(self) -> Self:
        _refuse_repeats(ad.ref for ad in self.ads)
        return self


class UnlabeledAd(_Strict):
    """One ad of the template; its empty label fails ``load_labels``."""

    ref: str
    title: str
    label: Literal[""] = ""


class LabelsTemplate(_Strict):
    ads: tuple[UnlabeledAd, ...]


def _refuse_repeats(refs: Iterable[str]) -> None:
    repeated = sorted(ref for ref, count in Counter(refs).items() if count > 1)
    if repeated:
        raise ValueError(f"repeated refs: {', '.join(repeated)}")


def template(ads: AdsFile) -> LabelsTemplate:
    """The label file for ``ads``, in the same order, for the labeler."""
    return LabelsTemplate(
        ads=tuple(UnlabeledAd(ref=ad.ref, title=ad.title) for ad in ads.ads)
    )


def load_ads(path: Path) -> AdsFile:
    return load_file(path, AdsFile)


def load_labels(path: Path) -> LabelsFile:
    """The finished labels: an empty or unknown label is an error."""
    return load_file(path, LabelsFile)


def check_same_ads(ads: AdsFile, labels: LabelsFile) -> None:
    """Raise unless every ad has a label and every label an ad."""
    frozen = {ad.ref for ad in ads.ads}
    labeled = {ad.ref for ad in labels.ads}
    problems = [
        f"{text}: {', '.join(sorted(refs))}"
        for text, refs in (
            ("ads without a label", frozen - labeled),
            ("labels without an ad", labeled - frozen),
        )
        if refs
    ]
    if problems:
        raise DatasetError("the labels do not match the ads", problems)


def describe(labels: LabelsFile) -> str:
    """The label mix, such as "3 ads: strong 1, partial 0, weak 2"."""
    counts = Counter(ad.label for ad in labels.ads)
    mix = ", ".join(f"{fit} {counts[fit]}" for fit in FIT_ORDER)
    return f"{len(labels.ads)} ads: {mix}"
