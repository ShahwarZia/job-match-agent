"""What a match run reports: one typed event per step, the counts and the
result."""

from typing import Annotated, Literal

from pydantic import Field

from job_match_agent.agent.events import ModelCallEvent, StopEvent, ToolCallEvent
from job_match_agent.base import _Frozen
from job_match_agent.language.check import LanguageCheck
from job_match_agent.pipeline.filters import MinFit
from job_match_agent.pipeline.prescore import Prescore
from job_match_agent.pipeline.rate import CallStats, Fit, RatedJob

Mode = Literal["profile", "request"]
RatingStop = Literal["done", "time_budget"]

# Events. elapsed_s counts from the start of the run.


class SearchEvent(_Frozen):
    """One search at the BA, run by code (profile mode)."""

    kind: Literal["search"] = "search"
    elapsed_s: float
    what: str
    where: str
    radius_km: int
    results: int  # jobs returned; 0 after an error
    total: int  # jobs the BA has for the search; 0 after an error
    error: bool


class FetchEvent(_Frozen):
    kind: Literal["fetch"] = "fetch"
    elapsed_s: float
    found: int  # distinct refs the searches found
    picked: int  # refs taken, at most max_ads
    read: int
    failed: tuple[str, ...]
    gone: tuple[str, ...]  # the failed refs the BA no longer has
    not_read: int  # left when the time budget was spent


class PrescoreEvent(_Frozen):
    kind: Literal["prescore"] = "prescore"
    elapsed_s: float
    ads: int
    with_hits: int  # ads that name at least one profile skill
    best: int  # the highest score
    skills: int  # the profile's skills


class LanguageFilterEvent(_Frozen):
    """Ads with a required language gap left out before rating."""

    kind: Literal["language_filter"] = "language_filter"
    elapsed_s: float
    ads: int
    hidden: int


class RatingEvent(_Frozen):
    kind: Literal["rating"] = "rating"
    elapsed_s: float
    index: int  # 1-based, of count
    count: int
    ref: str
    stats: CallStats
    fit: Fit
    suspect: bool  # the rating's missing skills contradict the checks


class RatingSkippedEvent(_Frozen):
    """The rating reply could not be used; the run goes on."""

    kind: Literal["rating_skipped"] = "rating_skipped"
    elapsed_s: float
    index: int
    count: int
    ref: str
    reason: str
    stats: CallStats


class RatingStopEvent(_Frozen):
    """The time budget was spent before every chosen job was rated."""

    kind: Literal["rating_stop"] = "rating_stop"
    elapsed_s: float
    rated: int  # ratings tried, skipped ones included
    count: int


MatchEvent = Annotated[
    SearchEvent
    | ModelCallEvent
    | ToolCallEvent
    | StopEvent
    | FetchEvent
    | PrescoreEvent
    | LanguageFilterEvent
    | RatingEvent
    | RatingSkippedEvent
    | RatingStopEvent,
    Field(discriminator="kind"),
]


# The result


class Counts(_Frozen):
    mode: Mode
    ba_calls: int  # searches and ad fetches that reached the BA
    ba_errors: int  # failed calls, except ads that no longer exist
    found: int
    read: int
    failed: int
    gone: int  # of the failed ads: no longer at the BA
    not_read: int
    hidden_language: int  # ads hidden for a required language gap
    to_rate: int
    rated: int
    skipped: int
    rating_stop: RatingStop
    min_fit: MinFit | None  # the minimum fit asked for
    hidden_fit: int  # rated jobs hidden for a fit below min_fit


class UnratedJob(_Frozen):
    """A fetched job the model did not rate: not chosen, skipped, not
    reached, or hidden. Everything here comes from code."""

    ref: str
    title: str
    employer: str
    city: str | None
    link: str  # the BA's page of the job
    external_url: str | None  # the employer's own page, as the BA gives it
    prescore: Prescore
    languages: tuple[LanguageCheck, ...]


class MatchResult(_Frozen):
    counts: Counts
    jobs: tuple[RatedJob, ...]  # by fit, then pre-score
    unrated: tuple[UnratedJob, ...]  # could have been rated; by pre-score
    hidden: tuple[UnratedJob, ...]  # required language gap; by pre-score
    hidden_by_fit: tuple[RatedJob, ...]  # below min_fit; in the order of jobs
    events: tuple[MatchEvent, ...]
    duration_s: float
