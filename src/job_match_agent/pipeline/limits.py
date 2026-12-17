"""The bounds of one match run."""

from pydantic import Field

from job_match_agent.base import _Frozen

MAX_RATE = 10  # most jobs rated in one run: --rate takes 1 to this


class MatchLimits(_Frozen):
    """Bounds of one match run. Every loop of the run is bounded by these."""

    time_budget_s: float = Field(default=600.0, gt=0)
    profile_searches: int = Field(default=4, ge=1)  # search terms in profile mode
    search_results: int = Field(default=25, ge=1, le=500)  # per search, at the BA
    max_ads: int = Field(default=30, ge=1)  # ads fetched in one run
    rate: int = Field(default=5, ge=1, le=MAX_RATE)  # jobs rated, one call each
    gather_calls: int = Field(default=3, ge=2)  # model calls in request mode
    gather_searches: int = Field(default=2, ge=1)  # searches in request mode
    shown_results: int = Field(default=10, ge=1)  # jobs a search shows the model


DEFAULT_MATCH_LIMITS = MatchLimits()
