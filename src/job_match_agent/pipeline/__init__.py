"""The match run: searches, fetching every ad, pre-score and rating."""

from job_match_agent.pipeline.events import SearchEvent
from job_match_agent.pipeline.fetch import (
    Fetched,
    FetchedAd,
    fetch_ads,
    found_refs,
    pick_refs,
)
from job_match_agent.pipeline.limits import DEFAULT_MATCH_LIMITS, Budget, MatchLimits
from job_match_agent.pipeline.prescore import (
    Prescore,
    Prescored,
    ad_text,
    prescore_ads,
    top,
)
from job_match_agent.pipeline.search import (
    Search,
    Searched,
    profile_searches,
    run_searches,
)

__all__ = [
    "DEFAULT_MATCH_LIMITS",
    "Budget",
    "Fetched",
    "FetchedAd",
    "MatchLimits",
    "Prescore",
    "Prescored",
    "Search",
    "SearchEvent",
    "Searched",
    "ad_text",
    "fetch_ads",
    "found_refs",
    "pick_refs",
    "prescore_ads",
    "profile_searches",
    "run_searches",
    "top",
]
