"""What a match run reports: one typed event per step."""

from typing import Literal

from job_match_agent.base import _Frozen

# Events. elapsed_s counts from the start of the run.


class SearchEvent(_Frozen):
    """One search at the BA, run by code (profile mode)."""

    kind: Literal["search"] = "search"
    elapsed_s: float
    what: str
    where: str | None
    radius_km: int | None
    results: int  # jobs returned; 0 after an error
    total: int  # jobs the BA has for the search; 0 after an error
    error: bool
