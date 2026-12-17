"""The bounds of one match run, and its time budget."""

import time
from collections.abc import Callable

from pydantic import Field

from job_match_agent.base import _Frozen


class MatchLimits(_Frozen):
    """Bounds of one match run. Every loop of the run is bounded by these."""

    time_budget_s: float = Field(default=600.0, gt=0)
    profile_searches: int = Field(default=4, ge=1)  # search terms in profile mode
    search_results: int = Field(default=25, ge=1, le=500)  # per search, at the BA
    max_ads: int = Field(default=30, ge=1)  # ads fetched in one run


DEFAULT_MATCH_LIMITS = MatchLimits()


class Budget:
    """The run's clock: seconds since the start, and whether the time budget
    is spent. Every step checks it before it starts something new."""

    def __init__(
        self, seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._seconds = seconds
        self._clock = clock
        self._start = clock()

    def elapsed(self) -> float:
        return self._clock() - self._start

    def left(self) -> float:
        return self._seconds - self.elapsed()

    def spent(self) -> bool:
        return self.left() <= 0
