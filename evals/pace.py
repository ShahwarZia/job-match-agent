"""A job board that is asked at most once per second."""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable

from jobsuche_client import JobDetails, SearchResult

from job_match_agent.board import JobBoard

MIN_INTERVAL_S = 1.0


class PacedBoard:
    """``JobBoard`` with a pause between calls, measured from the end of the
    last call, failed ones included. Build ``JobsucheClient`` with a
    ``backoff_base`` of at least 1 s, so its retries keep the pace too."""

    def __init__(
        self,
        board: JobBoard,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._board = board
        self._clock = clock
        self._sleep = sleep
        self._last_end = -math.inf

    async def search(
        self,
        what: str | None = None,
        where: str | None = None,
        *,
        radius_km: int | None = None,
        size: int = 25,
    ) -> SearchResult:
        await self._wait()
        try:
            return await self._board.search(what, where, radius_km=radius_km, size=size)
        finally:
            self._last_end = self._clock()

    async def details(self, reference_number: str) -> JobDetails:
        await self._wait()
        try:
            return await self._board.details(reference_number)
        finally:
            self._last_end = self._clock()

    async def _wait(self) -> None:
        delay = self._last_end + MIN_INTERVAL_S - self._clock()
        if delay > 0:
            await self._sleep(delay)
