"""The job board as the run uses it: a search and the details of one ad.

``JobsucheClient`` satisfies ``JobBoard``; tests pass a fake board.
"""

from typing import Protocol

from jobsuche_client import JobDetails, SearchResult


class JobBoard(Protocol):
    async def search(
        self,
        what: str | None = None,
        where: str | None = None,
        *,
        radius_km: int | None = None,
        size: int = 25,
    ) -> SearchResult: ...

    async def details(self, reference_number: str) -> JobDetails: ...
