"""The one tool of request mode: ``search_jobs``.

The model only chooses the searches: every job found is fetched and rated
by the run afterwards. So a search asks the BA for up to ``search_size``
jobs, keeps all of them for the run, and shows the model the first
``shown_results`` without refs, which it no longer needs.

Privacy: the argument length limits keep CV text out of BA queries.
"""

from jobsuche_client import JobsucheError, JobSummary

from job_match_agent.board import JobBoard
from job_match_agent.llm.chat import ToolCall, ToolMessage, ToolSpec
from job_match_agent.schema import model_schema
from job_match_agent.text import normalize, phrase_pattern
from job_match_agent.tools.args import (
    SEARCH_JOBS,
    SearchJobsArgs,
    _InvalidArguments,
    _parse,
)
from job_match_agent.tools.notes import repeat_search_note, search_next_steps
from job_match_agent.tools.results import _job_board_error, _to_json, job_city

MAX_PAGE_SIZE = 500  # JobsucheClient.search accepts size 1 to 500


class SearchTools:
    """``search_jobs`` for one run, with its call limit.

    ``dispatch`` turns every expected problem into a short ``Error: ...`` tool
    result for the model and lets unexpected exceptions propagate.
    """

    def __init__(
        self,
        board: JobBoard,
        *,
        max_searches: int = 2,
        search_size: int = 25,
        shown_results: int = 10,
    ) -> None:
        if max_searches < 1:
            raise ValueError(f"max_searches must be >= 1, got {max_searches}")
        if not 1 <= search_size <= MAX_PAGE_SIZE:
            raise ValueError(
                f"search_size must be between 1 and {MAX_PAGE_SIZE}, got {search_size}"
            )
        if shown_results < 1:
            raise ValueError(f"shown_results must be >= 1, got {shown_results}")
        self._board = board
        self._max_searches = max_searches
        self._search_size = search_size
        self._shown_results = shown_results
        self._searches = 0
        self._job_board_errors = 0
        self._repeated_calls = 0
        self._results: list[tuple[JobSummary, ...]] = []
        self._places: list[str] = []  # the where of each successful search
        self._searched: set[tuple[str, str, int]] = set()  # successful searches

    @property
    def job_board_calls(self) -> int:
        """Calls to the BA API in this run, failed ones included."""
        return self._searches

    @property
    def job_board_errors(self) -> int:
        """Calls to the BA API in this run that raised ``JobsucheError``."""
        return self._job_board_errors

    @property
    def repeated_calls(self) -> int:
        """Calls answered with a note that their result was returned earlier."""
        return self._repeated_calls

    @property
    def results(self) -> tuple[tuple[JobSummary, ...], ...]:
        """The jobs of each successful search, in search order, each in BA
        order: all of them, not only the ones shown to the model."""
        return tuple(self._results)

    @property
    def places(self) -> tuple[str, ...]:
        """The place of each successful search, in the order of ``results``."""
        return tuple(self._places)

    def specs(self) -> tuple[ToolSpec, ...]:
        """The tool spec. It states the limit from the settings, never the
        calls left, so it stays the same in every call."""
        calls = "1 call" if self._max_searches == 1 else f"{self._max_searches} calls"
        return (
            ToolSpec(
                name=SEARCH_JOBS,
                description=(
                    "Search the job board of the Bundesagentur für Arbeit "
                    "(Germany). Shows at most "
                    f"{self._shown_results} jobs as JSON: "
                    "{total, jobs: [{title, employer, city}]}. Every job found "
                    f"is read and rated after you finish. At most {calls} per run."
                ),
                parameters=model_schema(SearchJobsArgs),
            ),
        )

    async def dispatch(self, call: ToolCall) -> ToolMessage:
        """Run one tool call and return its result for the model."""
        return ToolMessage(tool_name=call.name, content=await self._run(call))

    async def _run(self, call: ToolCall) -> str:
        if call.name != SEARCH_JOBS:
            return f"Error: unknown tool {call.name!r}. Valid tools: {SEARCH_JOBS}."
        ignored = [
            name for name in call.arguments if name not in SearchJobsArgs.model_fields
        ]
        note = (
            f"Note: ignored unknown arguments: {', '.join(ignored)}.\n"
            if ignored
            else ""
        )
        try:
            body = await self._search(_parse(SearchJobsArgs, call))
        except _InvalidArguments as exc:
            body = str(exc)
        except JobsucheError as exc:
            self._job_board_errors += 1
            body = _job_board_error(exc)
        return note + body

    async def _search(self, args: SearchJobsArgs) -> str:
        if phrase_pattern(args.where).search(normalize(args.what)):
            # Live runs put the city into the search term; the BA then finds
            # only ads that name it in the title.
            return (
                "Error: what must not name the place. Put job titles or skills "
                "into what and the place into where only."
            )
        key = (_plain(args.what), _plain(args.where), args.radius_km)
        if key in self._searched:
            self._repeated_calls += 1
            return repeat_search_note(self._next_steps())
        if self._searches >= self._max_searches:
            return (
                f"Error: search limit reached ({self._max_searches} per run). "
                f"{self._next_steps()}"
            )
        # Counted before the call: a failing API must not earn extra attempts.
        self._searches += 1
        found = await self._board.search(
            args.what, args.where, radius_km=args.radius_km, size=self._search_size
        )
        # Remembered only on success: a failed search may be tried again.
        self._searched.add(key)
        jobs = tuple(found.jobs[: self._search_size])
        self._results.append(jobs)
        self._places.append(args.where)
        return _to_json(
            {
                "total": found.total,
                "jobs": [
                    {
                        "title": job.title,
                        "employer": job.employer,
                        "city": job_city(job, args.where),
                    }
                    for job in jobs[: self._shown_results]
                ],
            }
        )

    def _next_steps(self) -> str:
        return search_next_steps(
            searches=self._searches, max_searches=self._max_searches
        )


def _plain(text: str) -> str:
    """Searches that differ only in case or whitespace are the same."""
    return " ".join(text.split()).casefold()
