"""Job-search tools the model may call: ``search_jobs`` and ``get_job_details``.

Privacy: the argument length limits keep CV text out of BA queries, so only
short search terms leave the PC. Facts for the report come from
``JobTools.details``, never from the model's retelling of a tool result.
"""

import json
from collections.abc import Mapping

from jobsuche_client import JobBase, JobDetails, JobsucheClient, JobsucheError
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from job_match_agent.llm.chat import ToolCall, ToolMessage, ToolSpec
from job_match_agent.schema import compact_errors, model_schema

SEARCH_JOBS = "search_jobs"
GET_JOB_DETAILS = "get_job_details"
MAX_PAGE_SIZE = 500  # JobsucheClient.search accepts size 1 to 500
MAX_HINT_REFS = 5  # refs named in a next-steps hint; each costs prompt tokens
ERROR_PREFIX = "Error: "


def is_error_result(content: str) -> bool:
    """True if a tool result reports an error, also after a ``Note:`` line.

    Results are compact JSON or one-line texts, so a real newline only ever
    follows the ``Note:`` line.
    """
    return content.startswith(ERROR_PREFIX) or f"\n{ERROR_PREFIX}" in content


class _Args(BaseModel):
    """Tool arguments: whitespace is stripped, unknown arguments are ignored.

    ``JobTools`` tells the model which unknown arguments it ignored, which is
    cheaper on CPU than rejecting the call and spending another model turn.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")


# No docstrings on the argument models: Pydantic would copy them into the
# schema as a top-level description, repeating the ToolSpec description.


class SearchJobsArgs(_Args):
    what: str = Field(
        min_length=2,
        max_length=80,
        description=(
            "Job title or skill keywords, e.g. 'Softwareentwickler Python'. "
            "Short search terms only."
        ),
    )
    where: str = Field(
        min_length=2,
        max_length=60,
        description="City or region in Germany, e.g. 'Hamburg'.",
    )
    radius_km: int = Field(
        default=25, ge=0, le=100, description="Search radius around 'where' in km."
    )


class JobDetailsArgs(_Args):
    ref: str = Field(
        min_length=1, description="The 'ref' of a job returned by search_jobs."
    )


_ARG_MODELS: dict[str, type[_Args]] = {
    SEARCH_JOBS: SearchJobsArgs,
    GET_JOB_DETAILS: JobDetailsArgs,
}


class _InvalidArguments(Exception):
    """Tool arguments failed validation. The message is the tool result."""


class JobTools:
    """The job-search tools of one agent run, with per-run call limits.

    ``dispatch`` turns every expected problem into a short ``Error: ...`` tool
    result for the model and lets unexpected exceptions propagate.
    """

    def __init__(
        self,
        client: JobsucheClient,
        *,
        max_searches: int = 2,
        max_details: int = 4,
        max_results: int = 10,
        max_description_chars: int = 1500,
    ) -> None:
        if max_searches < 1:
            raise ValueError(f"max_searches must be >= 1, got {max_searches}")
        if max_details < 1:
            raise ValueError(f"max_details must be >= 1, got {max_details}")
        if not 1 <= max_results <= MAX_PAGE_SIZE:
            raise ValueError(
                f"max_results must be between 1 and {MAX_PAGE_SIZE}, got {max_results}"
            )
        if max_description_chars < 1:
            raise ValueError(
                f"max_description_chars must be >= 1, got {max_description_chars}"
            )
        self._client = client
        self._max_searches = max_searches
        self._max_details = max_details
        self._max_results = max_results
        self._max_description_chars = max_description_chars
        self._searches = 0
        self._detail_fetches = 0
        self._job_board_calls = 0
        self._job_board_errors = 0
        self._repeated_calls = 0
        self._seen: dict[str, None] = {}  # ordered set of refs, first seen first
        self._details: dict[str, JobDetails] = {}
        self._requested: set[str] = set()  # refs whose details call was counted
        self._searched: set[tuple[str, str, int]] = set()  # successful searches

    @property
    def max_details(self) -> int:
        """Most ``get_job_details`` calls that reach the BA in one run."""
        return self._max_details

    @property
    def job_board_calls(self) -> int:
        """Calls to the BA API in this run, failed ones included."""
        return self._job_board_calls

    @property
    def job_board_errors(self) -> int:
        """Calls to the BA API in this run that raised ``JobsucheError``."""
        return self._job_board_errors

    @property
    def repeated_calls(self) -> int:
        """Calls answered with a note that their result was returned earlier."""
        return self._repeated_calls

    @property
    def seen_refs(self) -> tuple[str, ...]:
        """Refs returned by ``search_jobs`` in this run, in first-seen order."""
        return tuple(self._seen)

    @property
    def details(self) -> Mapping[str, JobDetails]:
        """Full, untrimmed details fetched in this run, keyed by requested ref."""
        return self._details

    def specs(self) -> tuple[ToolSpec, ...]:
        """The tool specs to send to the model.

        They state the per-run limits from the settings, never the calls left,
        so they stay the same in every call and the prompt cache stays valid.
        """
        return (
            ToolSpec(
                name=SEARCH_JOBS,
                description=(
                    "Search the job board of the Bundesagentur für Arbeit "
                    f"(Germany). Returns at most {self._max_results} jobs as JSON: "
                    "{total, jobs: [{ref, title, employer, city}]}. "
                    f"At most {_calls(self._max_searches)} per run."
                ),
                parameters=model_schema(SearchJobsArgs),
            ),
            ToolSpec(
                name=GET_JOB_DETAILS,
                description=(
                    "Get the ad of one job found by search_jobs, by its ref. "
                    "Returns JSON: {ref, title, employer, city, description, "
                    "truncated}. The description is cut to "
                    f"{self._max_description_chars} characters. "
                    f"At most {_calls(self._max_details)} per run."
                ),
                parameters=model_schema(JobDetailsArgs),
            ),
        )

    async def dispatch(self, call: ToolCall) -> ToolMessage:
        """Run one tool call and return its result for the model."""
        return ToolMessage(tool_name=call.name, content=await self._run(call))

    async def _run(self, call: ToolCall) -> str:
        args_model = _ARG_MODELS.get(call.name)
        if args_model is None:
            return (
                f"Error: unknown tool {call.name!r}. "
                f"Valid tools: {', '.join(_ARG_MODELS)}."
            )
        ignored = [
            name for name in call.arguments if name not in args_model.model_fields
        ]
        note = (
            f"Note: ignored unknown arguments: {', '.join(ignored)}.\n"
            if ignored
            else ""
        )
        try:
            # _ARG_MODELS has exactly these two tools.
            if call.name == SEARCH_JOBS:
                body = await self._search(_parse(SearchJobsArgs, call))
            else:
                body = await self._job_details(_parse(JobDetailsArgs, call))
        except _InvalidArguments as exc:
            body = str(exc)
        except JobsucheError as exc:
            self._job_board_errors += 1
            body = _job_board_error(exc)
        return note + body

    async def _search(self, args: SearchJobsArgs) -> str:
        key = _search_key(args)
        if key in self._searched:
            self._repeated_calls += 1
            return (
                "Note: the results of this search were already returned earlier "
                f"in this conversation. {self._next_steps()}"
            )
        if self._searches >= self._max_searches:
            return (
                f"Error: search limit reached ({self._max_searches} per run). "
                f"{self._next_steps()}"
            )
        # Counted before the call: a failing API must not earn extra attempts.
        self._searches += 1
        self._job_board_calls += 1
        result = await self._client.search(
            args.what, args.where, radius_km=args.radius_km, size=self._max_results
        )
        # Remembered only on success: a failed search may be tried again.
        self._searched.add(key)
        jobs = result.jobs[: self._max_results]
        for job in jobs:
            self._seen[job.reference_number] = None
        return _to_json(
            {
                "total": result.total,
                "jobs": [
                    {
                        "ref": job.reference_number,
                        "title": job.title,
                        "employer": job.employer,
                        "city": first_city(job),
                    }
                    for job in jobs
                ],
            }
        )

    async def _job_details(self, args: JobDetailsArgs) -> str:
        ref = args.ref
        if ref not in self._seen:
            if not self._seen:
                return (
                    f"Error: unknown ref {ref!r}. No refs are known yet: "
                    "call search_jobs first."
                )
            return f"Error: unknown ref {ref!r}. Valid refs: {', '.join(self._seen)}."
        if ref in self._details:
            self._repeated_calls += 1
            return (
                f"Note: the details of {ref} were already returned earlier "
                f"in this conversation. {self._next_steps()}"
            )
        if self._detail_fetches >= self._max_details:
            return (
                f"Error: details limit reached ({self._max_details} per run). "
                f"{self._next_steps()}"
            )
        # Counted before the call: a failing API must not earn extra attempts.
        self._detail_fetches += 1
        self._job_board_calls += 1
        self._requested.add(ref)
        details = await self._client.details(ref)
        self._details[ref] = details
        description = details.description or ""
        return _to_json(
            {
                "ref": ref,
                "title": details.title,
                "employer": details.employer,
                "city": first_city(details),
                "description": description[: self._max_description_chars],
                "truncated": len(description) > self._max_description_chars,
            }
        )

    def _next_steps(self) -> str:
        """The calls still possible, for a result that brings no new data.

        A new search is offered only while details can still be fetched: its
        refs would be useless otherwise.
        """
        details_left = self._detail_fetches < self._max_details
        refs = (
            [ref for ref in self._seen if ref not in self._requested][:MAX_HINT_REFS]
            if details_left
            else []
        )
        steps: list[str] = []
        listed = ""
        if refs:
            listed = f"Refs not fetched yet: {', '.join(refs)}. "
            steps.append("call get_job_details with one of them")
        if details_left and self._searches < self._max_searches:
            steps.append("search with other words")
        if not steps:
            return (
                "Nothing more can be fetched in this run, so reply without a tool call."
            )
        return (
            f"{listed}Next: {', '.join(steps)}, "
            "or reply without a tool call if you have enough."
        )


def _parse[A: _Args](model: type[A], call: ToolCall) -> A:
    """Validate ``call.arguments``; raise ``_InvalidArguments`` with a short text."""
    try:
        return model.model_validate(call.arguments)
    except ValidationError as exc:
        raise _InvalidArguments(
            f"Error: invalid arguments for {call.name}: {compact_errors(exc)}"
        ) from None


def _calls(count: int) -> str:
    return "1 call" if count == 1 else f"{count} calls"


def _search_key(args: SearchJobsArgs) -> tuple[str, str, int]:
    """Searches that differ only in case or whitespace get the same key."""
    return (_normalize(args.what), _normalize(args.where), args.radius_km)


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _job_board_error(exc: JobsucheError) -> str:
    """Short text for a BA failure, without the URL."""
    if exc.status_code is None:
        return "Error: the job board did not respond."
    return f"Error: the job board returned HTTP {exc.status_code}."


def first_city(job: JobBase) -> str | None:
    """The first city among the job's locations, if any."""
    for location in job.locations:
        if location.address is not None and location.address.city:
            return location.address.city
    return None


def _to_json(value: JsonValue) -> str:
    """Compact JSON with umlauts kept as they are: fewer prompt tokens."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
