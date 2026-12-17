"""The job-search tools the model may call: search_jobs and get_job_details."""

from job_match_agent.tools.args import (
    GET_JOB_DETAILS,
    SEARCH_JOBS,
    JobDetailsArgs,
    SearchJobsArgs,
)
from job_match_agent.tools.jobs import JobTools
from job_match_agent.tools.notes import (
    MAX_HINT_REFS,
    next_steps,
    repeat_details_note,
    repeat_search_note,
    search_next_steps,
)
from job_match_agent.tools.results import ERROR_PREFIX, first_city, is_error_result
from job_match_agent.tools.search import MAX_PAGE_SIZE, SearchTools

__all__ = [
    "ERROR_PREFIX",
    "GET_JOB_DETAILS",
    "MAX_HINT_REFS",
    "MAX_PAGE_SIZE",
    "SEARCH_JOBS",
    "JobDetailsArgs",
    "JobTools",
    "SearchJobsArgs",
    "SearchTools",
    "first_city",
    "is_error_result",
    "next_steps",
    "repeat_details_note",
    "repeat_search_note",
    "search_next_steps",
]
