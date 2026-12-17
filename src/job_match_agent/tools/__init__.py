"""The job-search tools the model may call: search_jobs and get_job_details."""

from job_match_agent.tools.args import (
    GET_JOB_DETAILS,
    SEARCH_JOBS,
    JobDetailsArgs,
    SearchJobsArgs,
)
from job_match_agent.tools.jobs import MAX_PAGE_SIZE, JobTools
from job_match_agent.tools.notes import (
    MAX_HINT_REFS,
    next_steps,
    repeat_details_note,
    repeat_search_note,
)
from job_match_agent.tools.results import ERROR_PREFIX, first_city, is_error_result

__all__ = [
    "ERROR_PREFIX",
    "GET_JOB_DETAILS",
    "MAX_HINT_REFS",
    "MAX_PAGE_SIZE",
    "SEARCH_JOBS",
    "JobDetailsArgs",
    "JobTools",
    "SearchJobsArgs",
    "first_city",
    "is_error_result",
    "next_steps",
    "repeat_details_note",
    "repeat_search_note",
]
