"""The one tool the model may call in request mode: search_jobs."""

from job_match_agent.tools.args import SEARCH_JOBS, SearchJobsArgs
from job_match_agent.tools.notes import repeat_search_note, search_next_steps
from job_match_agent.tools.results import (
    ERROR_PREFIX,
    first_city,
    is_error_result,
    job_city,
)
from job_match_agent.tools.search import MAX_PAGE_SIZE, SearchTools

__all__ = [
    "ERROR_PREFIX",
    "MAX_PAGE_SIZE",
    "SEARCH_JOBS",
    "SearchJobsArgs",
    "SearchTools",
    "first_city",
    "is_error_result",
    "job_city",
    "repeat_search_note",
    "search_next_steps",
]
