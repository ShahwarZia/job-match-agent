"""How tool results are written: compact JSON, error texts, a job's city."""

import json

from jobsuche_client import JobBase, JobsucheError
from pydantic import JsonValue

ERROR_PREFIX = "Error: "


def is_error_result(content: str) -> bool:
    """True if a tool result reports an error, also after a ``Note:`` line.

    Results are compact JSON or one-line texts, so a real newline only ever
    follows the ``Note:`` line.
    """
    return content.startswith(ERROR_PREFIX) or f"\n{ERROR_PREFIX}" in content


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
