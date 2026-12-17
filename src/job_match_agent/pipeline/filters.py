"""What a match run hides at the job seeker's request.

Language gaps act before rating, so the rated jobs come from the ads left.
The minimum fit acts after rating.
"""

from collections.abc import Sequence
from typing import Literal

from job_match_agent.base import _Frozen
from job_match_agent.language.check import LanguageCheck
from job_match_agent.pipeline.rate import FIT_ORDER, RatedJob

MinFit = Literal["partial", "strong"]  # "weak" would hide nothing


class MatchFilters(_Frozen):
    hide_language_gaps: bool = False
    min_fit: MinFit | None = None


NO_FILTERS = MatchFilters()


def has_required_gap(checks: Sequence[LanguageCheck]) -> bool:
    """A required (not optional) language requirement above the profile's
    level. Unclear verdicts and optional gaps never count."""
    return any(check.verdict == "gap" and not check.optional for check in checks)


def is_below_fit(job: RatedJob, min_fit: MinFit) -> bool:
    """The job's fit is below ``min_fit``. A suspect rating never counts: its
    fit may rest on a misread ad, so the job seeker should see it."""
    return not job.rating_suspect and FIT_ORDER[job.fit] > FIT_ORDER[min_fit]
