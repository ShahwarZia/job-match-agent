"""What a match run hides at the job seeker's request.

Language gaps act before rating, so the rated jobs come from the ads left.
"""

from collections.abc import Sequence

from job_match_agent.base import _Frozen
from job_match_agent.language.check import LanguageCheck


class MatchFilters(_Frozen):
    hide_language_gaps: bool = False


NO_FILTERS = MatchFilters()


def has_required_gap(checks: Sequence[LanguageCheck]) -> bool:
    """A required (not optional) language requirement above the profile's
    level. Unclear verdicts and optional gaps never count."""
    return any(check.verdict == "gap" and not check.optional for check in checks)
