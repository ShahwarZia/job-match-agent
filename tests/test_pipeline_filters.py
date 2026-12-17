"""What a match run hides: required language gaps."""

import pytest

from job_match_agent.language import LanguageCheck, Level, Verdict
from job_match_agent.pipeline import NO_FILTERS, MatchFilters, has_required_gap


def _check(verdict: Verdict, *, optional: bool = False) -> LanguageCheck:
    required: Level | None = None if verdict == "unclear" else "C1"
    return LanguageCheck(
        language="German",
        required_level=required,
        optional=optional,
        in_profile=True,
        your_level="B2",
        verdict=verdict,
        sentence="Deutschkenntnisse",
    )


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        ((), False),
        ((_check("ok"),), False),
        ((_check("unclear"),), False),
        ((_check("gap", optional=True),), False),
        ((_check("gap"),), True),
        ((_check("ok"), _check("gap", optional=True), _check("gap")), True),
    ],
)
def test_has_required_gap(checks: tuple[LanguageCheck, ...], expected: bool) -> None:
    assert has_required_gap(checks) is expected


def test_no_filters_by_default() -> None:
    assert NO_FILTERS == MatchFilters(hide_language_gaps=False)
