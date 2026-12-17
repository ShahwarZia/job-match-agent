"""What a match run hides: required language gaps and low fits."""

import pytest

from job_match_agent.language import LanguageCheck, Level, Verdict
from job_match_agent.pipeline import (
    NO_FILTERS,
    Fit,
    MatchFilters,
    MinFit,
    Prescore,
    RatedJob,
    ba_link,
    has_required_gap,
    is_below_fit,
)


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


def _job(fit: Fit, *, suspect: bool = False) -> RatedJob:
    return RatedJob(
        ref="1-S",
        title="Koch",
        employer="Beispiel AG",
        city=None,
        link=ba_link("1-S"),
        external_url=None,
        prescore=Prescore(hits=(), total=1),
        fit=fit,
        matched_skills=(),
        missing_skills=(),
        missing_dropped=0,
        rating_suspect=suspect,
        reason="Few overlaps.",
    )


@pytest.mark.parametrize(
    ("fit", "min_fit", "below"),
    [
        ("strong", "strong", False),
        ("partial", "strong", True),
        ("weak", "strong", True),
        ("strong", "partial", False),
        ("partial", "partial", False),
        ("weak", "partial", True),
    ],
)
def test_is_below_fit(fit: Fit, min_fit: MinFit, below: bool) -> None:
    assert is_below_fit(_job(fit), min_fit) is below
    assert not is_below_fit(_job(fit, suspect=True), min_fit)


def test_no_filters_by_default() -> None:
    assert NO_FILTERS == MatchFilters(hide_language_gaps=False, min_fit=None)
