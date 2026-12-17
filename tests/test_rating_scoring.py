"""Scoring ratings against labels, on fictional data."""

import pytest

from evals.rating.scoring import (
    FITS,
    Amount,
    FitScore,
    ModelRating,
    baseline_fit,
    code_fit,
    score_baseline,
    score_fits,
    score_model,
    wilson,
)
from job_match_agent.pipeline import CallStats, Fit


def _rating(
    ref: str,
    fit: Fit | None,
    matched: int = 0,
    missing: int = 0,
    *,
    suspect: bool = False,
    seconds: float = 10.0,
) -> ModelRating:
    stats = CallStats(
        duration_s=seconds,
        prompt_tokens=1000,
        cached_prompt_tokens=400,
        output_tokens=50,
    )
    return ModelRating(ref, fit, matched, missing, suspect, stats)


@pytest.mark.parametrize(
    ("matched", "missing", "expected"),
    [
        (0, 0, "weak"),
        (0, 3, "weak"),
        # Full coverage, but too few matched skills for strong.
        (1, 0, "partial"),
        (2, 0, "partial"),
        (3, 0, "strong"),
        (3, 1, "strong"),  # 75 %
        (3, 2, "partial"),  # 60 %
        (5, 2, "strong"),  # 71 %
        (4, 2, "partial"),  # 67 %
        (7, 3, "strong"),  # exactly 70 %
        (2, 3, "partial"),  # exactly 40 %
        (1, 1, "partial"),
        (1, 2, "weak"),  # 33 %
        (3, 5, "weak"),  # 37.5 %
    ],
)
def test_code_fit(matched: int, missing: int, expected: Fit) -> None:
    assert code_fit(matched, missing) == expected


def test_baseline_is_the_most_common_label() -> None:
    assert baseline_fit(["weak", "strong", "weak"]) == "weak"
    assert baseline_fit(["weak", "partial", "weak", "partial"]) == "partial"
    with pytest.raises(ValueError, match="no labels"):
        baseline_fit([])


def test_wilson() -> None:
    # Reference values of the Wilson score interval without correction.
    assert wilson(25, 50) == pytest.approx((0.3664, 0.6336), abs=1e-4)
    assert wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)


@pytest.mark.parametrize(("hits", "total"), [(0, 0), (3, 2), (-1, 2)])
def test_wilson_needs_a_share(hits: int, total: int) -> None:
    with pytest.raises(ValueError, match="no share"):
        wilson(hits, total)


LABELS: dict[str, Fit] = {
    "A": "strong",
    "B": "strong",
    "C": "partial",
    "D": "weak",
    "E": "weak",
    "F": "weak",
}


def test_score_fits() -> None:
    score = score_fits(
        LABELS,
        {
            "F": None,  # the order does not matter
            "A": "strong",
            "B": "weak",
            "C": "strong",
            "D": "weak",
            "E": "strong",
        },
    )
    assert FITS == ("strong", "partial", "weak")
    assert score == FitScore(ads=6, agreed=2, matrix=((1, 0, 1), (1, 0, 0), (1, 0, 1)))
    assert score.share == pytest.approx(2 / 6)  # the failed reply is a miss
    assert score.interval == wilson(2, 6)
    assert (score.weak_as_strong, score.strong_as_weak) == (1, 1)
    assert score.worst_errors == 2


def test_the_worst_errors_keep_their_direction() -> None:
    score = score_fits({"A": "weak", "B": "weak"}, {"A": "strong", "B": "partial"})
    assert (score.weak_as_strong, score.strong_as_weak) == (1, 0)


def test_labels_and_fits_must_be_of_the_same_ads() -> None:
    with pytest.raises(ValueError, match="not of the same ads"):
        score_fits(LABELS, {"A": "strong"})


def test_score_baseline() -> None:
    assert score_baseline(LABELS) == FitScore(
        ads=6, agreed=3, matrix=((0, 0, 2), (0, 0, 1), (0, 0, 3))
    )


def test_score_model() -> None:
    score = score_model(
        LABELS,
        [
            _rating("A", "partial", 3, 0, seconds=30),  # code: strong
            _rating("B", "strong", 1, 4, suspect=True, seconds=10),  # code: weak
            _rating("C", "partial", 2, 2, seconds=12),  # code: partial
            _rating("D", "weak", 0, 5, seconds=14),  # code: weak
            _rating("E", "strong", 0, 0, seconds=16),  # code: weak
            _rating("F", None, seconds=18),
        ],
    )
    assert (score.valid, score.suspect) == (5, 1)
    assert score.fit == FitScore(6, 3, ((1, 1, 0), (0, 1, 0), (1, 0, 1)))
    assert score.code == FitScore(6, 4, ((1, 0, 1), (0, 1, 0), (0, 0, 2)))
    assert score.seconds == Amount(median=15, total=100)
    assert score.prompt_tokens == Amount(median=1000, total=6000)
    assert score.cached_tokens == Amount(median=400, total=2400)
    assert score.output_tokens == Amount(median=50, total=300)


def test_an_ad_rated_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="rated twice"):
        score_model({"A": "weak"}, [_rating("A", "weak"), _rating("A", "strong")])
