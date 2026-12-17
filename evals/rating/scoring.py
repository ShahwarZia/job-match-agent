"""Scoring ratings against the labels: models, the fit from code, a baseline.

The code fit comes from one rating's checked skill lists, not from its fit:
coverage = matched / (matched + missing kept). The thresholds are an
assumption, fixed on 2026-12-17 before any run, and are never tuned on the
results:

- strong: coverage of at least 70 % and at least 3 matched skills
- partial: coverage of at least 40 % and at least 1 matched skill
- weak: everything else, so also a rating without any skill

Its known limits: a rating names at most 5 skills per list, and missing
skills that the checks dropped count as neither matched nor missing, so a
rating with 3 matched skills and only dropped missing ones is strong.

The baseline always answers the most common label. A judge that does not
beat it adds nothing.
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median

from job_match_agent.pipeline.rate import FIT_ORDER, CallStats, Fit

STRONG_PERCENT = 70
STRONG_MATCHED = 3
PARTIAL_PERCENT = 40
PARTIAL_MATCHED = 1
_Z_95 = 1.959964  # the normal quantile of a two-sided 95 % interval

FITS: tuple[Fit, ...] = tuple(FIT_ORDER)  # strong, partial, weak


@dataclass(frozen=True)
class ModelRating:
    """One model's reply for one ad, as far as the scoring needs it."""

    ref: str
    fit: Fit | None  # None: the reply was cut off or invalid
    matched: int  # matched skills after the checks
    missing: int  # missing skills the checks kept
    suspect: bool
    stats: CallStats

    @property
    def code_fit(self) -> Fit | None:
        """None for a failed reply: it has no lists to count."""
        return None if self.fit is None else code_fit(self.matched, self.missing)


def code_fit(matched: int, missing: int) -> Fit:
    """The fit from the skill lists alone; see the module docstring.
    Compared in whole numbers, so a coverage of exactly 70 % is strong."""
    listed = matched + missing
    if matched >= STRONG_MATCHED and 100 * matched >= STRONG_PERCENT * listed:
        return "strong"
    if matched >= PARTIAL_MATCHED and 100 * matched >= PARTIAL_PERCENT * listed:
        return "partial"
    return "weak"


def baseline_fit(labels: Iterable[Fit]) -> Fit:
    """The most common label; a tie goes to the stronger fit."""
    counts = Counter(labels)
    if not counts:
        raise ValueError("no labels")
    return min(counts, key=lambda fit: (-counts[fit], FIT_ORDER[fit]))


def wilson(hits: int, total: int) -> tuple[float, float]:
    """The 95 % Wilson interval of the share ``hits / total``."""
    if not 0 <= hits <= total or total == 0:
        raise ValueError(f"no share: {hits} of {total}")
    share = hits / total
    z2 = _Z_95**2 / total
    center = share + z2 / 2
    margin = _Z_95 * math.sqrt(share * (1 - share) / total + z2 / (4 * total))
    return (
        max(0.0, (center - margin) / (1 + z2)),
        min(1.0, (center + margin) / (1 + z2)),
    )


@dataclass(frozen=True)
class FitScore:
    """One judge against the labels. A failed reply counts in ``ads`` and
    never as agreed; the matrix holds the valid ones only."""

    ads: int
    agreed: int
    matrix: tuple[tuple[int, ...], ...]  # rows: label, columns: fit, as FITS

    @property
    def share(self) -> float:
        return self.agreed / self.ads

    @property
    def interval(self) -> tuple[float, float]:
        return wilson(self.agreed, self.ads)

    @property
    def weak_as_strong(self) -> int:
        """Labeled weak, judged strong: wastes the job seeker's time."""
        return self.matrix[FIT_ORDER["weak"]][FIT_ORDER["strong"]]

    @property
    def strong_as_weak(self) -> int:
        """Labeled strong, judged weak: hides a good job."""
        return self.matrix[FIT_ORDER["strong"]][FIT_ORDER["weak"]]

    @property
    def worst_errors(self) -> int:
        return self.weak_as_strong + self.strong_as_weak


def score_fits(labels: Mapping[str, Fit], fits: Mapping[str, Fit | None]) -> FitScore:
    """Compare the fits with the labels by ref. Both must hold the same ads:
    a missing one would change the number without a trace."""
    if labels.keys() != fits.keys():
        raise ValueError("the labels and the fits are not of the same ads")
    pairs = Counter((label, fits[ref]) for ref, label in labels.items())
    return FitScore(
        ads=len(labels),
        agreed=sum(pairs[fit, fit] for fit in FITS),
        matrix=tuple(tuple(pairs[label, fit] for fit in FITS) for label in FITS),
    )


def score_baseline(labels: Mapping[str, Fit]) -> FitScore:
    fit = baseline_fit(labels.values())
    return score_fits(labels, dict.fromkeys(labels, fit))


@dataclass(frozen=True)
class Amount:
    """A measure over all calls of one model, failed replies included."""

    median: float
    total: float


@dataclass(frozen=True)
class ModelScore:
    valid: int
    suspect: int
    fit: FitScore  # the model's own fit
    code: FitScore  # the code fit from this model's lists
    seconds: Amount
    prompt_tokens: Amount  # cached ones included
    cached_tokens: Amount
    output_tokens: Amount


def score_model(
    labels: Mapping[str, Fit], ratings: Sequence[ModelRating]
) -> ModelScore:
    """One model's ratings, one per labeled ad."""
    if len({rating.ref for rating in ratings}) != len(ratings):
        raise ValueError("an ad is rated twice")
    stats = [rating.stats for rating in ratings]
    return ModelScore(
        fit=score_fits(labels, {r.ref: r.fit for r in ratings}),
        code=score_fits(labels, {r.ref: r.code_fit for r in ratings}),
        valid=sum(rating.fit is not None for rating in ratings),
        suspect=sum(rating.suspect for rating in ratings),
        seconds=_amount([s.duration_s for s in stats]),
        prompt_tokens=_amount([s.prompt_tokens for s in stats]),
        cached_tokens=_amount([s.cached_prompt_tokens for s in stats]),
        output_tokens=_amount([s.output_tokens for s in stats]),
    )


def _amount(values: Sequence[float]) -> Amount:
    return Amount(median=median(values), total=sum(values))
