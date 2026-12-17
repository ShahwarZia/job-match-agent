"""The rating results files, on fictional ads, labels and ratings."""

from datetime import date

from evals.rating.dataset import AdsFile, FrozenAd, LabeledAd, LabelsFile, Query
from evals.rating.raw import Conditions, RawFile, RawRating
from evals.rating.report import Results, build_results, results_md
from job_match_agent.pipeline import CallStats, Fit, Prescore, RatedJob

ADS = AdsFile(
    frozen=date(2026, 12, 17),
    queries=(Query(what="Python", where="Kiel", radius_km=25, size=25),),
    ads=tuple(
        FrozenAd(
            ref=ref,
            title="SECRET title",
            employer="SECRET employer",
            city="SECRET city",
            description="SECRET text",
        )
        for ref in ("A", "B", "C", "D")
    ),
)
_LABELS: dict[str, Fit] = {"B": "weak", "A": "strong", "C": "weak", "D": "partial"}
LABELS = LabelsFile(
    ads=tuple(
        LabeledAd(ref=ref, title="SECRET title", label=label)
        for ref, label in _LABELS.items()
    )
)


def _rating(ref: str, fit: Fit | None, matched: int = 0, missing: int = 0) -> RawRating:
    stats = CallStats(
        duration_s=30, prompt_tokens=1500, cached_prompt_tokens=400, output_tokens=90
    )
    if fit is None:
        return RawRating(ref=ref, job=None, skipped="SECRET", stats=stats)
    job = RatedJob(
        ref=ref,
        title="SECRET title",
        employer="SECRET employer",
        city=None,
        link="SECRET link",
        external_url=None,
        prescore=Prescore(hits=("SECRET",), total=1),
        fit=fit,
        matched_skills=tuple(f"SECRET {n}" for n in range(matched)),
        missing_skills=tuple(f"SECRET {n}" for n in range(missing)),
        missing_dropped=0,
        rating_suspect=fit == "partial",
        reason="SECRET reason",
    )
    return RawRating(ref=ref, job=job, skipped=None, stats=stats)


def _raw(model: str, think: bool | None, *ratings: RawRating) -> RawFile:
    return RawFile(
        conditions=Conditions(
            model=model,
            digest="sha256:0123456789abcdef",
            ollama_version="0.40.22",
            cpu="Test CPU",
            think=think,
            task_sha256="t",
        ),
        started=date(2026, 12, 18),
        load_s=4.25,
        ratings=ratings,
    )


RAWS = [
    _raw(
        "one:3b",
        None,
        _rating("A", "strong", 3, 0),
        _rating("B", "strong", 1, 4),
        _rating("C", "weak", 0, 2),
        _rating("D", None),
    ),
    _raw(
        "two:4b",
        False,
        _rating("A", "weak", 3, 1),
        _rating("B", "weak", 0, 0),
        _rating("C", "weak", 0, 0),
        _rating("D", "partial", 2, 2),
    ),
]


def test_results_md() -> None:
    text = results_md(ADS, LABELS, RAWS)
    assert (
        "| judge | agreed | share | 95% interval | weak as strong | strong as weak |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "| baseline: always weak | 2 of 4 | 50% | 15% to 85% | 0 | 1 |\n"
        "| one:3b | 2 of 4 | 50% | 15% to 85% | 1 | 0 |\n"
        "| two:4b | 3 of 4 | 75% | 30% to 95% | 0 | 1 |\n"
        "| code fit, one:3b | 3 of 4 | 75% | 30% to 95% | 0 | 0 |\n"
        "| code fit, two:4b | 4 of 4 | 100% | 51% to 100% | 0 | 0 |\n"
    ) in text
    assert (
        "| one:3b | 3 of 4 | 0 | 30.0 | 2.0 | 1500 (6000) | 400 (1600) | 90 (360) |\n"
        "| two:4b | 4 of 4 | 1 | 30.0 | 2.0 | 1500 (6000) | 400 (1600) | 90 (360) |\n"
    ) in text
    assert (
        "### one:3b\n\n"
        "|  | strong | partial | weak |\n"
        "|---|---:|---:|---:|\n"
        "| labeled strong | 1 | 0 | 0 |\n"
        "| labeled partial | 0 | 0 | 0 |\n"
        "| labeled weak | 1 | 0 | 1 |\n"
    ) in text
    assert text.count("\n### ") == 4
    assert text.endswith("|\n")


def test_results_md_starts_with_the_conditions() -> None:
    text = results_md(ADS, LABELS, RAWS)
    assert text.index("## Conditions") < text.index("## Agreement")
    for part in (
        "frozen on 2026-12-17, from 1 searches",
        "4 ads: strong 1, partial 1, weak 2; labeled by Claude in a chat, reviewed",
        "CPU: Test CPU, no GPU",
        "num_ctx 8192, num_predict 256",
        "strong from 70% coverage with at least 3 matched skills",
        "| one:3b | `0123456789ab` | not set | 0.40.22 | 2026-12-18 | 4.2 |",
        "| two:4b | `0123456789ab` | false | 0.40.22 | 2026-12-18 | 4.2 |",
    ):
        assert part in text


def test_results_json() -> None:
    results = build_results(ADS, LABELS, RAWS)
    assert Results.model_validate_json(results.model_dump_json()) == results
    assert [(ad.ref, ad.label) for ad in results.ads] == [
        ("A", "strong"),
        ("B", "weak"),
        ("C", "weak"),
        ("D", "partial"),
    ]
    rating = results.ads[1].ratings["one:3b"]
    assert (rating.fit, rating.code_fit) == ("strong", "weak")
    assert (rating.matched, rating.missing, rating.suspect) == (1, 4, False)
    failed = results.ads[3].ratings["one:3b"]
    assert (failed.fit, failed.code_fit) == (None, None)
    assert [model.conditions.model for model in results.models] == ["one:3b", "two:4b"]


def test_no_ad_text_skill_or_reason_is_published() -> None:
    assert "SECRET" not in results_md(ADS, LABELS, RAWS)
    assert "SECRET" not in build_results(ADS, LABELS, RAWS).model_dump_json()
