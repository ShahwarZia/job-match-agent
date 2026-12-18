"""The language results file, on fictional sentences."""

from collections import Counter
from datetime import date

from evals.language.labels import Label, LabeledSentence, LabelFile
from evals.language.report import SetCounts, count_set, results_md

TODAY = date(2026, 12, 17)
GERMAN_C1 = Label(language="German", level="C1", optional=False)
LABELS = LabelFile(
    collected=TODAY,
    queries=("Python",),
    sentences=(
        LabeledSentence(
            id="a1",
            ref="ref-1",
            sentence="Sehr gute Deutschkenntnisse",
            labels=(GERMAN_C1,),
        ),
        LabeledSentence(
            id="a2",
            ref="ref-2",
            sentence="Deutschkenntnisse",
            labels=(GERMAN_C1,),
        ),
        LabeledSentence(
            id="a3",
            ref="ref-3",
            sentence="Gute Deutschkenntnisse",
            labels=(
                GERMAN_C1,
                Label(language="English", level="B2", optional=True),
            ),
        ),
    ),
)


def test_count_set() -> None:
    assert count_set("dev", LABELS) == SetCounts(
        name="dev",
        sentences=3,
        labels=4,
        outcomes=Counter({"correct": 1, "unclear": 1, "missed": 1, "wrong": 1}),
    )


def test_results_have_one_row_per_set() -> None:
    text = results_md(
        TODAY,
        [
            count_set("dev", LABELS),
            SetCounts("holdout", 20, 30, Counter({"correct": 28, "missed": 2})),
        ],
    )
    assert (
        "| set | sentences | labels | correct | unclear | missed | wrong |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        "| dev | 3 | 4 | 1 | 1 | 1 | 1 |\n"
        "| holdout | 20 | 30 | 28 | 0 | 2 | 0 |\n"
    ) in text
    assert "Measured on 2026-12-17." in text
    assert text.endswith("another level\n")


def test_a_set_without_a_file_has_an_empty_row() -> None:
    text = results_md(TODAY, [count_set("dev", LABELS)], missing=["holdout"])
    assert (
        "| dev | 3 | 4 | 1 | 1 | 1 | 1 |\n| holdout | – | – | – | – | – | – |\n"
    ) in text
    assert "\nholdout: not collected yet, so it has no numbers.\n" in text
    assert text.endswith("another level\n")


def test_results_never_contain_a_sentence() -> None:
    text = results_md(TODAY, [count_set("holdout", LABELS)])
    for entry in LABELS.sentences:
        assert entry.sentence not in text
        assert entry.ref not in text
