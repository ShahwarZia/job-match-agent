"""Measure the language parser against a labeled set.

    uv run python scripts/measure_language.py --set dev
    uv run python scripts/measure_language.py --set holdout

Prints the counts per outcome (correct, unclear, missed, wrong; see
``score`` in ``language/dataset.py``). For dev it also prints each outcome
that is not correct, with its sentence. For holdout it prints the counts
only, never a sentence: holdout is measured once, unseen. Claude runs this
with ``--set dev`` only.

Exit codes: 0 measured, 1 the file cannot be loaded, 2 arguments.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from job_match_agent.language.ad import Requirement
from job_match_agent.language.dataset import (
    OUTCOMES,
    DatasetError,
    Label,
    Scored,
    load_labels,
    measure,
    tally,
)

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "language"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="measure_language", description="Measure the language parser."
    )
    parser.add_argument("--set", required=True, choices=("dev", "holdout"))
    args = parser.parse_args(argv)
    path = FIXTURES / f"{args.set}.json"
    try:
        labels = load_labels(path)
    except DatasetError as exc:
        print(f"measure_language: error: {exc}", file=sys.stderr)
        return 1
    measured = measure(labels)
    counts = tally(measured)
    label_count = sum(len(entry.labels) for entry in labels.sentences)
    print(f"{args.set}: {len(labels.sentences)} sentences, {label_count} labels")
    print(", ".join(f"{outcome} {counts[outcome]}" for outcome in OUTCOMES))
    if args.set == "dev":
        for entry, scored in measured:
            for item in scored:
                if item.outcome != "correct":
                    print(f"{entry.id} {_line(item)}: {entry.sentence}")
    return 0


def _line(item: Scored) -> str:
    return f"{item.outcome}: label {_label(item.label)}, found {_found(item.found)}"


def _label(label: Label | None) -> str:
    if label is None:
        return "-"
    return f"{label.language} {label.level}" + (" optional" if label.optional else "")


def _found(found: Requirement | None) -> str:
    if found is None:
        return "-"
    level = found.level or "unclear"
    return f"{found.language} {level}" + (" optional" if found.optional else "")


if __name__ == "__main__":
    sys.exit(main())
