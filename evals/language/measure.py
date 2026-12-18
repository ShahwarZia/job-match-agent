"""Measure the language parser against a labeled set.

    uv run python -m evals.language.measure --set dev
    uv run python -m evals.language.measure --set holdout
    uv run python -m evals.language.measure --results

``--set`` prints the counts per outcome (correct, unclear, missed, wrong; see
``score`` in ``scoring.py``). For dev it also prints each outcome that is not
correct, with its sentence. For holdout it prints the counts only, never a
sentence.

``--results`` measures both sets and writes results.md, with the counts only,
replacing the last one. A set without its file (holdout before it is
collected) gets an empty row.

Claude runs this with ``--set dev`` only.

Exit codes: 0 measured, 1 a file cannot be loaded or does not exist yet,
2 arguments.
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from evals.files import DatasetError
from evals.language.labels import Label, load_labels
from evals.language.report import count_set, results_md
from evals.language.scoring import OUTCOMES, Scored, measure, tally
from job_match_agent.language.ad import Requirement

LABELS = Path(__file__).resolve().parent  # dev.json and holdout.json
SETS = ("dev", "holdout")
RESULTS = LABELS / "results.md"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="measure", description="Measure the language parser."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--set", choices=SETS, help="print the counts of one set")
    mode.add_argument(
        "--results", action="store_true", help="write results.md from both sets"
    )
    args = parser.parse_args(argv)
    try:
        if args.results:
            _write_results()
        else:
            _print_set(args.set)
    except DatasetError as exc:
        print(f"measure: error: {exc}", file=sys.stderr)
        return 1
    return 0


def _write_results() -> None:
    present = [name for name in SETS if (LABELS / f"{name}.json").exists()]
    missing = [name for name in SETS if name not in present]
    counts = [count_set(name, load_labels(LABELS / f"{name}.json")) for name in present]
    RESULTS.write_text(results_md(date.today(), counts, missing), encoding="utf-8")
    print(f"results written to {RESULTS}")


def _print_set(name: str) -> None:
    path = LABELS / f"{name}.json"
    if not path.exists():
        raise DatasetError(f"{path}: no {name} yet")
    labels = load_labels(path)
    measured = measure(labels)
    counts = tally(measured)
    label_count = sum(len(entry.labels) for entry in labels.sentences)
    print(f"{name}: {len(labels.sentences)} sentences, {label_count} labels")
    print(", ".join(f"{outcome} {counts[outcome]}" for outcome in OUTCOMES))
    if name == "dev":
        for entry, scored in measured:
            for item in scored:
                if item.outcome != "correct":
                    print(f"{entry.id} {_line(item)}: {entry.sentence}")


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
