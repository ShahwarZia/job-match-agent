"""Check a label file and print its counts, never a sentence.

    uv run python -m evals.language.check_labels FILE

Loads FILE with the strict label model (no null, no unknown language, level
or field, unique ids) and prints the counts of sentences, labels, levels and
languages, or the field errors. Exit codes: 0 valid, 1 invalid or
unreadable, 2 arguments.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from evals.files import DatasetError
from evals.language.dataset import describe, load_labels


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_labels", description="Check a language label file."
    )
    parser.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    try:
        labels = load_labels(args.file)
    except DatasetError as exc:
        first, *rest = exc.lines()
        print(f"check_labels: error: {first}", *rest, sep="\n", file=sys.stderr)
        return 1
    print(f"{args.file}:")
    print("\n".join(f"  {line}" for line in describe(labels)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
