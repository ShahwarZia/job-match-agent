"""Check the finished fit labels and print their mix.

    uv run python -m evals.rating.check_labels

Loads evals/rating/labels.json, where every ad needs strong, partial or weak,
and checks that its refs are those of data/evals/rating/ads.json. The user
runs it, not Claude. Exit codes: 0 valid, 1 a file is invalid or unreadable,
or the refs differ.
"""

import sys

from evals.files import DatasetError
from evals.rating.dataset import (
    ADS_PATH,
    LABELS_PATH,
    check_same_ads,
    describe,
    load_ads,
    load_labels,
)


def main() -> int:
    try:
        labels = load_labels(LABELS_PATH)
        check_same_ads(load_ads(ADS_PATH), labels)
    except DatasetError as exc:
        first, *rest = exc.lines()
        print(f"check_labels: error: {first}", *rest, sep="\n", file=sys.stderr)
        return 1
    print(describe(labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
