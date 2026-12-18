"""Collect real ad sentences that name a language, for labeling.

    uv run python -m evals.language.collect [--queries Q ...]
        [--ads 40] [--per-query N] [--search-size 25] [--out-dir DIR]
    uv run python -m evals.language.collect --holdout-only [--sentences 25]
        [--queries Q ...] [--ads 80] [--per-query N] [--search-size 25]
        [--out-dir DIR]

Searches the BA job board Germany-wide, one search per query, and fetches
details until each query has its share of ads with a description, at most
one BA request per second. ``collect`` in ``evals/language/collection.py`` does
the rest: sentences the broad match finds, without email or web addresses,
phone numbers or repeats, split into dev.json and holdout.json by a stable
hash of the employer. Refuses to overwrite either file. Needs the BA, so the
user runs it, not Claude.

--holdout-only writes holdout.json alone, next to an existing dev.json. It
looks up the employer of every dev ref at the BA first (an ad the BA no
longer has leaves its employer unknown; the count is printed), then reads
ads that are not dev refs, skips ads of dev's employers, and keeps sentences
that are not in dev, until --sentences are kept or --ads ads were read.

Labeling rules, for both files:

- Every entry has labels from the broad match, one per language the sentence
  names, with level and optional null. Fill in both; a null left over fails
  loading.
- level: what a careful reader takes from the sentence for that language:
  an explicit code (of several, the lowest: "B2/C1" is B2); else the wording
  table (Grundkenntnisse, Basiskenntnisse, erste Kenntnisse, basic: A2;
  gut, good: B2; sehr gut, fließend, very good, fluent: C1;
  verhandlungssicher, Muttersprache, muttersprachlich, business fluent,
  native, mother tongue: C2; of several wordings, the lowest: "gute bis
  sehr gute" is B2); else your judgment for clear wording outside the
  table; else "unclear".
- optional: true when the clause marks the requirement as a wish ("von
  Vorteil", "wünschenswert", "idealerweise", "gerne", "ein Plus", "a plus",
  "nice to have"), else false.
- Delete labels that are no requirement: negations ("keine
  Deutschkenntnisse erforderlich"), company names ("Deutsche Bahn"), places
  ("norddeutschen").
- Add labels the broad match missed. Two requirements for one language
  ("Deutsch mind. B2, idealerweise C1") are two labels, in sentence order.
- Delete sentences that name a person.
- Languages are German, English, French, Spanish, Italian, Dutch, Polish,
  Russian, Ukrainian, Turkish, Arabic, Danish, Swedish, Portuguese and
  Chinese; any other fails loading, so tell Claude to add it.
- Check each file afterwards: uv run python -m evals.language.check_labels FILE

Exit codes: 0 written; 1 no ad with a description was found, no new
sentence was kept, or dev.json cannot be loaded; 2 arguments, or a file
exists already.
"""

import argparse
import asyncio
import math
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from jobsuche_client import JobsucheClient, JobsucheError

from evals.files import DatasetError
from evals.language.collection import (
    Ad,
    EmployerLookup,
    HoldoutCollector,
    HoldoutRun,
    collect,
    collect_holdout,
    collection_json,
    lookup_employers,
)
from evals.language.labels import LabelFile, load_labels
from evals.pace import PacedBoard

DEFAULT_QUERIES = (
    "Softwareentwickler",
    "Python",
    "Java",
    "DevOps",
    "Data Scientist",
    "IT-Support",
    "Software Engineer",
    "Pflegefachkraft",
    "Kundenservice",
    "Kaufmann Büromanagement",
)
DEFAULT_OUT_DIR = Path("evals/language")
BA_TIMEOUT_S = 15.0
HOLDOUT_SENTENCES = 25
HOLDOUT_ADS = 80  # most ads read for a new holdout


async def fetch_ads(
    queries: Sequence[str], ads: int, per_query: int, search_size: int
) -> tuple[list[Ad], int]:
    """Ads with a description, and the number of failed BA calls."""
    found: list[Ad] = []
    used: set[str] = set()
    failed = 0
    async with JobsucheClient(
        timeout=BA_TIMEOUT_S, max_concurrency=1, backoff_base=1.0
    ) as client:
        board = PacedBoard(client)
        for query in queries:
            if len(found) == ads:
                break
            try:
                result = await board.search(query, size=search_size)
            except JobsucheError:
                failed += 1
                continue
            taken = 0
            for job in result.jobs[:search_size]:
                if taken == per_query or len(found) == ads:
                    break
                if job.reference_number in used:
                    continue
                used.add(job.reference_number)
                try:
                    details = await board.details(job.reference_number)
                except JobsucheError:
                    failed += 1
                    continue
                if details.description and details.description.strip():
                    found.append(
                        Ad(job.reference_number, details.employer, details.description)
                    )
                    taken += 1
    return found, failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="collect",
        description="Collect ad sentences that name a language, for labeling.",
    )
    parser.add_argument(
        "--holdout-only",
        action="store_true",
        help="write a new holdout.json next to dev.json, from ads new to dev",
    )
    parser.add_argument(
        "--sentences",
        type=int,
        default=HOLDOUT_SENTENCES,
        help=f"with --holdout-only: sentences to keep (default {HOLDOUT_SENTENCES})",
    )
    parser.add_argument("--queries", nargs="+", default=list(DEFAULT_QUERIES))
    parser.add_argument(
        "--ads",
        type=int,
        help=f"ads in all (default 40; with --holdout-only, at most {HOLDOUT_ADS})",
    )
    parser.add_argument(
        "--per-query", type=int, help="ads per query (default: ads / queries)"
    )
    parser.add_argument(
        "--search-size", type=int, default=25, help="results per search (1 to 100)"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    queries: list[str] = [query for query in args.queries if query.strip()]
    if not queries:
        parser.error("--queries needs at least one query")
    ads_wanted: int = args.ads or (HOLDOUT_ADS if args.holdout_only else 40)
    if ads_wanted < 1:
        parser.error("--ads must be at least 1")
    per_query: int = (
        math.ceil(ads_wanted / len(queries))
        if args.per_query is None
        else args.per_query
    )
    if per_query < 1:
        parser.error("--per-query must be at least 1")
    if not 1 <= args.search_size <= 100:
        parser.error("--search-size must be between 1 and 100")
    if args.sentences < 1:
        parser.error("--sentences must be at least 1")
    if args.holdout_only:
        return _holdout_only(
            args.out_dir,
            queries,
            args.sentences,
            ads_wanted,
            per_query,
            args.search_size,
        )
    paths = (args.out_dir / "dev.json", args.out_dir / "holdout.json")
    for path in paths:
        if path.exists():
            print(f"collect: error: {path} exists already", file=sys.stderr)
            return 2

    ads, failed = asyncio.run(
        fetch_ads(queries, ads_wanted, per_query, args.search_size)
    )
    if not ads:
        print(
            f"collect: error: no ad with a description ({failed} BA calls failed)",
            file=sys.stderr,
        )
        return 1
    collection = collect(ads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    today = date.today()
    for path, sentences in zip(
        paths, (collection.dev, collection.holdout), strict=True
    ):
        with path.open("x", encoding="utf-8") as file:
            file.write(collection_json(today, queries, sentences))
    print(
        f"{collection.ads} ads ({failed} BA calls failed); "
        f"{collection.sentences} sentences, {collection.matched} name a language; "
        f"dropped {collection.personal} with personal data, "
        f"{collection.repeats} repeats; "
        f"{len(collection.dev)} to {paths[0]}, "
        f"{len(collection.holdout)} to {paths[1]}",
        file=sys.stderr,
    )
    return 0


def _holdout_only(
    out_dir: Path,
    queries: Sequence[str],
    sentences: int,
    max_ads: int,
    per_query: int,
    search_size: int,
) -> int:
    path = out_dir / "holdout.json"
    if path.exists():
        print(f"collect: error: {path} exists already", file=sys.stderr)
        return 2
    try:
        dev = load_labels(out_dir / "dev.json")
    except DatasetError as exc:
        print(f"collect: error: {exc}", file=sys.stderr)
        return 1
    collector, lookup, run = asyncio.run(
        _collect_holdout(dev, queries, sentences, max_ads, per_query, search_size)
    )
    print(
        f"dev: {lookup.refs} refs looked up, {len(lookup.employers)} employers; "
        f"{lookup.gone} ads no longer exist and {lookup.failed} failed, "
        "so their employers are unknown",
        file=sys.stderr,
    )
    print(
        f"{run.read} ads read ({run.failed} BA calls failed), "
        f"{collector.dev_employer} skipped for a dev employer, {collector.ads} used; "
        f"{collector.matched} sentences name a language; dropped "
        f"{collector.personal} with personal data, {collector.in_dev} in dev, "
        f"{collector.repeats} repeats",
        file=sys.stderr,
    )
    if not collector.sentences:
        print("collect: error: no new sentence was kept", file=sys.stderr)
        return 1
    with path.open("x", encoding="utf-8") as file:
        file.write(collection_json(date.today(), queries, collector.sentences))
    print(f"{len(collector.sentences)} sentences to {path}", file=sys.stderr)
    return 0


async def _collect_holdout(
    dev: LabelFile,
    queries: Sequence[str],
    sentences: int,
    max_ads: int,
    per_query: int,
    search_size: int,
) -> tuple[HoldoutCollector, EmployerLookup, HoldoutRun]:
    async with JobsucheClient(
        timeout=BA_TIMEOUT_S, max_concurrency=1, backoff_base=1.0
    ) as client:
        board = PacedBoard(client)
        lookup = await lookup_employers(board, (e.ref for e in dev.sentences))
        collector = HoldoutCollector(dev, lookup.employers, sentences)
        run = await collect_holdout(
            board,
            queries,
            collector,
            per_query=per_query,
            max_ads=max_ads,
            search_size=search_size,
        )
    return collector, lookup, run


if __name__ == "__main__":
    sys.exit(main())
