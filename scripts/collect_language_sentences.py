"""Collect real ad sentences that name a language, for labeling.

    uv run python scripts/collect_language_sentences.py [--queries Q ...]
        [--ads 40] [--per-query N] [--search-size 25] [--out-dir DIR]

Searches the BA job board Germany-wide, one search per query, and fetches
details until each query has its share of ads with a description, at most
one BA request per second. The package does the rest (see
``job_match_agent.language.dataset.collect``): sentences the broad match
finds, without email or web addresses, phone numbers or repeats, split into
dev.json and holdout.json by a stable hash of the employer. Refuses to
overwrite either file. Needs the BA, so the user runs it, not Claude.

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
- Check each file afterwards: uv run python scripts/check_labels.py FILE

Exit codes: 0 written; 1 no ad with a description was found; 2 arguments,
or a file exists already.
"""

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Awaitable, Sequence
from datetime import date
from pathlib import Path

from jobsuche_client import JobDetails, JobsucheClient, JobsucheError, SearchResult

from job_match_agent.language.dataset import Ad, collect, collection_json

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
DEFAULT_OUT_DIR = Path("tests/fixtures/language")
MIN_INTERVAL_S = 1.0  # between BA requests
BA_TIMEOUT_S = 15.0


class _Pace:
    """At most one BA request per second, measured from the end of the last
    call. The client retries with a backoff of at least 1 s, so its retries
    keep the pace too."""

    def __init__(self) -> None:
        self._last_end = -math.inf

    async def run[T](self, call: Awaitable[T]) -> T:
        delay = self._last_end + MIN_INTERVAL_S - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            return await call
        finally:
            self._last_end = time.monotonic()


async def fetch_ads(
    queries: Sequence[str], ads: int, per_query: int, search_size: int
) -> tuple[list[Ad], int]:
    """Ads with a description, and the number of failed BA calls."""
    found: list[Ad] = []
    used: set[str] = set()
    failed = 0
    pace = _Pace()
    async with JobsucheClient(
        timeout=BA_TIMEOUT_S, max_concurrency=1, backoff_base=1.0
    ) as client:
        for query in queries:
            if len(found) == ads:
                break
            search: Awaitable[SearchResult] = client.search(query, size=search_size)
            try:
                result = await pace.run(search)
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
                fetch: Awaitable[JobDetails] = client.details(job.reference_number)
                try:
                    details = await pace.run(fetch)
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
        prog="collect_language_sentences",
        description="Collect ad sentences that name a language, for labeling.",
    )
    parser.add_argument("--queries", nargs="+", default=list(DEFAULT_QUERIES))
    parser.add_argument("--ads", type=int, default=40, help="ads in all (default 40)")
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
    if args.ads < 1:
        parser.error("--ads must be at least 1")
    per_query: int = (
        math.ceil(args.ads / len(queries)) if args.per_query is None else args.per_query
    )
    if per_query < 1:
        parser.error("--per-query must be at least 1")
    if not 1 <= args.search_size <= 100:
        parser.error("--search-size must be between 1 and 100")
    paths = (args.out_dir / "dev.json", args.out_dir / "holdout.json")
    for path in paths:
        if path.exists():
            print(f"collect: error: {path} exists already", file=sys.stderr)
            return 2

    ads, failed = asyncio.run(fetch_ads(queries, args.ads, per_query, args.search_size))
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


if __name__ == "__main__":
    sys.exit(main())
