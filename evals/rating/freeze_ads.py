"""Freeze 50 real ads for the rating experiment, and a label file for them.

    uv run python -m evals.rating.freeze_ads

Searches the sample profile's search terms in Kiel, Hamburg, Berlin and
München, fetches up to 150 ads, at most one BA request per second, and picks
50 spread evenly across their pre-score ranking (see ``freeze.py``). Writes
data/evals/rating/ads.json with the ad texts, and evals/rating/labels.json
with ref, title and an empty label per ad. Refuses to overwrite either file.
Prints counts only. Takes about 4 minutes. Needs the BA, so the user runs
it, not Claude.

Labeling rules:

- One label per ad: how well samples/profile_sample.json fits the ad, judged
  from the title and the whole description in ads.json.
- The meanings are those of the rating prompt:
  - strong: the profile covers the ad's main requirements.
  - partial: it covers some of them.
  - weak: it covers few. A job built on another main technology or trade
    than the profile's is weak, even with a similar title.
- Main requirements are what the ad demands. A skill it only calls a plus
  ("von Vorteil", "wünschenswert", "nice to have") decides nothing alone.
- Only skills, tasks and experience count. Language levels are left out, as
  code checks them, and so are the place, hours, pay and the employer.
- Label before any model has rated the ads, and without looking at a
  pre-score or a rating. Never change a label after seeing a result.
- Fill in strong, partial or weak, and change nothing else. Then run
  uv run python -m evals.rating.check_labels

Exit codes: 0 written; 1 a search failed or too few ads were found, nothing
is written; 2 a file exists already, or the sample profile cannot be read.
"""

import asyncio
import sys
from collections.abc import Sequence
from datetime import date

from jobsuche_client import JobsucheClient

from evals.files import write_new
from evals.pace import PacedBoard
from evals.rating.dataset import ADS_PATH, LABELS_PATH, SAMPLE_PROFILE, Query, template
from evals.rating.freeze import FreezeError, Pool, fetch_pool, freeze, queries
from job_match_agent.profile.model import ProfileError
from job_match_agent.profile.store import load_profile

BA_TIMEOUT_S = 15.0


async def _fetch(searches: Sequence[Query]) -> Pool:
    async with JobsucheClient(
        timeout=BA_TIMEOUT_S, max_concurrency=1, backoff_base=1.0
    ) as client:
        return await fetch_pool(PacedBoard(client), searches)


def main() -> int:
    for path in (ADS_PATH, LABELS_PATH):
        if path.exists():
            print(f"freeze_ads: error: {path} exists already", file=sys.stderr)
            return 2
    try:
        profile = load_profile(SAMPLE_PROFILE)
    except ProfileError as exc:
        print(f"freeze_ads: error: {exc}", file=sys.stderr)
        return 2
    searches = queries(profile)
    print(f"{len(searches)} searches, then the ads: about 4 minutes", file=sys.stderr)
    try:
        pool = asyncio.run(_fetch(searches))
        ads, summary = freeze(pool, searches, profile.skills, date.today())
    except FreezeError as exc:
        print(f"freeze_ads: error: {exc}", file=sys.stderr)
        return 1
    write_new(ADS_PATH, ads)
    write_new(LABELS_PATH, template(ads))
    print("\n".join(summary))
    print(f"written: {ADS_PATH} and {LABELS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
