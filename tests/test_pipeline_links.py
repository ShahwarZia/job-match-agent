"""Links to a job's page on the BA job board."""

import pytest

from job_match_agent.pipeline import BA_DETAIL_URL, ba_link


@pytest.mark.parametrize(
    ("ref", "path"),
    [
        ("12265-508480_JB5320619-S", "12265-508480_JB5320619-S"),
        ("13645-283946-S", "13645-283946-S"),
        # A ref from the BA cannot leave the path or add a query.
        ("../x?y=1#z", "..%2Fx%3Fy%3D1%23z"),
        ("a b\x1b", "a%20b%1B"),
    ],
)
def test_ba_link(ref: str, path: str) -> None:
    assert BA_DETAIL_URL == "https://www.arbeitsagentur.de/jobsuche/jobdetail/"
    assert ba_link(ref) == BA_DETAIL_URL + path
