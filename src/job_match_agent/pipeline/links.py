"""Links to a job: the BA's detail page, built from the ref."""

from urllib.parse import quote

BA_DETAIL_URL = "https://www.arbeitsagentur.de/jobsuche/jobdetail/"


def ba_link(ref: str) -> str:
    """The job's page on the BA job board. The ref comes from the BA, so it is
    quoted: nothing in it can leave the path."""
    return BA_DETAIL_URL + quote(ref, safe="")
