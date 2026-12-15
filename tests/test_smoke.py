import inspect

from jobsuche_client import JobsucheClient

import job_match_agent


def test_imports() -> None:
    assert job_match_agent.__name__ == "job_match_agent"
    assert inspect.isclass(JobsucheClient)
