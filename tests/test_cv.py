from collections.abc import Callable
from pathlib import Path

import pytest

from job_match_agent.cv import MAX_CV_CHARS, CvError, read_cv

SAMPLE_CV = Path(__file__).parent.parent / "samples" / "cv_sample.md"


def write_bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


# 1. Success


def test_sample_cv_is_valid_and_fictional() -> None:
    text = read_cv(SAMPLE_CV)
    assert 2000 <= len(text) <= 3000
    assert "Fictional sample CV" in text


def test_upper_case_suffix_and_the_limit(tmp_path: Path) -> None:
    path = tmp_path / "CV.TXT"
    path.write_text("x" * MAX_CV_CHARS, encoding="utf-8")
    assert len(read_cv(path)) == MAX_CV_CHARS


# 2. Errors: the message names the path and the problem, never CV text


@pytest.mark.parametrize(
    ("make", "problem"),
    [
        (
            lambda tmp: write_bytes(tmp / "cv.pdf", b"%PDF SECRET"),
            "only .md and .txt CVs are supported for now",
        ),
        (lambda tmp: tmp / "missing.md", "file not found"),
        (
            lambda tmp: write_bytes(tmp / "cv.txt", b"\xff\xfeSECRET"),
            "not UTF-8 text",
        ),
        (lambda tmp: write_bytes(tmp / "cv.md", b"  \n\t\n"), "the CV is empty"),
        (
            lambda tmp: write_bytes(tmp / "cv.md", b"SECRET " * 1200),
            "the CV has 8,400 characters; at most 8,000 are supported for now",
        ),
    ],
)
def test_cv_errors(tmp_path: Path, make: Callable[[Path], Path], problem: str) -> None:
    path = make(tmp_path)

    with pytest.raises(CvError) as exc_info:
        read_cv(path)
    assert str(exc_info.value) == f"{path}: {problem}"


def test_cv_that_is_a_directory(tmp_path: Path) -> None:
    path = tmp_path / "cv.md"
    path.mkdir()

    with pytest.raises(CvError) as exc_info:
        read_cv(path)
    assert str(exc_info.value) == f"{path}: cannot read the file (Is a directory)"
