"""Read a CV file as text.

``CvError`` messages name the path and the problem, never CV text.
"""

from pathlib import Path

CV_SUFFIXES = (".md", ".txt")
# PR 6 replaces the raw CV in the prompt with a compact profile.
MAX_CV_CHARS = 8000


class CvError(Exception):
    """The CV file cannot be used. The message never contains CV text."""


def read_cv(path: Path) -> str:
    """The CV text. Raises ``CvError`` with a message that names only the path."""
    if path.suffix.lower() not in CV_SUFFIXES:
        raise CvError(f"{path}: only .md and .txt CVs are supported for now")
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CvError(f"{path}: file not found") from None
    except UnicodeDecodeError:
        raise CvError(f"{path}: not UTF-8 text") from None
    except OSError as exc:
        raise CvError(f"{path}: cannot read the file ({exc.strerror})") from None
    if not text.strip():
        raise CvError(f"{path}: the CV is empty")
    if len(text) > MAX_CV_CHARS:
        raise CvError(
            f"{path}: the CV has {len(text):,} characters; "
            f"at most {MAX_CV_CHARS:,} are supported for now"
        )
    return text
