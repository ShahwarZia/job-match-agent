"""Read a CV file as text: Markdown, plain text, PDF or DOCX.

PDF text comes from pdfminer.six (``extract_text`` with default layout
settings), DOCX text from mammoth (``extract_raw_text``). Every format goes
through ``clean_text``, and the character limit applies to the cleaned text.

``CvError`` messages name the path and the problem, never file content and
never a parser's own message, which may quote the file.
"""

import io
import logging
import re
import unicodedata
import zipfile
from collections.abc import Callable
from pathlib import Path

import mammoth
from pdfminer.high_level import extract_text
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfpage import PDFPage

# PR 6 replaces the raw CV in the prompt with a compact profile.
MAX_CV_CHARS = 8000
# CV files are 50 KB to 2 MB; designer exports with a photo and embedded
# fonts reach about 5 MB.
MAX_CV_BYTES = 10_000_000
# A CV has 1 to 3 pages, and 8,000 characters fill 3 to 5. Counting is cheap,
# so a long PDF is refused before pdfminer reads its pages.
MAX_PDF_PAGES = 10
# The sizes listed in the zip bound what mammoth can unpack (zipfile never
# returns more); without this cap, 10 MB of deflated XML could unpack to
# gigabytes. Images barely compress, so real CVs stay far below it.
MAX_DOCX_UNPACKED_BYTES = 50_000_000

NO_PDF_TEXT = (
    "the PDF has no readable text, perhaps it is a scan; "
    "export the CV as a text PDF or as a DOCX"
)
PDF_DAMAGED = "the PDF cannot be parsed; it may be damaged or not a PDF"
DOCX_DAMAGED = (
    "the DOCX cannot be parsed; it may be damaged, password-protected "
    "or an old .doc file"
)

_CID = re.compile(r"\(cid:\d+\)")

# pdfminer logs warnings that quote raw PDF values, such as operands and
# property lists that can hold /ActualText. With no handler configured,
# Python would print them to stderr.
_pdfminer_log = logging.getLogger("pdfminer")
_pdfminer_log.addHandler(logging.NullHandler())
_pdfminer_log.propagate = False


class CvError(Exception):
    """The CV file cannot be used. The message never contains CV text."""


def read_cv(path: Path) -> str:
    """The cleaned CV text. Raises ``CvError``."""
    suffix = path.suffix.lower()
    reader = _READERS.get(suffix)
    if reader is None:
        raise CvError(f"{path}: only .md, .txt, .pdf and .docx CVs are supported")
    text = clean_text(reader(path, _read_bytes(path)))
    if not text:
        problem = NO_PDF_TEXT if suffix == ".pdf" else "the CV is empty"
        raise CvError(f"{path}: {problem}")
    if len(text) > MAX_CV_CHARS:
        raise CvError(
            f"{path}: the CV has {len(text):,} characters; "
            f"at most {MAX_CV_CHARS:,} are supported for now"
        )
    return text


def clean_text(text: str) -> str:
    """Cleanup for every format, in this order:

    - Unicode NFKC: ligatures such as "ﬁ" become "fi", non-breaking spaces
      become spaces, decomposed umlauts are composed.
    - pdfminer's "(cid:N)" placeholders for unmapped glyphs are dropped.
    - Lines are split at every line break, including "\\r\\n" and the form
      feed pdfminer writes after each page.
    - Private-use characters (icon fonts) and control characters other than
      tab are dropped; trailing whitespace is stripped.
    - Runs of blank lines become one; none at the start or the end.
    """
    text = _CID.sub("", unicodedata.normalize("NFKC", text))
    lines = [
        "".join(char for char in line if _keep(char)).rstrip()
        for line in text.splitlines()
    ]
    kept = [
        line
        for index, line in enumerate(lines)
        if line or (index > 0 and lines[index - 1])
    ]
    return "\n".join(kept).strip("\n")


def _keep(char: str) -> bool:
    category = unicodedata.category(char)
    return category != "Co" and (category != "Cc" or char == "\t")


def _read_bytes(path: Path) -> bytes:
    """Reads at most one byte past the cap, so no file can make this read on
    and on (``/dev/zero`` included)."""
    try:
        with path.open("rb") as file:
            data = file.read(MAX_CV_BYTES + 1)
    except FileNotFoundError:
        raise CvError(f"{path}: file not found") from None
    except OSError as exc:
        raise CvError(f"{path}: cannot read the file ({exc.strerror})") from None
    if len(data) > MAX_CV_BYTES:
        raise CvError(f"{path}: the file is larger than {MAX_CV_BYTES // 1_000_000} MB")
    return data


def _plain_text(path: Path, data: bytes) -> str:
    """UTF-8; "utf-8-sig" drops the BOM some Windows editors write."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CvError(f"{path}: not UTF-8 text") from None


def _pdf_text(path: Path, data: bytes) -> str:
    pages = _parse(path, PDF_DAMAGED, lambda: _count_pdf_pages(data))
    if pages > MAX_PDF_PAGES:
        raise CvError(
            f"{path}: the PDF has more pages than the limit of {MAX_PDF_PAGES}"
        )
    return _parse(path, PDF_DAMAGED, lambda: extract_text(io.BytesIO(data)))


def _count_pdf_pages(data: bytes) -> int:
    """Stops one page past the cap; reads the page tree, not the content."""
    pages = PDFPage.get_pages(io.BytesIO(data), maxpages=MAX_PDF_PAGES + 1)
    return sum(1 for _ in pages)


def _docx_text(path: Path, data: bytes) -> str:
    unpacked = _parse(path, DOCX_DAMAGED, lambda: _unpacked_size(data))
    if unpacked > MAX_DOCX_UNPACKED_BYTES:
        raise CvError(
            f"{path}: the DOCX unpacks to more than "
            f"{MAX_DOCX_UNPACKED_BYTES // 1_000_000} MB"
        )
    result = _parse(
        path, DOCX_DAMAGED, lambda: mammoth.extract_raw_text(io.BytesIO(data))
    )
    # Any: mammoth ships no type hints; ``value`` holds the text.
    text: str = result.value
    return text


def _unpacked_size(data: bytes) -> int:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return sum(entry.file_size for entry in archive.infolist())


def _parse[T](path: Path, problem: str, call: Callable[[], T]) -> T:
    """Runs one parser call on the file's bytes in memory.

    Every exception is caught on purpose, unlike elsewhere in this project:
    the call reads nothing but the file, so whatever it raises is about the
    file. Besides their own classes, both libraries raise built-in ones on
    damaged files (pdfminer: ValueError, TypeError, AttributeError,
    AssertionError; mammoth: OSError, ExpatError, zlib.error), and their
    messages can quote the file. ``from None`` keeps the original exception
    out of every traceback.
    """
    try:
        return call()
    except PDFPasswordIncorrect:
        raise CvError(
            f"{path}: the PDF is password-protected; export it without a password"
        ) from None
    except Exception:
        raise CvError(f"{path}: {problem}") from None


_READERS: dict[str, Callable[[Path, bytes], str]] = {
    ".md": _plain_text,
    ".txt": _plain_text,
    ".pdf": _pdf_text,
    ".docx": _docx_text,
}
