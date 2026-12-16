import io
import subprocess
import sys
import traceback
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from xml.parsers.expat import ExpatError

import pytest
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.pdfparser import PDFSyntaxError
from pdfminer.psexceptions import PSEOF

from job_match_agent import cv
from job_match_agent.cv import MAX_CV_CHARS, CvError, clean_text, read_cv

SAMPLE_CV = Path(__file__).parent.parent / "samples" / "cv_sample.md"
# Written by scripts/make_cv_fixtures.py; never edited by hand.
FIXTURES = Path(__file__).parent / "fixtures" / "cv"

HEADER = ("Alex Muster", "Software developer (Python, TypeScript)")
CONTACT = ("Contact", "Musterstraße 12", "24103 Kiel", "alex.muster@example.org")
SKILLS = (
    "Skills",
    "Python, FastAPI, Django",
    "Celery, REST, OpenAPI",
    "TypeScript, React, Vite",
    "PostgreSQL, Redis, pandas",
    "Git, Docker, Linux",
)
LANGUAGES = ("Languages", "German: B2 (Präsentationen)", "English: C1")
PROFILE = (
    "Profile",
    "Backend-focused software developer with five years of",
    "experience in Python, plus frontends in TypeScript and React.",
)
EXPERIENCE = (
    "Experience",
    "Software Developer, Musterwerk Software GmbH, Kiel",
    "2022 to today",
    "- REST APIs with Python, FastAPI and PostgreSQL",
    "- Event pipeline with Celery and Redis",
    "Junior Developer, Beispiel Digital AG, Hamburg",
    "2020 to 2022",
    "- Internal dashboards with TypeScript and React",
    "Working Student, Förde Beispiel Labs, Kiel",
    "2018 to 2020",
    "- Automated test setups in Python",
)
# Word's bullets are numbering, not text.
EXPERIENCE_DOCX = tuple(line.removeprefix("- ") for line in EXPERIENCE)
EDUCATION = (
    "Education",
    "B.Sc. Computer Science, Fachhochschule Beispielstadt",
    "2016 to 2020",
)
INTERESTS = (
    "Interests",
    "Sailing on the Kieler Förde",
    "Übungsleitung für Jugendliche in a sailing club",
)
UMLAUT_WORDS = ("Musterstraße", "Förde", "Präsentationen", "Übungsleitung für")

ONE_COLUMN_TEXT = """\
Alex Muster

Software developer (Python, TypeScript)
Musterstraße 12, 24103 Kiel, alex.muster@example.org

Profile
Backend-focused software developer with five years of
experience in Python, plus frontends in TypeScript and React.

Experience
Software Developer, Musterwerk Software GmbH, Kiel
2022 to today
- REST APIs with Python, FastAPI and PostgreSQL
- Event pipeline with Celery and Redis
Junior Developer, Beispiel Digital AG, Hamburg
2020 to 2022
- Internal dashboards with TypeScript and React
Working Student, Förde Beispiel Labs, Kiel
2018 to 2020
- Automated test setups in Python

Education
B.Sc. Computer Science, Fachhochschule Beispielstadt
2016 to 2020

Skills
Python, FastAPI, Django
Celery, REST, OpenAPI
TypeScript, React, Vite
PostgreSQL, Redis, pandas
Git, Docker, Linux

Languages
German: B2 (Präsentationen)
English: C1

Interests
Sailing on the Kieler Förde
Übungsleitung für Jugendliche in a sailing club"""


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def write_bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def assert_reading_order(text: str, sections: Sequence[Sequence[str]]) -> None:
    lines = [line for line in text.splitlines() if line]
    # Every line is exactly one line of the CV: none mixes the two columns,
    # none is missing, none was added.
    assert sorted(lines) == sorted(line for section in sections for line in section)
    for section in sections:
        start = lines.index(section[0])
        assert lines[start : start + len(section)] == list(section)


# 1. Formats and reading order


def test_sample_cv_is_valid_and_fictional() -> None:
    text = read_cv(SAMPLE_CV)
    assert 2000 <= len(text) <= 3000
    assert "Fictional sample CV" in text


@pytest.mark.filterwarnings("error")
def test_one_column_pdf_across_the_page_break() -> None:
    # Page 1 ends with "- Automated test setups in Python", page 2 starts
    # with "Education": pdfminer's form feed became a line break.
    assert read_cv(FIXTURES / "one_column.pdf") == ONE_COLUMN_TEXT


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("name", "experience"),
    [("two_columns.pdf", EXPERIENCE), ("two_columns.docx", EXPERIENCE_DOCX)],
)
def test_two_columns_keep_their_reading_order(
    name: str, experience: tuple[str, ...]
) -> None:
    text = read_cv(FIXTURES / name)

    assert_reading_order(
        text,
        [HEADER, CONTACT, SKILLS, LANGUAGES, PROFILE, experience, EDUCATION, INTERESTS],
    )


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("one_column.pdf", fixture("one_column.pdf")),
        ("two_columns.pdf", fixture("two_columns.pdf")),
        ("two_columns.docx", fixture("two_columns.docx")),
        ("cv.md", "\n".join(UMLAUT_WORDS).encode()),
        ("cv.txt", "\n".join(UMLAUT_WORDS).encode()),
    ],
)
def test_umlauts_survive_in_every_format(
    tmp_path: Path, name: str, data: bytes
) -> None:
    text = read_cv(write_bytes(tmp_path / name, data))
    for word in UMLAUT_WORDS:
        assert word in text


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("CV.TXT", b"text"),
        ("CV.PDF", fixture("two_columns.pdf")),
        ("CV.Docx", fixture("two_columns.docx")),
    ],
)
def test_suffix_in_any_case(tmp_path: Path, name: str, data: bytes) -> None:
    assert read_cv(write_bytes(tmp_path / name, data))


def test_limit_applies_after_cleanup(tmp_path: Path) -> None:
    raw = "x" * MAX_CV_CHARS + "   \n\n\n\n\t\n"
    path = write_bytes(tmp_path / "cv.md", raw.encode())

    assert read_cv(path) == "x" * MAX_CV_CHARS


def test_utf8_bom_is_dropped(tmp_path: Path) -> None:
    path = write_bytes(tmp_path / "cv.txt", b"\xef\xbb\xbfAlex Muster")
    assert read_cv(path) == "Alex Muster"


# 2. Cleanup


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("\N{LATIN SMALL LIGATURE FI}nance\N{NO-BREAK SPACE}team", "finance team"),
        ("Fo\N{COMBINING DIAERESIS}rde", "Förde"),
        ("\U0000f0e0 alex.muster@example.org", " alex.muster@example.org"),
        ("Kiel\U000f0001", "Kiel"),
        ("(cid:3)Kiel(cid:127)", "Kiel"),
        ("page one\x0cpage two", "page one\npage two"),
        ("end of page\n\n\x0cnext page", "end of page\n\nnext page"),
        ("a\r\nb\rc", "a\nb\nc"),
        ("line\vbreak", "line\nbreak"),
        ("a\x00b\x07c\x1bd\x7fe", "abcde"),
        ("a\tb", "a\tb"),
        ("trailing  \t\nspaces\N{NO-BREAK SPACE}", "trailing\nspaces"),
        ("\n\n  \nfirst\n\n\n \nsecond\n \n", "first\n\nsecond"),
        ("  - indented", "  - indented"),
    ],
)
def test_clean_text(raw: str, clean: str) -> None:
    assert clean_text(raw) == clean


# 3. Errors: the message names the path and the problem, never file content,
# and the parser's exception stays out of every traceback.


def damaged_mediabox() -> bytes:
    """Same length, so pdfminer's offsets stay valid."""
    mediabox = b"/MediaBox [ 0 0 595.2756 841.8898 ]"
    return fixture("one_column.pdf").replace(
        mediabox, b"/MediaBox SECRET".ljust(len(mediabox))
    )


def docx_with(document_xml: bytes | None) -> bytes:
    """The DOCX fixture with another word/document.xml, or without one."""
    output = io.BytesIO()
    with (
        zipfile.ZipFile(FIXTURES / "two_columns.docx") as source,
        zipfile.ZipFile(output, "w") as target,
    ):
        for entry in source.infolist():
            if entry.filename != "word/document.xml":
                target.writestr(entry, source.read(entry))
        if document_xml is not None:
            target.writestr("word/document.xml", document_xml)
    return output.getvalue()


def huge_docx() -> bytes:
    """Unpacks to one byte more than the cap; compressed, a few KB."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", bytes(cv.MAX_DOCX_UNPACKED_BYTES + 1))
    return output.getvalue()


def sparse_file(path: Path, size: int) -> Path:
    with path.open("wb") as file:
        file.truncate(size)
    return path


@pytest.mark.parametrize(
    ("make", "problem", "cause"),
    [
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.doc", b"SECRET"),
            "only .md, .txt, .pdf and .docx CVs are supported",
            None,
            id="unsupported-suffix",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv", b"SECRET"),
            "only .md, .txt, .pdf and .docx CVs are supported",
            None,
            id="no-suffix",
        ),
        pytest.param(
            lambda tmp: tmp / "missing.pdf",
            "file not found",
            FileNotFoundError,
            id="not-found",
        ),
        pytest.param(
            lambda tmp: sparse_file(tmp / "cv.pdf", cv.MAX_CV_BYTES + 1),
            "the file is larger than 10 MB",
            None,
            id="file-too-large",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.txt", b"\xff\xfeSECRET"),
            "not UTF-8 text",
            UnicodeDecodeError,
            id="not-utf8",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.pdf", b"SECRET, not a PDF\n" * 20),
            cv.PDF_DAMAGED,
            PDFSyntaxError,
            id="pdf-not-a-pdf",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.pdf", fixture("one_column.pdf")[:1500]),
            cv.PDF_DAMAGED,
            PSEOF,
            id="pdf-truncated",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.pdf", damaged_mediabox()),
            cv.PDF_DAMAGED,
            TypeError,
            id="pdf-mediabox-keyword",
        ),
        pytest.param(
            # pdfminer's own message is "/b'trailerSECRET'".
            lambda tmp: write_bytes(
                tmp / "cv.pdf",
                fixture("one_column.pdf").replace(b"trailer", b"trailerSECRET"),
            ),
            cv.PDF_DAMAGED,
            AssertionError,
            id="pdf-trailer-quoted",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.pdf", fixture("password.pdf")),
            "the PDF is password-protected; export it without a password",
            PDFPasswordIncorrect,
            id="pdf-password",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.pdf", fixture("no_text.pdf")),
            "the PDF has no readable text, perhaps it is a scan; "
            "export the CV as a text PDF or as a DOCX",
            None,
            id="pdf-no-text",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.docx", b"SECRET, not a zip\n" * 20),
            cv.DOCX_DAMAGED,
            zipfile.BadZipFile,
            id="docx-not-a-zip",
        ),
        pytest.param(
            # A password-protected DOCX is an OLE container, like a .doc.
            lambda tmp: write_bytes(
                tmp / "cv.docx", bytes.fromhex("d0cf11e0a1b11ae1") + b"SECRET" * 100
            ),
            cv.DOCX_DAMAGED,
            zipfile.BadZipFile,
            id="docx-ole-container",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.docx", docx_with(None)),
            cv.DOCX_DAMAGED,
            OSError,
            id="docx-no-document",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.docx", docx_with(b"<w:document SECRET")),
            cv.DOCX_DAMAGED,
            ExpatError,
            id="docx-broken-xml",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.docx", huge_docx()),
            "the DOCX unpacks to more than 50 MB",
            None,
            id="docx-unpacked-too-large",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.md", b"  \n\t\n"),
            "the CV is empty",
            None,
            id="empty",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.md", "\U0000f0e0 (cid:3)\n".encode()),
            "the CV is empty",
            None,
            id="empty-after-cleanup",
        ),
        pytest.param(
            lambda tmp: write_bytes(tmp / "cv.md", b"SECRET" * 1400),
            "the CV has 8,400 characters; at most 8,000 are supported for now",
            None,
            id="too-long",
        ),
    ],
)
def test_cv_errors(
    tmp_path: Path,
    make: Callable[[Path], Path],
    problem: str,
    cause: type[Exception] | None,
) -> None:
    path = make(tmp_path)

    with pytest.raises(CvError) as exc_info:
        read_cv(path)
    error = exc_info.value
    assert str(error) == f"{path}: {problem}"
    if cause is None:
        assert error.__context__ is None
    else:
        # The exception each case raises, kept out of the traceback.
        assert type(error.__context__) is cause
        assert error.__suppress_context__
    assert "SECRET" not in "".join(traceback.format_exception(error))


def test_cv_that_is_a_directory(tmp_path: Path) -> None:
    path = tmp_path / "cv.md"
    path.mkdir()

    with pytest.raises(CvError) as exc_info:
        read_cv(path)
    assert str(exc_info.value) == f"{path}: cannot read the file (Is a directory)"


def test_pdf_page_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    path = FIXTURES / "one_column.pdf"  # 2 pages
    monkeypatch.setattr(cv, "MAX_PDF_PAGES", 2)
    assert read_cv(path) == ONE_COLUMN_TEXT
    monkeypatch.setattr(cv, "MAX_PDF_PAGES", 1)

    with pytest.raises(CvError) as exc_info:
        read_cv(path)
    assert str(exc_info.value) == f"{path}: the PDF has more pages than the limit of 1"


@pytest.mark.parametrize(
    ("setup", "stderr"),
    [
        pytest.param("import logging", "SECRET\n", id="without-cv-module"),
        pytest.param("import logging, job_match_agent.cv", "", id="no-handler"),
        pytest.param(
            "import logging, job_match_agent.cv; logging.basicConfig()",
            "",
            id="root-handler",
        ),
    ],
)
def test_pdfminer_warnings_are_not_printed(setup: str, stderr: str) -> None:
    """In a fresh interpreter: pytest attaches its own handlers to every
    logger, even to those that do not propagate."""
    warn = "logging.getLogger('pdfminer.pdfinterp').warning('SECRET')"
    result = subprocess.run(
        [sys.executable, "-c", f"{setup}; {warn}"],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert result.stderr == stderr
