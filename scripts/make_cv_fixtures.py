"""Write the fictional CV fixtures in tests/fixtures/cv/.

    uv run python scripts/make_cv_fixtures.py

Offline and fictional: the content is the invented Alex Muster from
samples/cv_sample.md, with umlauts. Regenerating gives byte-identical files
with the locked library versions: reportlab runs in invariant mode (fixed
dates, document ID and encryption keys), and the DOCX gets fixed core
properties and fixed zip entry times. Never edit the fixtures by hand;
change this script and run it again.

Lines are wrapped here, never by a library, so tests can name them literally.
Bullets are "- ", as in the sample: reportlab writes "•" as code 127, which
pdfminer reads as "(cid:127)".
"""

import io
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import docx
from docx.shared import Cm, Pt
from docx.table import _Cell
from reportlab import rl_config
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

OUT_DIR = Path(__file__).parent.parent / "tests" / "fixtures" / "cv"
PASSWORD = "fictional"
FIXED_TIME = datetime(2026, 1, 1, tzinfo=UTC)
ZIP_TIME = (2026, 1, 1, 0, 0, 0)

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 50.0
REGULAR, BOLD = "Helvetica", "Helvetica-Bold"
SIZE, LEADING = 10.0, 12.0
NAME_SIZE = 16.0
# pdfminer merged a sidebar line with a main line at 6 and 4 pt; at 24 pt no
# pair of 10 pt Helvetica glyphs comes near its merge distance.
COLUMN_GAP = 24.0

Section = tuple[str, tuple[str, ...]]

NAME = "Alex Muster"
TITLE = "Software developer (Python, TypeScript)"
CONTACT_LINE = "Musterstraße 12, 24103 Kiel, alex.muster@example.org"

CONTACT: Section = (
    "Contact",
    ("Musterstraße 12", "24103 Kiel", "alex.muster@example.org"),
)
SKILLS: Section = (
    "Skills",
    (
        "Python, FastAPI, Django",
        "Celery, REST, OpenAPI",
        "TypeScript, React, Vite",
        "PostgreSQL, Redis, pandas",
        "Git, Docker, Linux",
    ),
)
LANGUAGES: Section = ("Languages", ("German: B2 (Präsentationen)", "English: C1"))
PROFILE: Section = (
    "Profile",
    (
        "Backend-focused software developer with five years of",
        "experience in Python, plus frontends in TypeScript and React.",
    ),
)
EXPERIENCE: Section = (
    "Experience",
    (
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
    ),
)
EDUCATION: Section = (
    "Education",
    ("B.Sc. Computer Science, Fachhochschule Beispielstadt", "2016 to 2020"),
)
INTERESTS: Section = (
    "Interests",
    ("Sailing on the Kieler Förde", "Übungsleitung für Jugendliche in a sailing club"),
)

SIDEBAR = (CONTACT, SKILLS, LANGUAGES)
MAIN = (PROFILE, EXPERIENCE, EDUCATION, INTERESTS)
ONE_COLUMN_PAGES = ((PROFILE, EXPERIENCE), (EDUCATION, SKILLS, LANGUAGES, INTERESTS))

Row = tuple[str, str]  # (font, text); empty text is an empty row


def main() -> None:
    if "reportlab.lib.pdfencrypt" in sys.modules:
        raise RuntimeError("pdfencrypt was imported before invariant mode was on")
    rl_config.invariant = 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fixtures = {
        "one_column.pdf": one_column_pdf,
        "two_columns.pdf": two_columns_pdf,
        "two_columns.docx": two_columns_docx,
        "no_text.pdf": no_text_pdf,
        "password.pdf": password_pdf,
    }
    for name, build in fixtures.items():
        data = build()
        (OUT_DIR / name).write_bytes(data)
        print(f"{name}: {len(data):,} bytes")


# PDF


def one_column_pdf() -> bytes:
    """Two pages; the page break comes after Experience."""
    buffer = io.BytesIO()
    canvas = _canvas(buffer)
    width = PAGE_WIDTH - 2 * MARGIN
    for index, sections in enumerate(ONE_COLUMN_PAGES):
        y = PAGE_HEIGHT - MARGIN
        if index == 0:
            y = _draw_header(canvas, (TITLE, CONTACT_LINE), width)
        _draw_rows(canvas, MARGIN, y, _rows(sections), width)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def two_columns_pdf() -> bytes:
    """A sidebar on the left, drawn row by row with the main column, as design
    tools export it: each row is the sidebar line, then the main line."""
    buffer = io.BytesIO()
    canvas = _canvas(buffer)
    y = _draw_header(canvas, (TITLE,), PAGE_WIDTH - 2 * MARGIN)
    sidebar, main = _rows(SIDEBAR), _rows(MAIN)
    sidebar_width = max(stringWidth(text, font, SIZE) for font, text in sidebar)
    x_main = MARGIN + sidebar_width + COLUMN_GAP
    _check_width(main, PAGE_WIDTH - MARGIN - x_main)
    for row in range(max(len(sidebar), len(main))):
        for x, rows in ((MARGIN, sidebar), (x_main, main)):
            if row < len(rows) and rows[row][1]:
                canvas.setFont(rows[row][0], SIZE)
                canvas.drawString(x, y, rows[row][1])
        y -= LEADING
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def no_text_pdf() -> bytes:
    """Stands in for a scan: a frame, a photo box and bars, but no text."""
    buffer = io.BytesIO()
    canvas = _canvas(buffer)
    canvas.rect(MARGIN, MARGIN, PAGE_WIDTH - 2 * MARGIN, PAGE_HEIGHT - 2 * MARGIN)
    canvas.setFillGray(0.7)
    canvas.rect(MARGIN + 20, PAGE_HEIGHT - MARGIN - 140, 100, 120, fill=1)
    canvas.setLineWidth(6)
    for row in range(20):
        y = PAGE_HEIGHT - MARGIN - 180 - row * 24
        canvas.line(MARGIN + 20, y, PAGE_WIDTH - MARGIN - 20 - (row % 3) * 60, y)
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def password_pdf() -> bytes:
    """One page, encrypted with a user password (128-bit)."""
    # pdfencrypt fixes its random bytes when it is imported, and only in
    # invariant mode, so it is imported here, after main() turned that on.
    from reportlab.lib.pdfencrypt import StandardEncryption

    buffer = io.BytesIO()
    canvas = _canvas(buffer, encrypt=StandardEncryption(PASSWORD, strength=128))
    width = PAGE_WIDTH - 2 * MARGIN
    y = _draw_header(canvas, (TITLE, CONTACT_LINE), width)
    _draw_rows(canvas, MARGIN, y, _rows((PROFILE,)), width)
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def _canvas(buffer: io.BytesIO, encrypt: object = None) -> Canvas:
    canvas = Canvas(buffer, pagesize=A4, encrypt=encrypt)
    canvas.setTitle("Fictional sample CV")
    canvas.setAuthor(f"{NAME} (fictional)")
    return canvas


def _draw_header(canvas: Canvas, lines: tuple[str, ...], width: float) -> float:
    """Draws the name and the lines below it; returns the next baseline."""
    y = PAGE_HEIGHT - MARGIN
    canvas.setFont(BOLD, NAME_SIZE)
    canvas.drawString(MARGIN, y, NAME)
    rows = [(REGULAR, line) for line in lines]
    return _draw_rows(canvas, MARGIN, y - 20, rows, width) - LEADING


def _draw_rows(
    canvas: Canvas, x: float, y: float, rows: list[Row], width: float
) -> float:
    """Draws one row per line; returns the baseline after the last row."""
    _check_width(rows, width)
    for font, text in rows:
        if text:
            canvas.setFont(font, SIZE)
            canvas.drawString(x, y, text)
        y -= LEADING
    return y


def _rows(sections: tuple[Section, ...]) -> list[Row]:
    """A bold heading, then its lines; an empty row between sections."""
    rows: list[Row] = []
    for heading, lines in sections:
        if rows:
            rows.append((REGULAR, ""))
        rows.append((BOLD, heading))
        rows.extend((REGULAR, line) for line in lines)
    return rows


def _check_width(rows: list[Row], width: float) -> None:
    for font, text in rows:
        if stringWidth(text, font, SIZE) > width:
            raise ValueError(f"line too wide for its column: {text!r}")


# DOCX


def two_columns_docx() -> bytes:
    """The name and title, then one table row: the sidebar in the left cell,
    the main column in the right cell."""
    document = docx.Document()
    properties = document.core_properties
    properties.author = properties.last_modified_by = f"{NAME} (fictional)"
    properties.title = "Fictional sample CV"
    properties.comments = "Test fixture written by scripts/make_cv_fixtures.py"
    properties.created = properties.modified = FIXED_TIME
    properties.revision = 1
    name = document.add_paragraph().add_run(NAME)
    name.bold = True
    name.font.size = Pt(NAME_SIZE)
    document.add_paragraph(TITLE)
    sidebar, main = document.add_table(rows=1, cols=2).rows[0].cells
    _fill_cell(sidebar, SIDEBAR, Cm(5))
    _fill_cell(main, MAIN, Cm(11))
    buffer = io.BytesIO()
    document.save(buffer)
    return _fixed_zip_times(buffer.getvalue())


def _fill_cell(cell: _Cell, sections: tuple[Section, ...], width: Cm) -> None:
    """Bold headings; lines that start with "- " become List Bullet paragraphs,
    as Word writes them: the bullet is numbering, not text."""
    cell.width = width
    for index, (heading, lines) in enumerate(sections):
        # A new cell holds one empty paragraph; the first heading goes there.
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        paragraph.add_run(heading).bold = True
        for line in lines:
            if line.startswith("- "):
                cell.add_paragraph(line.removeprefix("- "), style="List Bullet")
            else:
                cell.add_paragraph(line)


def _fixed_zip_times(data: bytes) -> bytes:
    """The same entries in the same order, with a fixed time and attributes:
    python-docx stamps every entry with the current time."""
    output = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data)) as source,
        zipfile.ZipFile(output, "w") as target,
    ):
        for entry in source.infolist():
            fixed = zipfile.ZipInfo(entry.filename, date_time=ZIP_TIME)
            fixed.compress_type = zipfile.ZIP_DEFLATED
            fixed.create_system = 3  # Unix, on every OS
            fixed.external_attr = 0o644 << 16
            target.writestr(fixed, source.read(entry.filename))
    return output.getvalue()


if __name__ == "__main__":
    main()
