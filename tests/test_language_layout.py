"""Repairing an ad's layout: hard wraps and glued headings, on fictional ads."""

import time

import pytest

from job_match_agent.language import (
    MIN_WRAPPED_CHARS,
    ad_requirements,
    is_section_heading,
    join_wrapped_lines,
    split_glued,
    split_sentences,
)

# A line of exactly MIN_WRAPPED_CHARS that ends mid-phrase.
WRAPPED = "Für die Arbeit im Kundenteam brauchst du"
assert len(WRAPPED) == MIN_WRAPPED_CHARS


def _levels(description: str) -> list[tuple[str, str | None, bool]]:
    return [(r.language, r.level, r.optional) for r in ad_requirements(description)]


# Hard wraps


def test_a_wrapped_requirement_is_read_whole() -> None:
    ad = f"{WRAPPED} sehr\ngute Deutschkenntnisse und gute Englischkenntnisse."
    assert split_sentences(ad) == [
        f"{WRAPPED} sehr gute Deutschkenntnisse und gute Englischkenntnisse."
    ]
    assert _levels(ad) == [("German", "C1", False), ("English", "B2", False)]
    # Before the fix, "sehr" and "gute" were read apart: German was B2.
    assert _levels(ad.replace("sehr\n", "sehr.\n")) == [
        ("German", "B2", False),
        ("English", "B2", False),
    ]


def test_three_wrapped_lines_join_into_one() -> None:
    ad = (
        "Du verfügst über sehr gute Deutsch- und gute Englischkenntnisse in\n"
        "Wort und Schrift und bringst Erfahrung im Kundenservice mit, idealerweise\n"
        "aus der Logistik."
    )
    assert len(split_sentences(ad)) == 1
    assert _levels(ad) == [("German", "C1", False), ("English", "B2", False)]


@pytest.mark.parametrize(
    "ad",
    [
        "Sehr gute Deutsch- und Englischkenntnisse\nFranzösisch von Vorteil",
        "Kurz und knapp ohne Satzende\ngute Englischkenntnisse",  # short line
        f"{WRAPPED} gute Deutschkenntnisse.\nund mehr",  # ends a sentence
        f"{WRAPPED} gute Deutschkenntnisse:\nund mehr",
        f"{WRAPPED}\n\ngute Englischkenntnisse",  # blank line
        f"{WRAPPED}\n- gute Englischkenntnisse",  # bullet
        f"{WRAPPED}\n• gute Englischkenntnisse",
        f"{WRAPPED}\n2. gute Englischkenntnisse",
        f"{WRAPPED}\n## gute Englischkenntnisse",  # heading mark
        f"{WRAPPED}\nIhre Vorteile:",  # a section heading of its own
        f"## {WRAPPED} und noch viel mehr\nund mehr",  # a heading never joins
    ],
)
def test_lines_that_are_not_wrapped_stay_apart(ad: str) -> None:
    assert len(join_wrapped_lines(ad.splitlines())) == len(ad.splitlines())


def test_a_bullet_list_without_bullets_stays_apart() -> None:
    """The case the lowercase rule is for: two capitalized items."""
    ad = "Sehr gute Deutsch- und Englischkenntnisse\nFranzösisch von Vorteil"
    assert _levels(ad) == [
        ("German", "C1", False),
        ("English", "C1", False),
        ("French", None, True),
    ]


def test_a_wrapped_bullet_continues_on_the_next_line() -> None:
    ad = f"- {WRAPPED}\ngute Deutschkenntnisse\n- Teamgeist"
    assert split_sentences(ad) == [
        f"{WRAPPED} gute Deutschkenntnisse",
        "Teamgeist",
    ]


def test_join_nothing() -> None:
    assert join_wrapped_lines([]) == []


# Glued headings


@pytest.mark.parametrize(
    ("line", "pieces"),
    [
        (
            "Verhandlungssichere Deutschkenntnisse Von Vorteil, aber kein Muss: SQL",
            [
                "Verhandlungssichere Deutschkenntnisse ",
                "Von Vorteil, aber kein Muss: SQL",
            ],
        ),
        (
            "fließend Deutsch (Niveau C1) Benefits Attraktives Gehalt",
            ["fließend Deutsch (Niveau C1) ", "Benefits Attraktives Gehalt"],
        ),
        (
            "gute Englischkenntnisse Das bringst Du mit Teamgeist",
            ["gute Englischkenntnisse ", "Das bringst Du mit Teamgeist"],
        ),
        (
            "Deutsch C1 Wir bieten Ihnen ein Team",  # the longest heading wins
            ["Deutsch C1 ", "Wir bieten Ihnen ein Team"],
        ),
        (
            "Erfahrung mit SAP von Vorteil Gute Deutschkenntnisse",
            ["Erfahrung mit SAP von Vorteil ", "Gute Deutschkenntnisse"],
        ),
        (
            "Englischkenntnisse wünschenswert Ihre Vorteile",
            ["Englischkenntnisse wünschenswert ", "Ihre Vorteile"],
        ),
        ("Polnisch ist ein Plus Deutsch C1", ["Polnisch ist ein Plus ", "Deutsch C1"]),
    ],
)
def test_split_glued(line: str, pieces: list[str]) -> None:
    assert split_glued(line) == pieces


@pytest.mark.parametrize(
    "line",
    [
        "Gute Englischkenntnisse sind von Vorteil",  # nothing follows
        "Englisch von Vorteil, gerne auch Französisch",
        "Wünschenswerte Englischkenntnisse",  # the marker comes first
        "Gute Kenntnisse in Englisch sind wünschenswert und wichtig",
        "Englisch von Vorteil 2026",  # no capital letter follows
        "Wir zeigen dir, was wir bieten können",  # lowercase: running text
        "Ihre Vorteile bei uns",  # at the start of the line
        "Unsere Benefitsliste",  # not the whole word
        "## Ihre Vorteile",  # the heading mark is not left alone
        "- Benefits",
        "Von Vorteil Gute Deutschkenntnisse",  # a capital marker is a heading
    ],
)
def test_no_split(line: str) -> None:
    assert split_glued(line) == [line]


def test_a_glued_heading_no_longer_marks_the_requirement_optional() -> None:
    ad = "Verhandlungssichere Deutschkenntnisse Von Vorteil, aber kein Muss:"
    assert _levels(ad) == [("German", "C2", False)]
    glued = "Kenntnisse in SAP von Vorteil Gute Deutschkenntnisse,"
    assert _levels(glued) == [("German", "B2", False)]


def test_requirements_under_an_optional_heading_are_not_optional() -> None:
    """A known blind spot: the heading is split off, not carried over."""
    ad = "Deutsch C1 Von Vorteil, aber kein Muss: Englischkenntnisse"
    assert _levels(ad) == [("German", "C1", False), ("English", None, False)]


@pytest.mark.parametrize(
    "line", ["Ihre Vorteile", "ihre   vorteile:", "Von Vorteil, aber kein Muss:"]
)
def test_is_section_heading(line: str) -> None:
    assert is_section_heading(line)


def test_a_requirement_is_no_section_heading() -> None:
    assert not is_section_heading("Ihre Vorteile und Deutsch C1")


# Untrusted input: linear in the ad


LONG = 100_000


@pytest.mark.parametrize(
    "text",
    [
        "Benefits " * (LONG // 9),
        "a Benefits " * (LONG // 11),
        "x von Vorteil Gute " * (LONG // 19),
        "Von Vorteil, aber kein Muss: " * (LONG // 29),
        (WRAPPED + "\nund\n") * (LONG // 46),
        (WRAPPED + "\n") * (LONG // 41),
        "\n" * LONG,
    ],
)
def test_layout_is_fast(text: str) -> None:
    started = time.perf_counter()
    split_sentences(text)
    ad_requirements(text)
    assert time.perf_counter() - started < 1.0
