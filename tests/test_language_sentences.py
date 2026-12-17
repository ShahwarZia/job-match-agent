import time

import pytest

from job_match_agent.language import split_sentences


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "## Ihr Profil\n\n- Sehr gute Deutschkenntnisse\n- Englisch von Vorteil\n",
            ["Ihr Profil", "Sehr gute Deutschkenntnisse", "Englisch von Vorteil"],
        ),
        (
            "* Deutsch C1\n+ Englisch B2\n1. Erfahrung mit Python\n2) Teamgeist",
            ["Deutsch C1", "Englisch B2", "Erfahrung mit Python", "Teamgeist"],
        ),
        ("  –  Deutsch fließend", ["Deutsch fließend"]),
        ("###Sprachen", ["Sprachen"]),
        (
            "Deutsch C1 • Englisch B2 ▪ Französisch",
            ["Deutsch C1", "Englisch B2", "Französisch"],
        ),
        ("**Deutsch** auf C1-Niveau", ["Deutsch auf C1-Niveau"]),
        ("Deutsch   fließend\t ", ["Deutsch fließend"]),
        ("Deutsch C1", ["Deutsch C1"]),
        (
            "Deutsch\r\nEnglisch\rFranzösisch\vSpanisch\fPolnisch Dänisch",
            ["Deutsch", "Englisch", "Französisch", "Spanisch", "Polnisch", "Dänisch"],
        ),
        ("", []),
        ("\n\n   \n", []),
    ],
)
def test_lines_bullets_and_marks(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Sehr gute Deutschkenntnisse. Englisch von Vorteil.",
            ["Sehr gute Deutschkenntnisse.", "Englisch von Vorteil."],
        ),
        ("Deutsch (C1). Englisch (B2)!", ["Deutsch (C1).", "Englisch (B2)!"]),
        ("Wirklich? Ja!", ["Wirklich?", "Ja!"]),
        (
            'Gesucht wird "fließend." Dann Englisch.',
            ['Gesucht wird "fließend."', "Dann Englisch."],
        ),
        ("Seit 2020. Wir suchen dich.", ["Seit 2020.", "Wir suchen dich."]),
        ("Deutsch fließend . Englisch gut", ["Deutsch fließend .", "Englisch gut"]),
    ],
)
def test_sentence_ends(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Sprachkenntnisse, z. B. Deutsch und Englisch, sind wichtig.",
        "Kenntnisse z.B. in Python und Englisch.",
        "Deutsch mind. B2 bzw. C1, ggf. Englisch inkl. Fachbegriffe.",
        "Studium (B.Sc.) oder Ausbildung mit Englisch.",
        "Ausbildung im 3. Lehrjahr mit Deutsch.",
        "Sprachen u. a. Deutsch und Englisch.",
        "Java, Python etc. sowie Englisch.",
        "Weitere Sprachen (bzw. Dialekte) willkommen.",
        "Dipl. Ing. mit Englisch und ca. 5 Jahren Erfahrung.",
    ],
)
def test_no_split_after_abbreviations(text: str) -> None:
    assert split_sentences(text) == [text]


@pytest.mark.parametrize(
    ("line", "count"),
    [
        ("Deutsch fließend. " * 6_000, 6_000),
        ("x" * 100_000, 1),
        ("a. " * 33_000, 1),
        ("1. " * 33_000, 1),
        ("•" * 100_000, 0),
        ("#" * 100_000, 0),
    ],
)
def test_long_line_is_fast(line: str, count: int) -> None:
    started = time.perf_counter()
    assert len(split_sentences(line)) == count
    assert time.perf_counter() - started < 1.0
