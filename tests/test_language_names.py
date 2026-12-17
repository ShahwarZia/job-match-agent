import time
from typing import get_args

import pytest

from job_match_agent.language import (
    LANGUAGES,
    LanguageForms,
    LanguageName,
    broad_languages,
    language_from_name,
)


def test_every_language_once() -> None:
    names = [forms.name for forms in LANGUAGES]
    assert len(names) == 15
    assert sorted(names) == sorted(get_args(LanguageName))


@pytest.mark.parametrize("forms", LANGUAGES, ids=lambda forms: forms.name)
def test_german_and_english_forms_name_the_language(forms: LanguageForms) -> None:
    for stem in forms.german:
        assert language_from_name(stem.capitalize()) == forms.name
    for name in forms.english:
        assert language_from_name(name) == forms.name


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sehr gute Deutschkenntnisse", ["German"]),
        (
            "Gute Deutsch- und Englischkenntnisse in Wort und Schrift",
            ["German", "English"],
        ),
        ("Beherrschung der deutschen Sprache", ["German"]),
        ("deutsche Sprachkenntnisse", ["German"]),
        ("Deutsch (C1)", ["German"]),
        ("Fachenglisch", ["English"]),
        ("Geschäftsenglisch", ["English"]),
        ("Hochdeutsch", ["German"]),
        ("deutschsprachiges Umfeld", ["German"]),
        # Deliberately broad: the labeler marks these as no requirement.
        ("Projekte für die Deutsche Bahn", ["German"]),
        ("im norddeutschen Raum", ["German"]),
        ("fluent German", ["German"]),
        ("German (B2)", ["German"]),
        ("German-speaking team", ["German"]),
        ("Niederländisch oder Holländisch", ["Dutch"]),
        ("Mandarin", ["Chinese"]),
        ("FRANZÖSISCH", ["French"]),
        ("Französisch", ["French"]),  # decomposed umlaut
        ("Englisch, Deutsch und wieder Englisch", ["English", "German"]),
        ("Deutschland und Deutsch", ["German"]),
    ],
)
def test_broad_match_finds(text: str, expected: list[str]) -> None:
    assert broad_languages(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Arbeitsort Deutschland",
        "deutschlandweite Einsätze",
        "in Norddeutschland",
        "a company in Germany",
        "Studium der Germanistik",
        "eine Mandarine",
        "Englishman",
        "",
    ],
)
def test_broad_match_ignores(text: str) -> None:
    assert broad_languages(text) == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Deutsch", "German"),
        ("german", "German"),
        ("Deutsche Sprache", "German"),
        ("Englisch", "English"),
        ("Business English", "English"),
        ("Klingonisch", None),
        ("Deutsch/Englisch", None),
        ("", None),
    ],
)
def test_language_from_name(name: str, expected: str | None) -> None:
    assert language_from_name(name) == expected


@pytest.mark.parametrize(
    "line",
    ["Deutschland " * 9_000, "x" * 100_000, "deutsc" * 16_000, "Germa " * 20_000],
)
def test_long_line_is_fast(line: str) -> None:
    started = time.perf_counter()
    assert broad_languages(line) == []
    assert time.perf_counter() - started < 1.0
