"""Whole-phrase matching on normalized text."""

import time

import pytest

from job_match_agent.text import PhraseMatcher, normalize, phrase_pattern


def test_normalize() -> None:
    text = "Ｐython\N{EN DASH}Entwicklung\n  „REST“  \N{RIGHT SINGLE QUOTATION MARK}"
    assert normalize(text) == 'python-entwicklung "rest" \''


@pytest.mark.parametrize(
    ("phrase", "text"),
    [
        ("C++", "Kenntnisse in C++ und C#"),
        ("C#", "C++ und C#."),
        (".NET", "Erfahrung mit .NET Core"),
        ("Projekt-Management", "Projekt\N{EN DASH}Management"),
        ("REST", "REST-APIs"),
        ("project management", "Project\nManagement"),
    ],
)
def test_a_whole_phrase_is_found(phrase: str, text: str) -> None:
    assert phrase_pattern(phrase).search(normalize(text))


@pytest.mark.parametrize(
    ("phrase", "text"),
    [
        ("Java", "JavaScript"),
        ("C", "Cobol"),
        ("SQL", "PostgreSQL"),
        ("React", "Reactive"),
    ],
)
def test_part_of_a_word_is_not_found(phrase: str, text: str) -> None:
    assert not phrase_pattern(phrase).search(normalize(text))


def test_matcher_lists_found_phrases_once_in_phrase_order() -> None:
    matcher = PhraseMatcher(["SQL", "Python", "Java", "Docker"])
    text = "Python, Python und Docker; PostgreSQL. JavaScript."
    assert matcher.found_in(text) == ("Python", "Docker")


def test_matcher_skips_empty_phrases() -> None:
    assert PhraseMatcher(["", "  ", "Python"]).found_in("Python") == ("Python",)


def test_matcher_without_phrases() -> None:
    assert PhraseMatcher([]).found_in("Python") == ()


def test_matcher_is_fast_on_a_long_ad() -> None:
    matcher = PhraseMatcher([f"Skill {i}" for i in range(40)])
    text = "Skill " * 20_000
    start = time.perf_counter()
    assert matcher.found_in(text) == ()
    assert time.perf_counter() - start < 1.0
