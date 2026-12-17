import time

import pytest

from job_match_agent.language import (
    LEVELS,
    codes_in,
    level_from_text,
    lowest,
    rank,
    wordings_in,
)


def test_levels_in_cefr_order() -> None:
    assert LEVELS == ("A1", "A2", "B1", "B2", "C1", "C2")
    assert [rank(level) for level in LEVELS] == [0, 1, 2, 3, 4, 5]
    assert lowest(["C1", "A2", "B2"]) == "A2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("C1", "C1"),
        ("c1", "C1"),
        ("Niveau B2", "B2"),
        ("B2-Niveau", "B2"),
        ("mind. B2", "B2"),
        ("C1+", "C1"),
        ("(C1)", "C1"),
        ("B2/C1", "B2"),
        ("B2-C1", "B2"),
        ("C1 oder B2", "B2"),
        # A code beats the wording.
        ("sehr gute Kenntnisse (mind. B2)", "B2"),
        ("verhandlungssicher, A2", "A2"),
    ],
)
def test_codes(text: str, expected: str) -> None:
    assert level_from_text(text) == expected


@pytest.mark.parametrize("text", ["C1E", "Klasse BC1", "B22", "A12", "D1"])
def test_not_a_code(text: str) -> None:
    assert codes_in(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Grundkenntnisse", "A2"),
        ("Grundkenntnissen", "A2"),
        ("Basiskenntnisse", "A2"),
        ("Basiskenntnissen", "A2"),
        ("erste Kenntnisse", "A2"),
        ("ersten Kenntnissen", "A2"),
        ("basic", "A2"),
        ("gut", "B2"),
        ("gute", "B2"),
        ("guten", "B2"),
        ("guter", "B2"),
        ("gutes", "B2"),
        ("gutem", "B2"),
        ("good", "B2"),
        ("sehr gut", "C1"),
        ("sehr gute", "C1"),
        ("sehr  guten", "C1"),
        ("fließend", "C1"),
        ("fliessend", "C1"),
        ("fließende", "C1"),
        ("fließendes", "C1"),
        ("FLIESSEND", "C1"),
        ("very good", "C1"),
        ("fluent", "C1"),
        ("fluently", "C1"),
        ("fluency", "C1"),
        ("hervorragend", "C1"),
        ("hervorragende", "C1"),
        ("Hervorragenden", "C1"),
        ("ausgezeichnet", "C1"),
        ("ausgezeichnete", "C1"),
        ("ausgezeichnetes", "C1"),
        ("verhandlungssicher", "C2"),
        ("verhandlungssichere", "C2"),
        ("Muttersprache", "C2"),
        ("muttersprachlich", "C2"),
        ("muttersprachliche", "C2"),
        ("Muttersprachler", "C2"),
        ("Muttersprachlerin", "C2"),
        ("Muttersprachniveau", "C2"),
        ("Muttersprachenniveau", "C2"),
        ("business fluent", "C2"),
        ("native", "C2"),
        ("native speaker", "C2"),
        ("mother tongue", "C2"),
    ],
)
def test_wording_table(text: str, expected: str) -> None:
    assert wordings_in(text) == [expected]
    assert level_from_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The most specific wording wins at its position.
        ("sehr gute Deutschkenntnisse", ["C1"]),
        ("business fluent English", ["C2"]),
        ("very good English", ["C1"]),
        # Ranges: every wording is found; level_from_text takes the lowest.
        ("gute bis sehr gute Deutschkenntnisse", ["B2", "C1"]),
        ("fließend bis verhandlungssicher", ["C1", "C2"]),
    ],
)
def test_wordings_in(text: str, expected: list[str]) -> None:
    assert wordings_in(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("gute bis sehr gute Deutschkenntnisse", "B2"),
        ("fließend bis verhandlungssicher", "C1"),
    ],
)
def test_range_of_wordings_takes_the_lowest(text: str, expected: str) -> None:
    assert level_from_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Deutschkenntnisse erforderlich",
        "Gutachten",
        "zugute",
        "alternative",
        "Basics",
        "goodwill",
        "Gutschrift",
        "hervorragendste",
        "Auszeichnung",
        "",
    ],
)
def test_no_level(text: str) -> None:
    assert level_from_text(text) is None


@pytest.mark.parametrize(
    "line",
    ["sehr " * 20_000, "B" * 100_000, "erste " * 16_000, "C1" * 50_000],
)
def test_long_line_is_fast(line: str) -> None:
    started = time.perf_counter()
    level_from_text(line)
    wordings_in(line)
    assert time.perf_counter() - started < 1.0
