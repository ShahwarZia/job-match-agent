"""Normalising and tokenizing ad sentences, and finding language groups."""

import pytest

from job_match_agent.language import Kind, find_groups, normalize, tokenize


def test_normalize() -> None:
    text = "Deutsch‐ und Englisch‑kennt­nisse  C1−C2 – B2—x"
    assert normalize(text) == "Deutsch- und Englisch-kenntnisse C1-C2 - B2-x"


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        (
            "Sehr gute Deutsch-Kenntnisse, idealerweise C1",
            [
                ("level", "sehr gute"),
                ("word", "deutsch"),
                ("punct", "-"),
                ("skill", "kenntnisse"),
                ("punct", ","),
                ("marker", "idealerweise"),
                ("level", "c1"),
            ],
        ),
        (
            "in Wort und Schrift von Vorteil, nicht oder bzw. als auch",
            [
                ("filler", "in wort und schrift"),
                ("marker", "von vorteil"),
                ("punct", ","),
                ("negation", "nicht"),
                ("or", "oder"),
                ("or", "bzw."),
                ("and", "als auch"),
            ],
        ),
        (
            "mind. auf dem Niveau kommunikative Fähigkeiten mündliche in",
            [
                ("qualifier", "mind."),
                ("qualifier", "auf"),
                ("qualifier", "dem"),
                ("qualifier", "niveau"),
                ("skill", "kommunikative fähigkeiten"),
                ("mode", "mündliche"),
                ("prep", "in"),
            ],
        ),
        # Words only as whole words.
        (
            "Kenntnisseite Indien Nichte",
            [("word", w) for w in ("kenntnisseite", "indien", "nichte")],
        ),
    ],
)
def test_tokenize(sentence: str, expected: list[tuple[Kind, str]]) -> None:
    assert [(t.kind, t.text) for t in tokenize(sentence)] == expected


def test_levels_carry_their_level() -> None:
    code, wording = tokenize("b2 fließende")
    assert (code.level, code.code) == ("B2", True)
    assert (wording.level, wording.code) == ("C1", False)


def test_groups() -> None:
    tokens = tokenize("Deutsch- und gute Englischkenntnisse, Polnisch oder Russisch")
    first, second = find_groups(tokens)
    assert [m.language for m in first.members] == ["German", "English"]
    assert [tuple(t.text for t in own) for own in first.own] == [(), ("gute",)]
    assert not first.either
    assert [m.language for m in second.members] == ["Polish", "Russian"]
    assert second.either
    assert second.end == len(tokens)


def test_list_commas() -> None:
    tokens = tokenize("Deutsch, Englisch und Spanisch")
    (group,) = find_groups(tokens)
    assert group.commas == frozenset({1})
