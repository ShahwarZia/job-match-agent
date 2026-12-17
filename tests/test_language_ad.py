"""Finding language requirements, on fictional ad sentences."""

import time
from pathlib import Path

import pytest

from evals.language.labels import load_labels
from evals.language.scoring import measure
from job_match_agent.language import (
    MAX_MEMBERS,
    MAX_SENTENCE_CHARS,
    LanguageName,
    Level,
    ad_requirements,
    sentence_requirements,
)

Found = list[tuple[LanguageName, Level | None, bool]]


def found(sentence: str) -> Found:
    return [(r.language, r.level, r.optional) for r in sentence_requirements(sentence)]


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # The forms that name a language.
        ("Deutschkenntnisse erforderlich", [("German", None, False)]),
        ("Fachenglisch im Alltag", [("English", None, False)]),
        ("Englisch-Kenntnisse (B2)", [("English", "B2", False)]),
        ("Kommunikation in deutscher Sprache", [("German", None, False)]),
        ("Schweizerdeutsch ist hilfreich", [("German", None, False)]),
        ("German skills", [("German", None, False)]),
        ("native German speaker", [("German", "C2", False)]),
        ("fluent German", [("German", "C1", False)]),
        ("German: C1", [("German", "C1", False)]),
        (
            "deutsche und englische Sprache",
            [("German", None, False), ("English", None, False)],
        ),
        # Words with a stem that name no requirement.
        ("Wir sind ein Unternehmen in Deutschland", []),
        ("Partner der Deutschen Bahn", []),
        ("für den deutschen Markt", []),
        ("Deutschkurs inklusive", []),
        ("deutschsprachige Kunden", []),
        ("a German company", []),
        ("Spanish is a plus", []),
    ],
)
def test_mentions(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # A level binds only directly next to its language.
        ("Gute Laune und Deutschkenntnisse", [("German", None, False)]),
        ("Sehr gute Kenntnisse in MS Office und Deutsch", [("German", None, False)]),
        ("Führerschein Klasse C1 und Deutschkenntnisse", [("German", None, False)]),
        ("Deutschkenntnisse und Führerschein Klasse C1", [("German", None, False)]),
        (
            "Deutsch fließend, Englisch gut",
            [("German", "C1", False), ("English", "B2", False)],
        ),
        # A level directly before a language belongs to it.
        (
            "Deutsch gute Englischkenntnisse",
            [("German", None, False), ("English", "B2", False)],
        ),
        ("C1-Deutschkenntnisse", [("German", "C1", False)]),
        ("Deutsch als Muttersprache", [("German", "C2", False)]),
        ("Polnisch auf einem guten Niveau", [("Polish", "B2", False)]),
        # Ranges and several codes: the lowest.
        ("Deutsch auf B2/C1-Niveau", [("German", "B2", False)]),
        ("Englisch B2 bis C1", [("English", "B2", False)]),
        ("gute bis sehr gute Englischkenntnisse", [("English", "B2", False)]),
        ("B2/C1/C2 Deutschkenntnisse", [("German", "B2", False)]),
        # A range is at most MAX_RANGE levels long.
        ("A2/B1/B2/C1 Deutschkenntnisse", [("German", "B1", False)]),
        (
            "Deutsch und gute bis sehr gute Englischkenntnisse",
            [("German", None, False), ("English", "B2", False)],
        ),
        (
            "Deutsch und A2/B1/B2/C1 Englisch",
            [("German", None, False), ("English", "B1", False)],
        ),
        ("Deutsch-Englisch", [("German", None, False), ("English", None, False)]),
        # An optional word without a level marks the clause.
        ("Deutsch idealerweise mindestens", [("German", None, True)]),
        (
            "fließende bis verhandlungssichere Deutschkenntnisse",
            [("German", "C1", False)],
        ),
        # Brackets, fillers and a separator after the language.
        (
            "Italienischkenntnisse in Wort und Schrift (Niveau B1)",
            [("Italian", "B1", False)],
        ),
        (
            "Englischkenntnisse (für Handbücher) / Sprachniveau B2",
            [("English", "B2", False)],
        ),
        ("Deutsch (B2", [("German", None, False)]),
        ("Deutsch (" + "x " * 20 + "C1)", [("German", None, False)]),
    ],
)
def test_binding(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        (
            "Sehr gute Deutsch- und Französischkenntnisse",
            [("German", "C1", False), ("French", "C1", False)],
        ),
        (
            "Verhandlungssichere Deutsch- und gute Spanischkenntnisse",
            [("German", "C2", False), ("Spanish", "B2", False)],
        ),
        (
            "Deutsch, Englisch und Französisch auf C1-Niveau",
            [
                ("German", "C1", False),
                ("English", "C1", False),
                ("French", "C1", False),
            ],
        ),
        (
            "Sprachen: Deutsch, Englisch, und Spanisch (B2)",
            [
                ("German", "B2", False),
                ("English", "B2", False),
                ("Spanish", "B2", False),
            ],
        ),
        (
            "in Deutsch und in Italienisch",
            [("German", None, False), ("Italian", None, False)],
        ),
        # A list's commas come before its "und": "A und B, C oder D" is two.
        (
            "Sehr gute Deutsch- und Englischkenntnisse, Polnisch oder Russisch "
            "von Vorteil",
            [
                ("German", "C1", False),
                ("English", "C1", False),
                ("Polish", None, True),
                ("Russian", None, True),
            ],
        ),
        # A comma joins only in a list closed by "und", "oder" or the like.
        (
            "Sehr gute Deutschkenntnisse, Englischkenntnisse von Vorteil",
            [("German", "C1", False), ("English", None, True)],
        ),
        (
            "Deutsch und Englisch, gute MS-Office-Kenntnisse",
            [("German", None, False), ("English", None, False)],
        ),
        # Joined by "oder", "bzw." or "or": one is enough, so unclear.
        (
            "Deutsch oder Englisch (C1)",
            [("German", None, False), ("English", None, False)],
        ),
        (
            "Englisch bzw. Französisch",
            [("English", None, False), ("French", None, False)],
        ),
        ("English or German (C1)", [("English", None, False), ("German", None, False)]),
    ],
)
def test_groups(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


def test_long_list_starts_a_new_group() -> None:
    names = ["Deutsch", "Englisch", "Französisch", "Spanisch", "Italienisch"]
    names += ["Polnisch", "Russisch", "Türkisch", "Arabisch"]
    result = found(" und ".join(names) + " (C1)")
    assert len(names) == MAX_MEMBERS + 1
    assert [level for _, level, _ in result] == [None] * MAX_MEMBERS + ["C1"]


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # An explicit code beats the wording.
        ("Sehr gute Englischkenntnisse (B2)", [("English", "B2", False)]),
        ("Gute Deutschkenntnisse (C1)", [("German", "C1", False)]),
        # Levels marked optional give a second, optional requirement.
        (
            "Deutschkenntnisse (B2, idealerweise C1)",
            [("German", "B2", False), ("German", "C1", True)],
        ),
        (
            "Englischkenntnisse mindestens B2, wünschenswert C1",
            [("English", "B2", False), ("English", "C1", True)],
        ),
        (
            "Deutsch B2 idealerweise C1",
            [("German", "B2", False), ("German", "C1", True)],
        ),
        (
            "Englischkenntnisse, idealerweise C1",
            [("English", None, False), ("English", "C1", True)],
        ),
        ("Deutsch (wünschenswert)", [("German", None, True)]),
    ],
)
def test_code_beats_wording(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("Französischkenntnisse wünschenswert", [("French", None, True)]),
        (
            "Gute Deutschkenntnisse, Englisch von Vorteil",
            [("German", "B2", False), ("English", None, True)],
        ),
        ("Italienisch ist ein Plus", [("Italian", None, True)]),
        ("Spanish skills are a plus", [("Spanish", None, True)]),
        ("Russischkenntnisse sind nice to have", [("Russian", None, True)]),
        ("Türkischkenntnisse wären ein Pluspunkt", [("Turkish", None, True)]),
        ("gerne auch Polnisch", [("Polish", None, True)]),
        # A heading glued on without punctuation shares the clause: pinned.
        (
            "Gute Deutschkenntnisse Benefits Homeoffice gerne möglich",
            [("German", "B2", True)],
        ),
        # ...but its levels never bind.
        (
            "kaufmännische Ausbildung Gute Englischkenntnisse (B2) "
            "Benefits sehr gute Bezahlung",
            [("English", "B2", False)],
        ),
        # A negation makes the clause's requirements unclear.
        ("Deutschkenntnisse sind nicht erforderlich", [("German", None, False)]),
        ("Keine Englischkenntnisse nötig", [("English", None, False)]),
        (
            "Sehr gute Deutschkenntnisse, Englisch (B2) nicht notwendig",
            [("German", "C1", False), ("English", None, False)],
        ),
    ],
)
def test_clauses(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("Sehr gute Kenntnisse der englischen Sprache", [("English", "C1", False)]),
        (
            "Gute Kenntnisse in Deutsch und Englisch",
            [("German", "B2", False), ("English", "B2", False)],
        ),
        ("Gute Kommunikationsfähigkeit in Englisch", [("English", "B2", False)]),
        ("Good communication skills in Spanish", [("Spanish", "B2", False)]),
        (
            "Gute mündliche und schriftliche Deutschkenntnisse",
            [("German", "B2", False)],
        ),
        ("Very good written and spoken English", [("English", "C1", False)]),
        ("Fließend in Französisch", [("French", "C1", False)]),
        ("good German language skills", [("German", "B2", False)]),
        (
            "Gute schriftliche und mündliche und schriftliche und mündliche "
            "Deutschkenntnisse",
            [("German", "B2", False)],
        ),
        # More mode words than MAX_MODES: the level is too far away.
        (
            "Gute schriftliche, mündliche, schriftliche, mündliche, schriftliche "
            "Deutschkenntnisse",
            [("German", None, False)],
        ),
        # Anything else between level and language breaks the bridge.
        (
            "Gute Kommunikationsfähigkeiten und Deutschkenntnisse",
            [("German", None, False)],
        ),
        ("Very good command of German", []),
    ],
)
def test_bridges(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        (
            "Deutsch– und Englischkenntnisse auf C1‐Niveau",
            [("German", "C1", False), ("English", "C1", False)],
        ),
        (
            "Sehr gute Deutsch‑ und gute Englischkenntnisse",
            [("German", "C1", False), ("English", "B2", False)],
        ),
        ("Deutsch­kenntnisse (B2)", [("German", "B2", False)]),
    ],
)
def test_dashes(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # An unclear mention beside a known level of the same language.
        (
            "Kommunikation auf Deutsch, daher sehr gute Deutschkenntnisse",
            [("German", "C1", False)],
        ),
        # Exact repeats.
        ("Deutsch (C1), also Deutsch auf C1-Niveau", [("German", "C1", False)]),
        # A different optional flag keeps both.
        (
            "Englischkenntnisse; Englisch auf B2-Niveau von Vorteil",
            [("English", None, False), ("English", "B2", True)],
        ),
    ],
)
def test_merge(sentence: str, expected: Found) -> None:
    assert found(sentence) == expected


def test_ad_requirements() -> None:
    description = (
        "## Dein Profil\n"
        "- Sehr gute Deutschkenntnisse.\n"
        "- Kommunikation auf Deutsch\n"
        "- Englisch von Vorteil\n"
        "- Sehr gute Deutschkenntnisse in Wort und Schrift\n"
    )
    result = ad_requirements(description)
    assert [(r.language, r.level, r.optional) for r in result] == [
        ("German", "C1", False),
        ("English", None, True),
    ]
    assert [r.sentence for r in result] == [
        "Sehr gute Deutschkenntnisse.",
        "Englisch von Vorteil",
    ]


@pytest.mark.parametrize("description", [None, "", "Wir bieten Obst."])
def test_ad_without_requirements(description: str | None) -> None:
    assert ad_requirements(description) == []


def test_sentence_is_cut() -> None:
    sentence = "Gute Deutschkenntnisse " + "und viel mehr " * 40
    (requirement,) = sentence_requirements(sentence)
    assert len(requirement.sentence) == MAX_SENTENCE_CHARS
    assert requirement.sentence.endswith("…")
    assert sentence.startswith(requirement.sentence[:-1])


DEV = Path(__file__).parents[1] / "evals" / "language" / "dev.json"


# Wrong on dev since the old holdout joined it: headings glued into the
# requirement ("Von Vorteil, aber kein Muss", "von Vorteil Gute ...") mark it
# optional. The parser fix empties this set.
KNOWN_WRONG = {"6842b4700b0e", "48c26367ed8e"}


def test_dev_has_no_wrong() -> None:
    """The labeled dev sentences: unclear and missed are allowed, wrong is
    not, except the known ones above. Only dev: holdout is measured once, by
    hand."""
    wrong = {
        entry.id
        for entry, scored in measure(load_labels(DEV))
        for item in scored
        if item.outcome == "wrong"
    }
    assert wrong == KNOWN_WRONG


def test_dev_holds_the_old_holdout_once() -> None:
    entries = load_labels(DEV).sentences
    assert len(entries) == 74
    assert len({entry.id for entry in entries}) == len(entries)


LONG = 100_000


@pytest.mark.parametrize(
    "sentence",
    [
        "x" * LONG,
        "(" * LONG,
        "Deutsch" * (LONG // 7),
        "Deutsch- und " * (LONG // 13),
        "Deutsch und Englisch und " * (LONG // 25),
        "gute " * (LONG // 5) + "Deutschkenntnisse",
        "schriftliche und " * (LONG // 17) + "Deutsch",
        "Deutsch " + "C1/" * (LONG // 3),
        "Deutsch (" + "C1, " * (LONG // 4),
        "Deutsch " + "mindestens " * (LONG // 11),
        "nicht, " * (LONG // 7) + "Deutsch",
    ],
)
def test_long_lines_are_fast(sentence: str) -> None:
    start = time.perf_counter()
    sentence_requirements(sentence)
    assert time.perf_counter() - start < 1.0


def test_long_ad_is_fast() -> None:
    start = time.perf_counter()
    result = ad_requirements("Sehr gute Deutschkenntnisse. " * (LONG // 29))
    assert time.perf_counter() - start < 1.0
    assert len(result) == 1
