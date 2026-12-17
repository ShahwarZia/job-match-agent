"""The ad's language requirements against the profile's languages."""

import pytest

from job_match_agent.language import (
    Level,
    Verdict,
    check_languages,
    profile_levels,
    verdict,
)
from job_match_agent.profile import Language


def lang(name: str, level: str | None) -> Language:
    return Language(language=name, level=level)


@pytest.mark.parametrize(
    ("required", "in_profile", "yours", "expected"),
    [
        ("B2", True, "B2", "ok"),
        ("B2", True, "C1", "ok"),
        ("C1", True, "B2", "gap"),
        ("B2", False, None, "gap"),
        ("B2", True, None, "unclear"),
        (None, True, "B2", "unclear"),
        (None, False, None, "unclear"),
        # C2 is enough for anything, a clear level or not.
        (None, True, "C2", "ok"),
        ("C2", True, "C2", "ok"),
    ],
)
def test_verdict(
    required: Level | None, in_profile: bool, yours: Level | None, expected: Verdict
) -> None:
    assert verdict(required, in_profile, yours) == expected


def test_profile_levels() -> None:
    levels = profile_levels(
        [
            lang("Deutsch", "Muttersprache"),
            lang("English", "fließend (C1)"),
            lang("Französisch", "Grundkenntnisse"),
            lang("Spanisch", None),
            lang("Klingonisch", "C2"),
            lang("Italian", "ein bisschen"),
        ]
    )
    assert levels == {
        "German": "C2",
        "English": "C1",
        "French": "A2",
        "Spanish": None,
        "Italian": None,
    }


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        # The highest known level, in either order and either language.
        ([lang("Deutsch", "B2"), lang("German", "C1")], "C1"),
        ([lang("German", "C1"), lang("Deutsch", "B2")], "C1"),
        ([lang("Deutsch", None), lang("German", "B1")], "B1"),
        ([lang("German", "B1"), lang("Deutsch", None)], "B1"),
        ([lang("German", None), lang("Deutsch", None)], None),
    ],
)
def test_language_listed_twice(entries: list[Language], expected: Level | None) -> None:
    assert profile_levels(entries) == {"German": expected}


def test_check_languages() -> None:
    description = (
        "- Sehr gute Deutschkenntnisse (C1)\n"
        "- Englisch von Vorteil\n"
        "- Gute Französischkenntnisse\n"
        "- Kommunikation auf Deutsch\n"
    )
    checks = check_languages(
        [lang("Deutsch", "B2"), lang("English", "C2")], description
    )
    assert [
        (
            c.language,
            c.required_level,
            c.optional,
            c.in_profile,
            c.your_level,
            c.verdict,
        )
        for c in checks
    ] == [
        ("German", "C1", False, True, "B2", "gap"),
        ("English", None, True, True, "C2", "ok"),
        ("French", "B2", False, False, None, "gap"),
    ]
    assert checks[0].sentence == "Sehr gute Deutschkenntnisse (C1)"


@pytest.mark.parametrize("description", [None, "", "Wir bieten Obst."])
def test_no_requirements(description: str | None) -> None:
    assert check_languages([lang("Deutsch", "C2")], description) == ()
