import dataclasses
import errno
import json
import os
from pathlib import Path

import pytest
from pydantic import JsonValue

from job_match_agent.cv import read_cv
from job_match_agent.profile import (
    DRAFT_BOUNDS,
    Profile,
    ProfileDraft,
    ProfileError,
    check_profile,
    load_profile,
    save_profile,
)

SAMPLES = Path(__file__).parent.parent / "samples"
SAMPLE_PROFILE = SAMPLES / "profile_sample.json"
SAMPLE_CV = SAMPLES / "cv_sample.md"


def draft(**fields: JsonValue) -> ProfileDraft:
    """A draft with one search term and nothing else, plus ``fields``."""
    empty: dict[str, JsonValue] = {
        "search_terms": ["Softwareentwickler"],
        "city": None,
        "skills": [],
        "roles": [],
        "education": [],
        "languages": [],
    }
    return ProfileDraft.model_validate(empty | fields)


def sample_profile() -> Profile:
    return load_profile(SAMPLE_PROFILE)


# 1. The sample


def test_sample_profile_passes_the_check_against_the_sample_cv() -> None:
    sample = sample_profile()
    as_draft = ProfileDraft.model_validate(
        sample.model_dump(exclude={"version", "radius_km"})
    )

    profile, dropped = check_profile(as_draft, read_cv(SAMPLE_CV))

    assert dropped == ()
    assert profile == sample


def test_sample_profile_is_in_the_saved_format() -> None:
    expected = sample_profile().model_dump_json(indent=2) + "\n"
    assert SAMPLE_PROFILE.read_text(encoding="utf-8") == expected


# 2. The check


@pytest.mark.parametrize(
    ("skill", "cv_text", "kept"),
    [
        ("C++", "Languages: C++, C# and .NET", True),
        ("C#", "Languages: C++, C# and .NET", True),
        (".NET", "Languages: C++, C# and .NET", True),
        ("Node.js", "Dashboards with Node.js.", True),
        ("Go", "SQL (good)", False),
        ("Java", "TypeScript and JavaScript", False),
        ("python", "PYTHON", True),
        ("Software Developer", "Software\n   Developer\n", True),
        ("Software-Entwickler", "Software\N{EN DASH}Entwickler", True),
        ("Software\N{EM DASH}Entwickler", "Software-Entwickler", True),
        ("Software-Entwickler", "Software\N{NON-BREAKING HYPHEN}Entwickler", True),
        (
            'Thesis "Caching"',
            "Thesis \N{DOUBLE LOW-9 QUOTATION MARK}Caching"
            "\N{LEFT DOUBLE QUOTATION MARK}",
            True,
        ),
        ("Profiling", "Pro\N{LATIN SMALL LIGATURE FI}ling", True),
    ],
)
def test_entries_must_occur_as_whole_phrases(
    skill: str, cv_text: str, kept: bool
) -> None:
    profile, _ = check_profile(draft(skills=[skill]), cv_text)
    assert profile.skills == ((skill,) if kept else ())


def test_check_keeps_and_drops() -> None:
    mixed = draft(
        search_terms=[
            "Softwareentwickler",
            "Softwareentwickler",
            "C",
            "x" * 41,
            "Data Engineer",
            "alex@example.org",
        ],
        city="Berlin",
        skills=["Python", "Go", "python", "", "x" * 25, "alex.muster@example.org"],
        roles=[
            {"title": "Software Developer", "start_year": 2022, "end_year": None},
            {"title": "Senior Developer", "start_year": 2020, "end_year": 2022},
            {"title": "Junior Developer", "start_year": 2021, "end_year": 2022},
            {"title": "Junior Developer", "start_year": 2022, "end_year": 2020},
        ],
        education=["B.Sc. Computer Science", "M.Sc. Computer Science"],
        languages=[
            {"language": "German", "level": "B2"},
            {"language": "English", "level": "C2"},
            {"language": "English", "level": None},
        ],
    )

    profile, dropped = check_profile(mixed, read_cv(SAMPLE_CV))

    assert profile.model_dump() == {
        "version": 1,
        # Search terms are translations, never checked against the CV.
        "search_terms": ("Softwareentwickler", "Data Engineer"),
        "city": None,
        "radius_km": 25,
        "skills": ("Python",),
        "roles": (
            {"title": "Software Developer", "start_year": 2022, "end_year": None},
        ),
        "education": ("B.Sc. Computer Science",),
        "languages": (
            {"language": "German", "level": "B2"},
            {"language": "English", "level": None},
        ),
    }
    assert [entry.line() for entry in dropped] == [
        "dropped search_terms: repeated",
        "dropped search_terms: shorter than 2 characters",
        "dropped search_terms: longer than 40 characters",
        "dropped search_terms: looks like contact details",
        'dropped city "Berlin": not in the CV',
        'dropped skills "Go": not in the CV',
        "dropped skills: repeated",
        "dropped skills: empty",
        "dropped skills: longer than 24 characters",
        "dropped skills: looks like contact details",
        'dropped roles "Senior Developer": not in the CV',
        'dropped roles "Junior Developer": year 2021 not in the CV',
        'dropped roles "Junior Developer": start_year after end_year',
        'dropped education "M.Sc. Computer Science": not in the CV',
        'dropped languages "English C2": not in the CV',
    ]


def test_city_from_the_cv_is_kept() -> None:
    profile, dropped = check_profile(draft(city="kiel"), "Kiel, Germany")
    assert (profile.city, dropped) == ("kiel", ())


def test_count_bound() -> None:
    bounds = dataclasses.replace(DRAFT_BOUNDS, skills=2)

    profile, dropped = check_profile(
        draft(skills=["Python", "SQL", "Redis"]), "Python, SQL, Redis", bounds=bounds
    )

    assert profile.skills == ("Python", "SQL")
    assert [entry.line() for entry in dropped] == ["dropped skills: more than 2"]


def test_no_search_term_left() -> None:
    with pytest.raises(ProfileError) as exc_info:
        check_profile(draft(search_terms=["", "alex@example.org"]), "")
    assert str(exc_info.value) == "The model's profile has no usable search term"


# 3. Storage


def test_save_creates_folders_and_round_trips_umlauts(tmp_path: Path) -> None:
    path = tmp_path / "data" / "profile.json"
    profile = sample_profile().model_copy(
        update={"city": "Lübeck", "skills": ("Prüfstandsautomatisierung",)}
    )

    save_profile(profile, path)

    raw = path.read_bytes()
    assert '"city": "Lübeck"'.encode() in raw
    assert "Prüfstandsautomatisierung".encode() in raw
    assert load_profile(path) == profile
    assert os.listdir(path.parent) == ["profile.json"]


def test_save_refuses_to_replace_without_force(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    path.write_text("my edits", encoding="utf-8")

    with pytest.raises(ProfileError) as exc_info:
        save_profile(sample_profile(), path)
    assert str(exc_info.value) == (
        f"{path}: a profile exists already and may hold your edits; "
        "use --force to replace it"
    )
    assert path.read_text(encoding="utf-8") == "my edits"


def test_save_with_force_replaces(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    path.write_text("my edits", encoding="utf-8")

    save_profile(sample_profile(), path, force=True)

    assert load_profile(path) == sample_profile()


def test_failed_write_keeps_the_old_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "profile.json"
    path.write_text("my edits", encoding="utf-8")

    def disk_full(source: str | Path, target: str | Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    with pytest.raises(ProfileError) as exc_info:
        save_profile(sample_profile(), path, force=True)
    assert str(exc_info.value) == (
        f"{path}: cannot write the file (No space left on device)"
    )
    assert path.read_text(encoding="utf-8") == "my edits"
    assert os.listdir(tmp_path) == ["profile.json"]  # no temporary file left


def test_folder_that_cannot_be_made(tmp_path: Path) -> None:
    (tmp_path / "data").write_text("a file, not a folder", encoding="utf-8")
    path = tmp_path / "data" / "profile.json"

    with pytest.raises(ProfileError) as exc_info:
        save_profile(sample_profile(), path)
    assert str(exc_info.value) == f"{path}: cannot write the file (File exists)"


def edited(**changes: JsonValue) -> bytes:
    """The sample profile's JSON with ``changes`` applied."""
    data = json.loads(SAMPLE_PROFILE.read_text(encoding="utf-8"))
    return json.dumps(data | changes).encode()


def long_title() -> bytes:
    data = json.loads(SAMPLE_PROFILE.read_text(encoding="utf-8"))
    data["roles"][0]["title"] = "x" * 81
    return json.dumps(data).encode()


def reversed_years() -> bytes:
    data = json.loads(SAMPLE_PROFILE.read_text(encoding="utf-8"))
    data["roles"][1]["start_year"] = 2023
    return json.dumps(data).encode()


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        pytest.param(b"\xff\xfe{}", "not UTF-8 text", id="not-utf8"),
        pytest.param(
            b"{",
            "Invalid JSON: EOF while parsing an object at line 1 column 1",
            id="invalid-json",
        ),
        pytest.param(edited(version=2), "version: Input should be 1", id="version"),
        pytest.param(
            edited(skils=["Python"]),
            "skils: Extra inputs are not permitted",
            id="unknown-field",
        ),
        pytest.param(
            edited(search_terms=[]),
            "search_terms: Tuple should have at least 1 item after validation, not 0",
            id="no-search-term",
        ),
        pytest.param(
            long_title(),
            "roles.0.title: String should have at most 80 characters",
            id="long-title",
        ),
        pytest.param(
            reversed_years(),
            "roles.1: Value error, start_year is after end_year",
            id="start-after-end",
        ),
    ],
)
def test_load_errors(tmp_path: Path, data: bytes, problem: str) -> None:
    path = tmp_path / "profile.json"
    path.write_bytes(data)

    with pytest.raises(ProfileError) as exc_info:
        load_profile(path)
    assert str(exc_info.value) == f"{path}: {problem}"


def test_load_missing_profile(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"

    with pytest.raises(ProfileError) as exc_info:
        load_profile(path)
    assert str(exc_info.value) == (
        f"{path}: no profile yet; run job-match profile --cv FILE first"
    )


def test_load_unreadable_profile(tmp_path: Path) -> None:
    with pytest.raises(ProfileError) as exc_info:
        load_profile(tmp_path)
    assert str(exc_info.value) == f"{tmp_path}: cannot read the file (Is a directory)"
