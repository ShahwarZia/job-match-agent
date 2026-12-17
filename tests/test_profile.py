import dataclasses
import errno
import json
import os
from pathlib import Path

import pytest
from fakes import (
    SAMPLE_CV,
    SAMPLE_PROFILE,
    FakeModel,
    cut_off_reply,
    draft_reply,
    reply,
    sample_profile,
)
from pydantic import JsonValue

from job_match_agent.agent import default_request, profile_text
from job_match_agent.cv import read_cv
from job_match_agent.llm import (
    ReplyCutOffError,
    SystemMessage,
    UserMessage,
)
from job_match_agent.profile import (
    DRAFT_BOUNDS,
    Language,
    ProfileDraft,
    ProfileError,
    Role,
    check_profile,
    extract_profile,
    extraction_prompt,
    extraction_system_prompt,
    load_profile,
    profile_schema,
    save_profile,
)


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


@pytest.mark.parametrize(
    "term",
    [
        "Musterwerk GmbH",
        "Musterwerk Software GmbH & Co. KG",
        "Beispiel AG",
        "Kieler Segelverein e.V.",
        "Segelverein e. V.",
        "Example Ltd.",
        "Example Inc",
        "Example LLC",
        "Beispiel gmbh",
    ],
)
def test_search_term_with_a_legal_form_is_dropped(term: str) -> None:
    profile, dropped = check_profile(
        draft(search_terms=["Softwareentwickler", term]), ""
    )
    assert profile.search_terms == ("Softwareentwickler",)
    assert [entry.line() for entry in dropped] == [
        "dropped search_terms: looks like an employer"
    ]


def test_legal_forms_count_only_as_whole_words() -> None:
    terms = ("Java SE Entwickler", "Agile Coach", "Baggerfahrer", "Incident Manager")
    profile, dropped = check_profile(draft(search_terms=list(terms)), "")
    assert profile.search_terms == terms
    assert dropped == ()


def test_legal_forms_are_checked_only_in_search_terms() -> None:
    cv_text = "Beispiel AG, Sprachen: Deutsch"
    profile, dropped = check_profile(draft(education=["Beispiel AG"]), cv_text)
    assert profile.education == ("Beispiel AG",)
    assert dropped == ()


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


# 4. Extraction


def test_profile_schema() -> None:
    year = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    assert profile_schema() == {
        "type": "object",
        "properties": {
            "search_terms": {
                "type": "array",
                "items": {"type": "string", "maxLength": 40},
                "maxItems": 6,
                "minItems": 1,
            },
            "city": {"anyOf": [{"type": "string", "maxLength": 40}, {"type": "null"}]},
            "skills": {
                "type": "array",
                "items": {"type": "string", "maxLength": 24},
                "maxItems": 25,
            },
            "roles": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "maxLength": 50},
                        "start_year": year,
                        "end_year": year,
                    },
                    "required": ["title", "start_year", "end_year"],
                },
                "maxItems": 6,
            },
            "education": {
                "type": "array",
                "items": {"type": "string", "maxLength": 60},
                "maxItems": 3,
            },
            "languages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "language": {"type": "string", "maxLength": 20},
                        "level": {
                            "anyOf": [
                                {"type": "string", "maxLength": 30},
                                {"type": "null"},
                            ]
                        },
                    },
                    "required": ["language", "level"],
                },
                "maxItems": 4,
            },
        },
        "required": [
            "search_terms",
            "city",
            "skills",
            "roles",
            "education",
            "languages",
        ],
    }


def test_extraction_prompts() -> None:
    assert extraction_system_prompt("CV TEXT") == (
        "You turn a CV into a short profile for a job search on the job board of "
        "the German Bundesagentur für Arbeit.\n"
        "- Copy every value except search_terms word for word from the CV, in its "
        "spelling and language.\n"
        "- Leave out names, contact details, addresses, dates of birth, "
        "nationality and employer names.\n\n"
        "The CV:\n<cv>\nCV TEXT\n</cv>"
    )
    assert extraction_prompt(profile_schema()) == (
        "Write the profile now. Reply only with JSON that follows this schema:\n"
        '{"type":"object","properties":{"search_terms":{"type":"array","items":'
        '{"type":"string","maxLength":40},"maxItems":6,"minItems":1},"city":'
        '{"anyOf":[{"type":"string","maxLength":40},{"type":"null"}]},"skills":'
        '{"type":"array","items":{"type":"string","maxLength":24},"maxItems":25},'
        '"roles":{"type":"array","items":{"type":"object","properties":{"title":'
        '{"type":"string","maxLength":50},"start_year":{"anyOf":[{"type":"integer"},'
        '{"type":"null"}]},"end_year":{"anyOf":[{"type":"integer"},{"type":"null"}]}},'
        '"required":["title","start_year","end_year"]},"maxItems":6},"education":'
        '{"type":"array","items":{"type":"string","maxLength":60},"maxItems":3},'
        '"languages":{"type":"array","items":{"type":"object","properties":'
        '{"language":{"type":"string","maxLength":20},"level":{"anyOf":[{"type":'
        '"string","maxLength":30},{"type":"null"}]}},"required":["language",'
        '"level"]},"maxItems":4}},"required":["search_terms","city","skills",'
        '"roles","education","languages"]}\n'
        "- search_terms: up to 6 job titles for the search, German titles first, "
        "then English titles that job ads in Germany also use. Job titles only: "
        "never employer, project or product names.\n"
        "- city: the city the job seeker lives in or wants to work in, as in the "
        "CV; null if the CV names none.\n"
        "- skills: up to 25 skills, technologies and methods, as in the CV.\n"
        "- roles: up to 6 employments, each with its job title exactly as written "
        "in the CV, in the CV's language, without the employer; start_year and "
        "end_year are the years of that employment, as four-digit years; "
        "end_year null if it is ongoing. Projects within a job are not roles.\n"
        "- education: up to 3 degrees, as in the CV: every degree in the CV, not "
        "only the highest.\n"
        "- languages: up to 4 spoken languages: every language in the CV, "
        "including the mother tongue. The language name exactly as written in "
        "the CV, in the CV's language, and the level the CV gives for that "
        'language, exactly as written (for example "mother tongue"); level null '
        "if the CV gives none.\n"
        "Only search_terms are translated. Every other value stays exactly as "
        "written in the CV, in the CV's language."
    )


@pytest.mark.anyio
async def test_extraction_call() -> None:
    cv_text = read_cv(SAMPLE_CV)
    model = FakeModel([draft_reply(sample_profile())])

    extraction = await extract_profile(model, cv_text)

    assert extraction.profile == sample_profile()
    assert extraction.dropped == ()
    assert (
        extraction.duration_s,
        extraction.prompt_tokens,
        extraction.output_tokens,
    ) == (10.0, 100, 20)
    [call] = model.received
    assert call.tools == ()
    assert call.response_format == profile_schema()
    assert call.messages == (
        SystemMessage(content=extraction_system_prompt(cv_text)),
        UserMessage(content=extraction_prompt(profile_schema())),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("content", "problem"),
    [
        pytest.param(
            "SECRET, not JSON",
            "The model's profile is not valid: Invalid JSON: expected value at "
            "line 1 column 1",
            id="not-json",
        ),
        pytest.param(
            '{"search_terms": ["SECRET"], "skills": "SECRET"}',
            "The model's profile is not valid: city: Field required; skills: "
            "Input should be a valid array; roles: Field required; education: "
            "Field required; languages: Field required",
            id="wrong-shape",
        ),
        pytest.param(
            json.dumps(
                {
                    "search_terms": ["SECRET@example.org"],
                    "city": None,
                    "skills": [],
                    "roles": [],
                    "education": [],
                    "languages": [],
                }
            ),
            "The model's profile has no usable search term",
            id="no-search-term",
        ),
    ],
)
async def test_invalid_profile_reply(content: str, problem: str) -> None:
    with pytest.raises(ProfileError) as exc_info:
        await extract_profile(FakeModel([reply(content)]), "CV TEXT")
    assert str(exc_info.value) == problem


@pytest.mark.anyio
async def test_cut_off_profile_reply() -> None:
    with pytest.raises(ReplyCutOffError):
        await extract_profile(FakeModel([cut_off_reply()]), "CV TEXT")


# 5. The profile in a match run


def test_profile_text() -> None:
    assert profile_text(sample_profile()) == (
        "Skills: Python, TypeScript, JavaScript, SQL, FastAPI, Django, Flask, "
        "Celery, REST, OpenAPI, React, PostgreSQL, Redis, pandas, Docker\n"
        "Roles: Software Developer (2022 to today); Junior Developer (2020 to "
        "2022); Working Student, Software Development (2018 to 2020)\n"
        "Education: B.Sc. Computer Science\n"
        "Languages: German (B2); English (C1)"
    )


def test_profile_text_years_levels_and_empty_fields() -> None:
    profile = sample_profile().model_copy(
        update={
            "skills": (),
            "roles": (
                Role(title="A", start_year=None, end_year=2019),
                Role(title="B", start_year=None, end_year=None),
            ),
            "education": (),
            "languages": (Language(language="Polnisch", level=None),),
        }
    )
    assert profile_text(profile) == (
        "Roles: A (until 2019); B (ongoing)\nLanguages: Polnisch"
    )


def test_default_request() -> None:
    profile = sample_profile()
    assert default_request(profile) == (
        "Find jobs as Softwareentwickler, Python-Entwickler, Backend-Entwickler, "
        "Software Developer or Python Developer in Kiel."
    )
    one_term = profile.model_copy(update={"search_terms": ("Koch",)})
    assert default_request(one_term) == "Find jobs as Koch in Kiel."
    assert default_request(profile.model_copy(update={"city": None})) is None
