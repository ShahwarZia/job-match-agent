"""Rating one job: schema, prompts, the call and the checks in code."""

import json

import pytest
from fakes import FakeModel, ad, cut_off_reply, reply, sample_profile

from job_match_agent.llm import JsonObject, OllamaError, SystemMessage, UserMessage
from job_match_agent.pipeline import (
    MAX_MISSING_CHARS,
    MAX_SKILLS,
    RATE_DESCRIPTION_CHARS,
    RATING_NUM_PREDICT,
    SCHEMA_REASON_CHARS,
    CallStats,
    FetchedAd,
    MissingCheck,
    Prescore,
    Prescored,
    Rated,
    Skipped,
    check_missing,
    cut_reason,
    is_suspect,
    matched_skills,
    rate_job,
    rating_prompt,
    rating_schema,
    rating_system_prompt,
)
from job_match_agent.profile import STORED_BOUNDS

pytestmark = pytest.mark.anyio

PROFILE = sample_profile()
SKILLS = PROFILE.skills
SCHEMA = rating_schema(SKILLS)
SYSTEM = rating_system_prompt(PROFILE, SCHEMA)
DESCRIPTION = "Wir suchen Python- und Java-Kenntnisse, Kubernetes und SQL."


def _item(ref: str = "R1", description: str | None = DESCRIPTION) -> Prescored:
    details = ad(ref, title="Backend-Entwickler", description=description)
    return Prescored(FetchedAd(ref, details), Prescore(hits=("Python",), total=15))


def _rating(
    fit: str = "partial",
    matched: list[str] | None = None,
    missing: list[str] | None = None,
    reason: str = "Python fits, Java is missing.",
) -> str:
    return json.dumps(
        {
            "fit": fit,
            "matched_skills": ["Python"] if matched is None else matched,
            "missing_skills": ["Java"] if missing is None else missing,
            "reason": reason,
        }
    )


# The schema


def test_schema_lists_the_profile_skills_as_stored() -> None:
    props = SCHEMA["properties"]
    assert isinstance(props, dict)
    assert props["matched_skills"] == {
        "type": "array",
        "items": {"type": "string", "enum": list(SKILLS)},
        "maxItems": MAX_SKILLS,
    }
    assert props["missing_skills"] == {
        "type": "array",
        "items": {"type": "string", "maxLength": MAX_MISSING_CHARS},
        "maxItems": MAX_SKILLS,
    }
    assert props["fit"] == {"type": "string", "enum": ["strong", "partial", "weak"]}
    assert props["reason"] == {"type": "string", "maxLength": SCHEMA_REASON_CHARS}
    assert SCHEMA["required"] == ["fit", "matched_skills", "missing_skills", "reason"]


def test_schema_is_flat_without_descriptions() -> None:
    text = json.dumps(SCHEMA)
    assert "$defs" not in text
    assert "description" not in text
    assert "title" not in text


def test_schema_without_profile_skills_allows_only_an_empty_list() -> None:
    props = rating_schema([])["properties"]
    assert isinstance(props, dict)
    assert props["matched_skills"] == {
        "type": "array",
        "items": {"type": "string"},
        "maxItems": 0,
    }


def test_schema_enum_has_no_repeats() -> None:
    props = rating_schema(["SQL", "Python", "SQL"])["properties"]
    assert isinstance(props, dict)
    matched = props["matched_skills"]
    assert isinstance(matched, dict)
    assert matched["items"] == {"type": "string", "enum": ["SQL", "Python"]}


def test_the_worst_case_reply_fits_num_predict() -> None:
    worst: JsonObject = {
        "fit": "partial",
        "matched_skills": ["x" * STORED_BOUNDS.skill_chars] * MAX_SKILLS,
        "missing_skills": ["y" * MAX_MISSING_CHARS] * MAX_SKILLS,
        "reason": "z" * SCHEMA_REASON_CHARS,
    }
    pretty = json.dumps(worst, indent=2)
    assert len(pretty) == 630
    assert len(pretty) / 3 <= RATING_NUM_PREDICT  # 3 characters per token


# The prompts


def test_system_prompt_holds_schema_and_profile() -> None:
    assert json.dumps(SCHEMA, ensure_ascii=False, separators=(",", ":")) in SYSTEM
    assert "<profile>\nSkills: Python, TypeScript" in SYSTEM
    assert SYSTEM.endswith("</profile>")
    assert "Search" not in SYSTEM


def test_system_prompt_defines_the_fields() -> None:
    """A live run listed profile skills the ad does not ask for as missing."""
    assert "- matched_skills: at most 5 profile skills the ad asks for," in SYSTEM
    assert (
        "- missing_skills: at most 5 skills the ad requires that are not in the "
        "profile, written as in the ad; never list a profile skill.\n"
    ) in SYSTEM
    assert "- reason: one short sentence in English.\n" in SYSTEM


def test_rating_prompt_holds_only_the_job() -> None:
    prompt = rating_prompt(_item())
    assert prompt == (
        "Title: Backend-Entwickler\n"
        "Employer: " + _item().ad.details.employer + "\n"
        "City: Kiel\n"
        f"<ad>\n{DESCRIPTION}\n</ad>"
    )
    assert "Skills:" not in prompt


def test_rating_prompt_cuts_the_description() -> None:
    long = "a" * (RATE_DESCRIPTION_CHARS + 500)
    prompt = rating_prompt(_item(description=long))
    body = prompt.split("<ad>\n")[1].removesuffix("\n</ad>")
    assert body == "a" * (RATE_DESCRIPTION_CHARS - 1) + "…"
    exact = rating_prompt(_item(description="b" * RATE_DESCRIPTION_CHARS))
    assert "b" * RATE_DESCRIPTION_CHARS + "\n</ad>" in exact


def test_rating_prompt_without_city_and_description() -> None:
    item = _item(description=None)
    details = item.ad.details.model_copy(update={"locations": []})
    prompt = rating_prompt(Prescored(FetchedAd("R1", details), item.prescore))
    assert "City: not given\n<ad>\n\n</ad>" in prompt


async def test_the_city_is_the_searched_place() -> None:
    """In the prompt and in the rated job: the location that was searched."""
    item = _item()
    kiel = item.ad.details.locations[0]
    assert kiel.address is not None
    hamburg = kiel.model_copy(
        update={"address": kiel.address.model_copy(update={"city": "Hamburg"})}
    )
    details = item.ad.details.model_copy(update={"locations": [hamburg, kiel]})
    searched = Prescored(FetchedAd("R1", details, "Kiel"), item.prescore)
    unsearched = Prescored(FetchedAd("R1", details), item.prescore)
    assert "City: Kiel\n" in rating_prompt(searched)
    assert "City: Hamburg\n" in rating_prompt(unsearched)
    outcome = await rate_job(
        FakeModel([reply(_rating())]), SYSTEM, SCHEMA, searched, SKILLS
    )
    assert isinstance(outcome, Rated)
    assert outcome.job.city == "Kiel"


# The call


async def test_rate_job_sends_system_and_job_with_the_schema() -> None:
    model = FakeModel([reply(_rating()), reply(_rating(fit="weak"))])
    await rate_job(model, SYSTEM, SCHEMA, _item("R1"), SKILLS)
    await rate_job(model, SYSTEM, SCHEMA, _item("R2"), SKILLS)
    first, second = model.received
    assert first.messages[0] == SystemMessage(content=SYSTEM)
    assert first.messages[0] == second.messages[0]  # cached by Ollama
    assert first.messages[1] == UserMessage(content=rating_prompt(_item("R1")))
    assert len(first.messages) == 2
    assert first.tools == ()
    assert first.response_format == SCHEMA


async def test_rate_job_returns_the_checked_job_and_stats() -> None:
    model = FakeModel([reply(_rating(), prompt_tokens=1500)])
    outcome = await rate_job(model, SYSTEM, SCHEMA, _item(), SKILLS)
    assert isinstance(outcome, Rated)
    job = outcome.job
    assert (job.ref, job.title, job.city) == ("R1", "Backend-Entwickler", "Kiel")
    assert job.employer == _item().ad.details.employer
    assert job.prescore == Prescore(hits=("Python",), total=15)
    assert (job.fit, job.matched_skills, job.missing_skills) == (
        "partial",
        ("Python",),
        ("Java",),
    )
    assert (job.missing_dropped, job.rating_suspect) == (0, False)
    assert (job.reason, job.languages) == ("Python fits, Java is missing.", ())
    assert outcome.stats == CallStats(
        duration_s=10.0, prompt_tokens=1500, cached_prompt_tokens=750, output_tokens=20
    )


async def test_the_model_cannot_credit_the_ads_requirements_to_the_profile() -> None:
    content = _rating(
        fit="strong",
        matched=["Python", "Kubernetes", "Python"],
        missing=["Kubernetes", "Python", "Rust", "SQL", "java"],
        reason="x " * 80,
    )
    outcome = await rate_job(
        FakeModel([reply(content)]), SYSTEM, SCHEMA, _item(), SKILLS
    )
    assert isinstance(outcome, Rated)
    assert outcome.job.matched_skills == ("Python",)
    # Python and SQL are profile skills, Rust is not in the ad.
    assert outcome.job.missing_skills == ("Kubernetes", "java")
    assert outcome.job.missing_dropped == 3
    assert outcome.job.rating_suspect  # 3 of 5 contradict the checks
    assert len(outcome.job.reason) <= 100


async def test_profile_skills_listed_as_missing_make_the_rating_suspect() -> None:
    """The live-run pattern: the model lists the profile's own skills, which
    the ad does not ask for, as missing and calls the job weak."""
    content = _rating(
        fit="weak",
        matched=[],
        missing=["Python", "TypeScript", "Docker", "PostgreSQL", "FastAPI"],
        reason="Several profile technologies are not in the ad.",
    )
    outcome = await rate_job(
        FakeModel([reply(content)]), SYSTEM, SCHEMA, _item(), SKILLS
    )
    assert isinstance(outcome, Rated)
    job = outcome.job
    assert (job.fit, job.missing_skills, job.missing_dropped) == ("weak", (), 5)
    assert job.rating_suspect


async def test_repeats_alone_never_make_a_rating_suspect() -> None:
    content = _rating(missing=["Java", "java", "JAVA ", "Java", "Kubernetes"])
    outcome = await rate_job(
        FakeModel([reply(content)]), SYSTEM, SCHEMA, _item(), SKILLS
    )
    assert isinstance(outcome, Rated)
    assert outcome.job.missing_skills == ("Java", "Kubernetes")
    assert outcome.job.missing_dropped == 3  # stays as before: repeats count
    assert not outcome.job.rating_suspect


async def test_a_cut_off_reply_skips_the_job() -> None:
    outcome = await rate_job(
        FakeModel([cut_off_reply()]), SYSTEM, SCHEMA, _item(), SKILLS
    )
    assert outcome == Skipped(
        "R1",
        "cut off at the token limit",
        CallStats(
            duration_s=10.0,
            prompt_tokens=3500,
            cached_prompt_tokens=3000,
            output_tokens=512,
        ),
    )


async def test_an_invalid_reply_skips_the_job_without_its_text() -> None:
    model = FakeModel([reply('{"fit": "great SECRET", "reason": 1}')])
    outcome = await rate_job(model, SYSTEM, SCHEMA, _item(), SKILLS)
    assert isinstance(outcome, Skipped)
    assert outcome.reason.startswith("invalid reply: fit: ")
    assert "matched_skills: Field required" in outcome.reason
    assert "SECRET" not in outcome.reason
    assert outcome.stats.prompt_tokens == 100


async def test_ollama_errors_propagate() -> None:
    with pytest.raises(OllamaError):
        await rate_job(
            FakeModel([OllamaError("down")]), SYSTEM, SCHEMA, _item(), SKILLS
        )


# The checks


def test_matched_skills_keep_profile_skills_once() -> None:
    written = [
        "SQL",
        "Kubernetes",
        "python",
        "SQL",
        "Python",
        "REST",
        "Redis",
        "pandas",
    ]
    assert matched_skills(written, SKILLS) == (
        "SQL",
        "Python",
        "REST",
        "Redis",
        "pandas",
    )
    assert matched_skills(["Python"], []) == ()


def test_missing_skills_must_occur_in_the_ad() -> None:
    text = "Erfahrung mit Kubernetes, C++ und Projekt\N{EN DASH}Management. JavaScript."
    written = ["Kubernetes", "C++", "Projekt-Management", "Java", "Rust"]
    assert check_missing(written, text, []) == MissingCheck(
        ("Kubernetes", "C++", "Projekt-Management"), distinct=5, contradicted=2
    )


def test_missing_skills_are_cut_and_take_at_most_five_entries() -> None:
    text = "Kubernetesadministration, A, B, C, D, E, F"
    assert check_missing(["Kubernetesadministration"], text, []) == MissingCheck(
        (), distinct=1, contradicted=1
    )
    # Repeats and empty entries count for neither side.
    assert check_missing(["A", "B", "a", "C", "D", "E"], text, []) == MissingCheck(
        ("A", "B", "C", "D"), distinct=4, contradicted=0
    )
    assert check_missing([" ", "A "], text, []) == MissingCheck(
        ("A",), distinct=1, contradicted=0
    )


def test_missing_skills_drop_profile_skills_after_normalizing() -> None:
    text = "PostgreSQL, Docker und Kubernetes"
    written = ["postgresql", "DOCKER", "Kubernetes", "Docker"]
    assert check_missing(written, text, SKILLS) == MissingCheck(
        ("Kubernetes",), distinct=3, contradicted=2
    )


@pytest.mark.parametrize(
    ("distinct", "contradicted", "suspect"),
    [
        (0, 0, False),
        (1, 1, False),  # one contradiction is not enough
        (4, 2, False),  # exactly half
        (3, 2, True),
        (5, 3, True),
        (5, 5, True),
    ],
)
def test_is_suspect(distinct: int, contradicted: int, suspect: bool) -> None:
    assert is_suspect(MissingCheck((), distinct, contradicted)) is suspect


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("Short.", "Short."),
        ("a" * 100, "a" * 100),
        ("word " * 30, "word " * 19 + "word…"),
        ("a" * 150, "a" * 99 + "…"),
        ("x" * 95 + ", next words", "x" * 95 + "…"),
    ],
)
def test_cut_reason(reason: str, expected: str) -> None:
    assert cut_reason(reason) == expected
    assert len(cut_reason(reason)) <= 100
