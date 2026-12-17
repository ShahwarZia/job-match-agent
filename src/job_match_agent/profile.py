"""The job-search profile: made once from the CV, reviewed and edited by the
job seeker, and used by every match run instead of the CV.

Two shapes: ``ProfileDraft`` is what the model writes in the extraction call,
``Profile`` is the stored file. ``check_profile`` turns a draft into a profile
with facts from code: every entry taken from the CV must occur in the CV.
"""

import contextlib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from job_match_agent.llm.chat import ChatModel, JsonObject, SystemMessage, UserMessage
from job_match_agent.schema import compact_errors

PROFILE_VERSION: Literal[1] = 1
# A profile is longer than a report; DRAFT_BOUNDS are sized to fit this.
PROFILE_NUM_PREDICT = 1024
DEFAULT_RADIUS_KM = 25
DEFAULT_PROFILE_PATH = Path("data/profile.json")


@dataclass(frozen=True)
class Bounds:
    """Counts and lengths of a profile's entries."""

    search_terms: int
    search_term_chars: int
    city_chars: int
    skills: int
    skill_chars: int
    roles: int
    role_title_chars: int
    education: int
    education_chars: int
    languages: int
    language_chars: int
    level_chars: int


# What the model may write, sized so a full draft fits num_predict 1024: the
# worst case pretty-printed is 2,647 characters, about 880 tokens at 3
# characters per token (estimated, not measured).
DRAFT_BOUNDS = Bounds(
    search_terms=6,
    search_term_chars=40,
    city_chars=40,
    skills=25,
    skill_chars=24,
    roles=6,
    role_title_chars=50,
    education=3,
    education_chars=60,
    languages=4,
    language_chars=20,
    level_chars=30,
)
# What the stored file may hold, so hand edits stay bounded: at these limits
# the profile in a match prompt is at most about 4,500 characters (about
# 1,500 tokens), less than the 8,000-character CV it replaces.
STORED_BOUNDS = Bounds(
    search_terms=10,
    search_term_chars=60,
    city_chars=60,
    skills=40,
    skill_chars=40,
    roles=10,
    role_title_chars=80,
    education=5,
    education_chars=100,
    languages=6,
    language_chars=30,
    level_chars=40,
)
MIN_SEARCH_TERM_CHARS = 2  # as search_jobs' 'what'


class ProfileError(Exception):
    """The profile cannot be made, saved or loaded. Never contains CV text."""


# The stored profile. Unknown fields are an error: they are likely typos in a
# hand edit.


class _Stored(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


def _text(max_chars: int, min_chars: int = 1) -> StringConstraints:
    return StringConstraints(min_length=min_chars, max_length=max_chars)


_S = STORED_BOUNDS
SearchTerm = Annotated[str, _text(_S.search_term_chars, MIN_SEARCH_TERM_CHARS)]
Year = Annotated[int, Field(ge=1900, le=2100)]


class Role(_Stored):
    title: Annotated[str, _text(_S.role_title_chars)]
    start_year: Year | None
    end_year: Year | None  # None: ongoing

    @model_validator(mode="after")
    def _start_before_end(self) -> Self:
        if (
            self.start_year is not None
            and self.end_year is not None
            and self.start_year > self.end_year
        ):
            raise ValueError("start_year is after end_year")
        return self


class Language(_Stored):
    language: Annotated[str, _text(_S.language_chars)]
    level: Annotated[str, _text(_S.level_chars)] | None  # as written in the CV


class Profile(_Stored):
    version: Literal[1]
    search_terms: tuple[SearchTerm, ...] = Field(
        min_length=1, max_length=_S.search_terms
    )
    city: Annotated[str, _text(_S.city_chars)] | None
    radius_km: int = Field(ge=0, le=100)
    skills: tuple[Annotated[str, _text(_S.skill_chars)], ...] = Field(
        max_length=_S.skills
    )
    roles: tuple[Role, ...] = Field(max_length=_S.roles)
    education: tuple[Annotated[str, _text(_S.education_chars)], ...] = Field(
        max_length=_S.education
    )
    languages: tuple[Language, ...] = Field(max_length=_S.languages)


# The draft as the model writes it. No docstrings: Pydantic would put them
# into the schema the model reads. Bounds are checked in code.


class _Draft(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")


class DraftRole(_Draft):
    title: str
    start_year: int | None
    end_year: int | None


class DraftLanguage(_Draft):
    language: str
    level: str | None


class ProfileDraft(_Draft):
    search_terms: list[str]
    city: str | None
    skills: list[str]
    roles: list[DraftRole]
    education: list[str]
    languages: list[DraftLanguage]


class Dropped(BaseModel):
    """A draft entry left out of the profile, and why."""

    model_config = ConfigDict(frozen=True)

    field: str
    value: str | None  # None when printing it could quote the CV
    reason: str

    def line(self) -> str:
        if self.value is None:
            return f"dropped {self.field}: {self.reason}"
        return f'dropped {self.field} "{self.value}": {self.reason}'


# Extraction: the one model call that sees the CV.


def profile_schema(bounds: Bounds = DRAFT_BOUNDS) -> JsonObject:
    """The draft's JSON schema, flat and bounded, for ``format`` and the prompt.

    Built by hand like the report schema: Pydantic would put the nested role
    and language models into ``$defs``.
    """

    def text(max_chars: int) -> JsonObject:
        return {"type": "string", "maxLength": max_chars}

    def nullable(schema: JsonObject) -> JsonObject:
        return {"anyOf": [schema, {"type": "null"}]}

    def array(items: JsonObject, max_items: int) -> JsonObject:
        return {"type": "array", "items": items, "maxItems": max_items}

    def obj(properties: JsonObject) -> JsonObject:
        return {"type": "object", "properties": properties, "required": [*properties]}

    year = nullable({"type": "integer"})
    return obj(
        {
            "search_terms": array(text(bounds.search_term_chars), bounds.search_terms)
            | {"minItems": 1},
            "city": nullable(text(bounds.city_chars)),
            "skills": array(text(bounds.skill_chars), bounds.skills),
            "roles": array(
                obj(
                    {
                        "title": text(bounds.role_title_chars),
                        "start_year": year,
                        "end_year": year,
                    }
                ),
                bounds.roles,
            ),
            "education": array(text(bounds.education_chars), bounds.education),
            "languages": array(
                obj(
                    {
                        "language": text(bounds.language_chars),
                        "level": nullable(text(bounds.level_chars)),
                    }
                ),
                bounds.languages,
            ),
        }
    )


def extraction_system_prompt(cv_text: str) -> str:
    """The instructions and the CV: the only prompt that ever holds the CV."""
    return (
        "You turn a CV into a short profile for a job search on the job board "
        "of the German Bundesagentur für Arbeit.\n"
        "- Copy every value except search_terms word for word from the CV, in "
        "its spelling and language.\n"
        "- Leave out names, contact details, addresses, dates of birth, "
        "nationality and employer names.\n\n"
        f"The CV:\n<cv>\n{cv_text}\n</cv>"
    )


def extraction_prompt(schema: JsonObject, bounds: Bounds = DRAFT_BOUNDS) -> str:
    """The request for the profile, with the schema."""
    schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return (
        "Write the profile now. Reply only with JSON that follows this schema:\n"
        f"{schema_json}\n"
        f"- search_terms: up to {bounds.search_terms} job titles for the search, "
        "German titles first, then English titles that job ads in Germany also "
        "use. Job titles only: never employer, project or product names.\n"
        "- city: the city the job seeker lives in or wants to work in, as in the "
        "CV; null if the CV names none.\n"
        f"- skills: up to {bounds.skills} skills, technologies and methods, as "
        "in the CV.\n"
        f"- roles: up to {bounds.roles} employments, each with its job title "
        "exactly as written in the CV, in the CV's language, without the "
        "employer; start_year and end_year are the years of that employment, as "
        "four-digit years; end_year null if it is ongoing. Projects within a job "
        "are not roles.\n"
        f"- education: up to {bounds.education} degrees, as in the CV: every "
        "degree in the CV, not only the highest.\n"
        f"- languages: up to {bounds.languages} spoken languages: every language "
        "in the CV, including the mother tongue. The language name exactly as "
        "written in the CV, in the CV's language, and the level the CV gives for "
        'that language, exactly as written (for example "mother tongue"); level '
        "null if the CV gives none.\n"
        "Only search_terms are translated. Every other value stays exactly as "
        "written in the CV, in the CV's language."
    )


class Extraction(BaseModel):
    """A checked profile, the dropped entries, and the call's stats. Never
    the reply text: it may quote the CV."""

    model_config = ConfigDict(frozen=True)

    profile: Profile
    dropped: tuple[Dropped, ...]
    duration_s: float
    prompt_tokens: int
    output_tokens: int


async def extract_profile(model: ChatModel, cv_text: str) -> Extraction:
    """One call without tools, constrained to ``profile_schema``; then the
    fact check. Give ``model`` ``PROFILE_NUM_PREDICT``.

    A cut-off reply raises ``ReplyCutOffError``; a reply that is not valid
    JSON for the schema, or leaves no search term, raises ``ProfileError``.
    Neither message contains the reply.
    """
    schema = profile_schema()
    messages = (
        SystemMessage(content=extraction_system_prompt(cv_text)),
        UserMessage(content=extraction_prompt(schema)),
    )
    result = await model.chat(messages, (), schema)
    try:
        draft = ProfileDraft.model_validate_json(result.message.content)
    except ValidationError as exc:
        raise ProfileError(
            f"The model's profile is not valid: {compact_errors(exc)}"
        ) from None
    profile, dropped = check_profile(draft, cv_text)
    return Extraction(
        profile=profile,
        dropped=dropped,
        duration_s=result.duration_s,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
    )


# The check


_DASHES = (
    "\N{HYPHEN}\N{NON-BREAKING HYPHEN}\N{FIGURE DASH}"
    "\N{EN DASH}\N{EM DASH}\N{MINUS SIGN}"
)
_SINGLE_QUOTES = (
    "\N{LEFT SINGLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}"
    "\N{SINGLE LOW-9 QUOTATION MARK}\N{SINGLE HIGH-REVERSED-9 QUOTATION MARK}"
    "\N{SINGLE LEFT-POINTING ANGLE QUOTATION MARK}"
    "\N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK}"
)
_DOUBLE_QUOTES = (
    "\N{LEFT DOUBLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}"
    "\N{DOUBLE LOW-9 QUOTATION MARK}\N{DOUBLE HIGH-REVERSED-9 QUOTATION MARK}"
    "\N{LEFT-POINTING DOUBLE ANGLE QUOTATION MARK}"
    "\N{RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK}"
)
_TYPOGRAPHY = str.maketrans(
    dict.fromkeys(_DASHES, "-")
    | dict.fromkeys(_SINGLE_QUOTES, "'")
    | dict.fromkeys(_DOUBLE_QUOTES, '"')
)
_YEAR = re.compile(r"(?<!\d)\d{4}(?!\d)")
_CONTACT_MARKS = ("@", "://", "www.")
# Company legal forms as whole words, on normalized text. Not "SE": it is
# also in "Java SE".
_LEGAL_FORM = re.compile(r"(?<!\w)(?:gmbh|ag|kg|e\. ?v\.|ltd|inc|llc)(?!\w)")


def normalize(text: str) -> str:
    """NFKC, dashes and quotes made plain, casefolded, all whitespace (line
    breaks included) collapsed to single spaces."""
    plain = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHY)
    return " ".join(plain.casefold().split())


class CvText:
    """The CV, prepared for the fact check."""

    def __init__(self, cv_text: str) -> None:
        self._text = normalize(cv_text)
        self.years = frozenset(int(year) for year in _YEAR.findall(cv_text))

    def contains(self, phrase: str) -> bool:
        """``phrase`` occurs as a whole phrase: no word character right before
        or after it. Unlike ``\\b``, this also works for "C++" or ".NET"."""
        pattern = rf"(?<!\w){re.escape(normalize(phrase))}(?!\w)"
        return re.search(pattern, self._text) is not None


@dataclass(frozen=True)
class _Part:
    """One string of a draft entry and its rules."""

    text: str
    max_chars: int
    from_cv: bool = True  # must occur in the CV
    min_chars: int = 1
    job_title: bool = False  # must not name a company


def check_profile(
    draft: ProfileDraft, cv_text: str, *, bounds: Bounds = DRAFT_BOUNDS
) -> tuple[Profile, tuple[Dropped, ...]]:
    """The profile from ``draft``, with every entry checked against the CV.

    Per entry, in order: contact details (any "@", "://" or "www."), a
    company legal form in a search term (GmbH, AG, KG, e.V., Ltd, Inc, LLC as
    whole words), length,
    occurrence in the CV (all fields but search_terms), the role's years
    (each must occur in the CV as a four-digit number; start not after end),
    repeats, and the count. Entries that fail are dropped and returned.
    Raises ``ProfileError`` if no search term is left.
    """
    cv = CvText(cv_text)
    dropped: list[Dropped] = []

    def keep_strings(
        field: str, items: Sequence[str], max_items: int, max_chars: int
    ) -> list[str]:
        return _keep(
            field,
            items,
            parts=lambda item: (_Part(item, max_chars),),
            label=lambda item: item,
            key=normalize,
            max_items=max_items,
            cv=cv,
            dropped=dropped,
        )

    search_terms = _keep(
        "search_terms",
        draft.search_terms,
        parts=lambda term: (
            _Part(
                term,
                bounds.search_term_chars,
                from_cv=False,
                min_chars=MIN_SEARCH_TERM_CHARS,
                job_title=True,
            ),
        ),
        label=lambda term: term,
        key=normalize,
        max_items=bounds.search_terms,
        cv=cv,
        dropped=dropped,
    )
    if not search_terms:
        raise ProfileError("The model's profile has no usable search term")
    cities = keep_strings(
        "city", [] if draft.city is None else [draft.city], 1, bounds.city_chars
    )
    skills = keep_strings("skills", draft.skills, bounds.skills, bounds.skill_chars)
    roles = _keep(
        "roles",
        draft.roles,
        parts=lambda role: (_Part(role.title, bounds.role_title_chars),),
        label=lambda role: role.title,
        key=lambda role: (normalize(role.title), role.start_year, role.end_year),
        max_items=bounds.roles,
        cv=cv,
        dropped=dropped,
        year_problem=lambda role: _year_problem(role, cv),
    )
    education = keep_strings(
        "education", draft.education, bounds.education, bounds.education_chars
    )
    languages = _keep(
        "languages",
        draft.languages,
        parts=lambda entry: (
            _Part(entry.language, bounds.language_chars),
            *([] if entry.level is None else [_Part(entry.level, bounds.level_chars)]),
        ),
        label=lambda entry: (
            entry.language if entry.level is None else f"{entry.language} {entry.level}"
        ),
        key=lambda entry: normalize(entry.language),
        max_items=bounds.languages,
        cv=cv,
        dropped=dropped,
    )
    profile = Profile(
        version=PROFILE_VERSION,
        search_terms=tuple(search_terms),
        city=cities[0] if cities else None,
        radius_km=DEFAULT_RADIUS_KM,
        skills=tuple(skills),
        roles=tuple(
            Role(title=r.title, start_year=r.start_year, end_year=r.end_year)
            for r in roles
        ),
        education=tuple(education),
        languages=tuple(
            Language(language=entry.language, level=entry.level) for entry in languages
        ),
    )
    return profile, tuple(dropped)


def _no_year_problem(item: object) -> None:
    return None


def _keep[T](
    field: str,
    items: Sequence[T],
    *,
    parts: Callable[[T], Sequence[_Part]],
    label: Callable[[T], str],
    key: Callable[[T], Hashable],
    max_items: int,
    cv: CvText,
    dropped: list[Dropped],
    year_problem: Callable[[T], str | None] = _no_year_problem,
) -> list[T]:
    """The entries of one field that pass, in the draft's order.

    A dropped value is shown only when it failed the CV or year check: then
    it is the model's text, not the CV's. Contact details, over-long
    entries, repeats and entries past the count may quote the CV.
    """
    kept: list[T] = []
    seen: set[Hashable] = set()
    for item in items:
        hidden = _hidden_problem(parts(item))
        if hidden is not None:
            dropped.append(Dropped(field=field, value=None, reason=hidden))
            continue
        shown = (
            "not in the CV"
            if any(part.from_cv and not cv.contains(part.text) for part in parts(item))
            else year_problem(item)
        )
        if shown is not None:
            dropped.append(Dropped(field=field, value=label(item), reason=shown))
            continue
        if key(item) in seen:
            dropped.append(Dropped(field=field, value=None, reason="repeated"))
            continue
        if len(kept) == max_items:
            dropped.append(
                Dropped(field=field, value=None, reason=f"more than {max_items}")
            )
            continue
        seen.add(key(item))
        kept.append(item)
    return kept


def _hidden_problem(parts: Sequence[_Part]) -> str | None:
    """Problems whose entry is not printed, as it may quote the CV."""
    for part in parts:
        if any(mark in part.text.casefold() for mark in _CONTACT_MARKS):
            return "looks like contact details"
        if part.job_title and _LEGAL_FORM.search(normalize(part.text)):
            return "looks like an employer"
    for part in parts:
        if not part.text:
            return "empty"
        if len(part.text) < part.min_chars:
            return f"shorter than {part.min_chars} characters"
        if len(part.text) > part.max_chars:
            return f"longer than {part.max_chars} characters"
    return None


def _year_problem(role: DraftRole, cv: CvText) -> str | None:
    for year in (role.start_year, role.end_year):
        if year is not None and year not in cv.years:
            return f"year {year} not in the CV"
    if (
        role.start_year is not None
        and role.end_year is not None
        and role.start_year > role.end_year
    ):
        return "start_year after end_year"
    return None


# The profile in a match run


def profile_text(profile: Profile) -> str:
    """The profile's CV facts for the match prompt, one line per field;
    empty fields are left out. Search terms, city and radius are
    instructions, not facts, so ``system_prompt`` states them itself."""
    languages = (
        entry.language if entry.level is None else f"{entry.language} ({entry.level})"
        for entry in profile.languages
    )
    fields = (
        ("Skills", ", ".join(profile.skills)),
        ("Roles", "; ".join(f"{r.title} ({_years(r)})" for r in profile.roles)),
        ("Education", "; ".join(profile.education)),
        ("Languages", "; ".join(languages)),
    )
    return "\n".join(f"{name}: {value}" for name, value in fields if value)


def _years(role: Role) -> str:
    if role.start_year is None:
        return "ongoing" if role.end_year is None else f"until {role.end_year}"
    end = "today" if role.end_year is None else str(role.end_year)
    return f"{role.start_year} to {end}"


def default_request(profile: Profile) -> str | None:
    """The request when none is given: the search terms in the city. None
    without a city: then the request must name the place."""
    if profile.city is None:
        return None
    *first, last = profile.search_terms
    titles = f"{', '.join(first)} or {last}" if first else last
    return f"Find jobs as {titles} in {profile.city}."


# Storage


def check_can_save(path: Path, *, force: bool) -> None:
    """Raises ``ProfileError`` if saving to ``path`` would replace a profile
    without ``force``. The CLI calls it before the model call, too."""
    if not force and path.exists():
        raise ProfileError(
            f"{path}: a profile exists already and may hold your edits; "
            "use --force to replace it"
        )


def save_profile(profile: Profile, path: Path, *, force: bool = False) -> None:
    """Writes ``profile`` as indented UTF-8 JSON, creating missing folders.

    Without ``force`` an existing file is never replaced: it may hold edits.
    The JSON goes to a temporary file in the same folder first and replaces
    ``path`` with ``os.replace``, so a failed write (a full disk) leaves an
    existing profile as it was.
    """
    check_can_save(path, force=force)
    data = profile.model_dump_json(indent=2) + "\n"
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
        raise ProfileError(f"{path}: cannot write the file ({exc.strerror})") from None


def load_profile(path: Path) -> Profile:
    """The profile in ``path``. Errors name the path, the field and the
    problem, never the file's values."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise ProfileError(
            f"{path}: no profile yet; run job-match profile --cv FILE first"
        ) from None
    except OSError as exc:
        raise ProfileError(f"{path}: cannot read the file ({exc.strerror})") from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ProfileError(f"{path}: not UTF-8 text") from None
    try:
        return Profile.model_validate_json(text)
    except ValidationError as exc:
        raise ProfileError(f"{path}: {compact_errors(exc)}") from None
