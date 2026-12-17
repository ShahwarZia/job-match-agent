"""The job-search profile's data types.

Two shapes: ``ProfileDraft`` is what the model writes in the extraction call,
``Profile`` is the stored file. ``Bounds`` limit both.
"""

from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

PROFILE_VERSION: Literal[1] = 1
DEFAULT_RADIUS_KM = 25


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
