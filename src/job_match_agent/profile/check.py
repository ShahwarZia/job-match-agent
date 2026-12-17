"""The fact check: every profile entry taken from the CV must occur in it.

``check_profile`` turns the model's draft into a ``Profile`` and lists the
entries it dropped.
"""

import re
import unicodedata
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

from job_match_agent.profile.model import (
    DEFAULT_RADIUS_KM,
    DRAFT_BOUNDS,
    MIN_SEARCH_TERM_CHARS,
    PROFILE_VERSION,
    Bounds,
    DraftRole,
    Dropped,
    Language,
    Profile,
    ProfileDraft,
    ProfileError,
    Role,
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
