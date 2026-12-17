"""The ad's language requirements against the job seeker's levels.

The job seeker's levels come from ``Profile.languages``, never from the CV.
A profile name in German or English maps to its language ("Deutsch" and
"German" are both German); its level text maps by the same rules as an ad:
the lowest code, else the wording, else unknown. A language listed twice
counts with its highest known level.

Verdicts: ok when your level is at least the required one, or when it is
C2; gap when the required level is known and yours is lower or the language
is not in the profile; unclear in every other case.
"""

from collections.abc import Sequence
from typing import Literal

from job_match_agent.base import _Frozen
from job_match_agent.language.ad import Requirement, ad_requirements
from job_match_agent.language.levels import Level, level_from_text, rank
from job_match_agent.language.names import LanguageName, language_from_name
from job_match_agent.profile.model import Language

# A plain alias, not a ``type`` statement, like the rating's Fit.
Verdict = Literal["ok", "gap", "unclear"]


class LanguageCheck(_Frozen):
    """One language requirement of an ad, compared with the profile."""

    language: LanguageName
    required_level: Level | None  # None: the ad states no clear level
    optional: bool
    in_profile: bool
    your_level: Level | None  # None: not in the profile, or no readable level
    verdict: Verdict
    sentence: str  # the ad sentence, cut to 300 characters


def profile_levels(languages: Sequence[Language]) -> dict[LanguageName, Level | None]:
    """The profile's languages with their highest known level (None if no
    entry has a readable level). Unknown language names are left out."""
    levels: dict[LanguageName, Level | None] = {}
    for entry in languages:
        name = language_from_name(entry.language)
        if name is None:
            continue
        level = level_from_text(entry.level) if entry.level else None
        current = levels.get(name)
        if current is None or (level is not None and rank(level) > rank(current)):
            levels[name] = level
    return levels


def verdict(required: Level | None, in_profile: bool, yours: Level | None) -> Verdict:
    """ok, gap or unclear, as the module docstring says."""
    if yours == "C2" or (
        required is not None and yours is not None and rank(yours) >= rank(required)
    ):
        return "ok"
    if required is not None and (not in_profile or yours is not None):
        return "gap"
    return "unclear"


def check_languages(
    languages: Sequence[Language], description: str | None
) -> tuple[LanguageCheck, ...]:
    """Each language requirement of ``description``, in ad order, with its
    verdict against ``languages``."""
    levels = profile_levels(languages)
    return tuple(_check(r, levels) for r in ad_requirements(description))


def _check(
    requirement: Requirement, levels: dict[LanguageName, Level | None]
) -> LanguageCheck:
    in_profile = requirement.language in levels
    yours = levels.get(requirement.language)
    return LanguageCheck(
        language=requirement.language,
        required_level=requirement.level,
        optional=requirement.optional,
        in_profile=in_profile,
        your_level=yours,
        verdict=verdict(requirement.level, in_profile, yours),
        sentence=requirement.sentence,
    )
