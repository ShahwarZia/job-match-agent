"""Collection: the label files as the script writes them, before labeling.

Collection keeps the sentences the broad match finds, drops personal data
and repeats, and splits by employer: one employer's template sentences never
end up in both files.
"""

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict

from job_match_agent.language.names import LanguageName, broad_languages
from job_match_agent.language.sentences import split_sentences

_CONTACT_MARKS = ("@", "http", "www.")
_PHONE_WORDS = re.compile(
    r"(?<![^\W\d_])(?:tel|telefon|phone|mobil|handy|fax)(?![^\W\d_])", re.IGNORECASE
)
# One character class, so finding the runs is linear in the text.
_PHONE_RUN = re.compile(r"[0-9+()/ \-]+")
MIN_PHONE_DIGITS = 7


class Ad(NamedTuple):
    ref: str
    employer: str
    description: str


class PendingLabel(BaseModel):
    """A label from the broad match, for the labeler to fill in."""

    model_config = ConfigDict(frozen=True)

    language: LanguageName
    level: None = None
    optional: None = None


class PendingSentence(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    ref: str
    sentence: str
    labels: tuple[PendingLabel, ...]


class _PendingFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    collected: date
    queries: tuple[str, ...]
    sentences: tuple[PendingSentence, ...]


@dataclass(frozen=True)
class Collection:
    """The sentences for both files, and what happened to the others."""

    dev: tuple[PendingSentence, ...]
    holdout: tuple[PendingSentence, ...]
    ads: int
    sentences: int  # in all ads
    matched: int  # that name a language
    personal: int  # dropped: personal data
    repeats: int  # dropped: the same sentence was kept earlier


def has_personal_data(sentence: str) -> bool:
    """True for an email or web address, a phone number, or a word that
    introduces one (Tel, Telefon, Phone, Mobil, Handy, Fax)."""
    folded = sentence.casefold()
    if any(mark in folded for mark in _CONTACT_MARKS):
        return True
    if _PHONE_WORDS.search(sentence):
        return True
    return any(_is_phone(run.group()) for run in _PHONE_RUN.finditer(sentence))


def _is_phone(run: str) -> bool:
    """A phone number starts with "+" or "0" ("0431", "(0431)", "+49");
    a year range such as "2020 - 2023" does not."""
    digits = sum(char.isdigit() for char in run)
    return digits >= MIN_PHONE_DIGITS and run.lstrip(" (").startswith(("+", "0"))


def sentence_id(sentence: str) -> str:
    """A stable id: the start of the sentence's SHA-256."""
    return hashlib.sha256(sentence.encode("utf-8")).hexdigest()[:12]


def is_holdout(employer: str) -> bool:
    """About one employer in three, by a stable hash of its name: all of an
    employer's sentences go into the same file."""
    name = " ".join(unicodedata.normalize("NFKC", employer).casefold().split())
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8]) % 3 == 0


def collect(ads: Iterable[Ad]) -> Collection:
    """The sentences of ``ads`` that name a language, without personal data
    or repeats, split by employer, each with labels from the broad match."""
    dev: list[PendingSentence] = []
    holdout: list[PendingSentence] = []
    kept: set[str] = set()
    ad_count = sentences = matched = personal = repeats = 0
    for ad in ads:
        ad_count += 1
        target = holdout if is_holdout(ad.employer) else dev
        for sentence in split_sentences(ad.description):
            sentences += 1
            languages = broad_languages(sentence)
            if not languages:
                continue
            matched += 1
            if has_personal_data(sentence):
                personal += 1
                continue
            if sentence in kept:
                repeats += 1
                continue
            kept.add(sentence)
            target.append(
                PendingSentence(
                    id=sentence_id(sentence),
                    ref=ad.ref,
                    sentence=sentence,
                    labels=tuple(PendingLabel(language=name) for name in languages),
                )
            )
    return Collection(
        dev=tuple(dev),
        holdout=tuple(holdout),
        ads=ad_count,
        sentences=sentences,
        matched=matched,
        personal=personal,
        repeats=repeats,
    )


def collection_json(
    collected: date, queries: Sequence[str], sentences: Sequence[PendingSentence]
) -> str:
    """One file's JSON: UTF-8 text indented by 2, umlauts kept, with a final
    newline; level and optional are null for the labeler."""
    pending = _PendingFile(
        collected=collected, queries=tuple(queries), sentences=tuple(sentences)
    )
    return pending.model_dump_json(indent=2) + "\n"
