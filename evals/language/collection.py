"""Collection: the label files as the script writes them, before labeling.

Collection keeps the sentences the broad match finds, drops personal data
and repeats, and splits by employer: one employer's template sentences never
end up in both files. A new holdout alone (``collect_holdout``) takes only
ads that share no ref, employer or sentence with dev.
"""

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

from jobsuche_client import JobsucheError
from pydantic import BaseModel, ConfigDict

from evals.language.labels import LabelFile
from job_match_agent.board import JobBoard
from job_match_agent.language.names import LanguageName, broad_languages
from job_match_agent.language.sentences import split_sentences
from job_match_agent.pipeline.fetch import NOT_FOUND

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


def plain(text: str) -> str:
    """``text`` NFKC-normalized, casefolded, whitespace collapsed: how
    employers and sentences are compared."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def is_holdout(employer: str) -> bool:
    """About one employer in three, by a stable hash of its name: all of an
    employer's sentences go into the same file."""
    digest = hashlib.sha256(plain(employer).encode("utf-8")).digest()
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


# A new holdout, collected after the old one became part of dev: sentences
# from ads that share no ref, employer or sentence with dev.


@dataclass(frozen=True)
class EmployerLookup:
    """The employers of dev's refs, looked up at the BA."""

    employers: frozenset[str]  # as ``plain`` gives them
    refs: int  # distinct refs looked up
    gone: int  # the BA no longer has the ad: its employer stays unknown
    failed: int  # other BA failures: unknown too


async def lookup_employers(board: JobBoard, refs: Iterable[str]) -> EmployerLookup:
    """The employers of ``refs``, one details call per distinct ref."""
    employers: set[str] = set()
    distinct = list(dict.fromkeys(refs))
    gone = failed = 0
    for ref in distinct:
        try:
            details = await board.details(ref)
        except JobsucheError as exc:
            if exc.status_code == NOT_FOUND:
                gone += 1
            else:
                failed += 1
            continue
        employers.add(plain(details.employer))
    return EmployerLookup(frozenset(employers), len(distinct), gone, failed)


class HoldoutCollector:
    """Collects up to ``target`` sentences that name a language, from ads
    with no ref, employer or sentence of ``dev``, without personal data or
    repeats."""

    def __init__(self, dev: LabelFile, employers: frozenset[str], target: int) -> None:
        entries = dev.sentences
        self._dev_refs = frozenset(entry.ref for entry in entries)
        self._dev_sentences = frozenset(plain(entry.sentence) for entry in entries)
        self._employers = employers
        self._kept: set[str] = set()
        self.target = target
        self.sentences: list[PendingSentence] = []
        self.ads = 0  # ads used
        self.dev_employer = 0  # ads skipped: an employer of dev
        self.matched = 0  # sentences that name a language
        self.personal = 0  # dropped: personal data
        self.in_dev = 0  # dropped: the sentence is in dev
        self.repeats = 0  # dropped: kept earlier

    @property
    def done(self) -> bool:
        return len(self.sentences) >= self.target

    def is_dev_ref(self, ref: str) -> bool:
        return ref in self._dev_refs

    def add(self, ad: Ad) -> bool:
        """Take the sentences of ``ad`` until the target is reached. False
        if the ad was skipped for its employer."""
        if plain(ad.employer) in self._employers:
            self.dev_employer += 1
            return False
        self.ads += 1
        for sentence in split_sentences(ad.description):
            if self.done:
                break
            languages = broad_languages(sentence)
            if not languages:
                continue
            self.matched += 1
            key = plain(sentence)
            if has_personal_data(sentence):
                self.personal += 1
            elif key in self._dev_sentences:
                self.in_dev += 1
            elif key in self._kept:
                self.repeats += 1
            else:
                self._kept.add(key)
                self.sentences.append(
                    PendingSentence(
                        id=sentence_id(sentence),
                        ref=ad.ref,
                        sentence=sentence,
                        labels=tuple(PendingLabel(language=n) for n in languages),
                    )
                )
        return True


@dataclass(frozen=True)
class HoldoutRun:
    read: int  # details calls that answered
    failed: int  # BA calls that failed


async def collect_holdout(
    board: JobBoard,
    queries: Sequence[str],
    collector: HoldoutCollector,
    *,
    per_query: int,
    max_ads: int,
    search_size: int,
) -> HoldoutRun:
    """Search each query Germany-wide and read its ads until the collector
    is done, ``max_ads`` ads were read or the queries run out. At most
    ``per_query`` used ads per query; a dev ref costs no details call."""
    used: set[str] = set()
    read = failed = 0
    for query in queries:
        if collector.done or read >= max_ads:
            break
        try:
            result = await board.search(query, size=search_size)
        except JobsucheError:
            failed += 1
            continue
        taken = 0
        for job in result.jobs[:search_size]:
            if collector.done or read >= max_ads or taken >= per_query:
                break
            ref = job.reference_number
            if ref in used or collector.is_dev_ref(ref):
                continue
            used.add(ref)
            try:
                details = await board.details(ref)
            except JobsucheError:
                failed += 1
                continue
            read += 1
            if details.description and details.description.strip():
                ad = Ad(ref, details.employer, details.description)
                taken += collector.add(ad)
    return HoldoutRun(read, failed)


def collection_json(
    collected: date, queries: Sequence[str], sentences: Sequence[PendingSentence]
) -> str:
    """One file's JSON: UTF-8 text indented by 2, umlauts kept, with a final
    newline; level and optional are null for the labeler."""
    pending = _PendingFile(
        collected=collected, queries=tuple(queries), sentences=tuple(sentences)
    )
    return pending.model_dump_json(indent=2) + "\n"
