"""The labeled language dataset: its file format, loading, and collection.

Two files, ``tests/fixtures/language/dev.json`` and ``holdout.json``, hold
real ad sentences that name a language. Each sentence carries labels: the
requirements a careful reader takes from it. The patterns are built on dev;
holdout is measured once at the end, so its number is the honest one.
``score`` compares the parser's requirements with the labels.

Collection keeps the sentences the broad match finds, drops personal data
and repeats, and splits by employer: one employer's template sentences never
end up in both files.
"""

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from job_match_agent.language.ad import Requirement, sentence_requirements
from job_match_agent.language.levels import LEVELS
from job_match_agent.language.names import LANGUAGES, LanguageName, broad_languages
from job_match_agent.language.sentences import split_sentences
from job_match_agent.schema import compact_errors

# A plain alias, not a ``type`` statement, like the rating's Fit. One
# Literal, not Level | Literal["unclear"]: errors then name the field only.
LabelLevel = Literal["A1", "A2", "B1", "B2", "C1", "C2", "unclear"]

_CONTACT_MARKS = ("@", "http", "www.")
_PHONE_WORDS = re.compile(
    r"(?<![^\W\d_])(?:tel|telefon|phone|mobil|handy|fax)(?![^\W\d_])", re.IGNORECASE
)
# One character class, so finding the runs is linear in the text.
_PHONE_RUN = re.compile(r"[0-9+()/ \-]+")
MIN_PHONE_DIGITS = 7


class DatasetError(Exception):
    """A label file cannot be read. Never contains a sentence."""


# The labeled files. Strict: they are edited by hand, so a null, a string
# "true" or an unknown field is an error, not something to coerce or ignore.


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Label(_Strict):
    language: LanguageName
    level: LabelLevel
    optional: bool


class LabeledSentence(_Strict):
    id: str = Field(min_length=1)
    ref: str = Field(min_length=1)
    sentence: str = Field(min_length=1)
    labels: tuple[Label, ...]


class LabelFile(_Strict):
    collected: date
    queries: tuple[str, ...]
    sentences: tuple[LabeledSentence, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        counts = Counter(entry.id for entry in self.sentences)
        repeated = sorted(id_ for id_, count in counts.items() if count > 1)
        if repeated:
            raise ValueError(f"repeated ids: {', '.join(repeated)}")
        return self


def load_labels(path: Path) -> LabelFile:
    """The label file at ``path``. Errors name the path, the field and the
    problem, never a sentence."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DatasetError(f"{path}: cannot read the file ({exc.strerror})") from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise DatasetError(f"{path}: not UTF-8 text") from None
    try:
        return LabelFile.model_validate_json(text)
    except ValidationError as exc:
        raise DatasetError(f"{path}: {compact_errors(exc)}") from None


def describe(labels: LabelFile) -> list[str]:
    """Counts for ``check_labels.py``: sentences, labels, levels, languages.
    Never a sentence."""
    all_labels = [label for entry in labels.sentences for label in entry.labels]
    unlabeled = sum(1 for entry in labels.sentences if not entry.labels)
    optional = sum(1 for label in all_labels if label.optional)
    levels = Counter(label.level for label in all_labels)
    languages = Counter(label.language for label in all_labels)
    level_names: tuple[LabelLevel, ...] = (*LEVELS, "unclear")
    return [
        f"{len(labels.sentences)} sentences, {unlabeled} without a label",
        f"{len(all_labels)} labels, {optional} optional",
        "levels: " + ", ".join(f"{level} {levels[level]}" for level in level_names),
        "languages: "
        + (
            ", ".join(
                f"{forms.name} {languages[forms.name]}"
                for forms in LANGUAGES
                if languages[forms.name]
            )
            or "none"
        ),
    ]


# Scoring: the parser's requirements against the labels, per sentence.

Outcome = Literal["correct", "unclear", "missed", "wrong"]
OUTCOMES: tuple[Outcome, ...] = ("correct", "unclear", "missed", "wrong")


class Scored(NamedTuple):
    outcome: Outcome
    language: LanguageName
    label: Label | None  # None: found without a label
    found: Requirement | None  # None: labeled, not found


def score(labels: Sequence[Label], found: Sequence[Requirement]) -> list[Scored]:
    """Pair labels and found requirements per language, in sentence order.

    A pair is correct with the same level ("unclear" for None) and the same
    optional flag; unclear when found unclear where the label has a level;
    wrong otherwise. A label left over is missed; a requirement left over
    is unclear if it has no level, else wrong.
    """
    languages = dict.fromkeys(
        [label.language for label in labels] + [r.language for r in found]
    )
    scored: list[Scored] = []
    for language in languages:
        wanted = [label for label in labels if label.language == language]
        got = [r for r in found if r.language == language]
        for index in range(max(len(wanted), len(got))):
            label = wanted[index] if index < len(wanted) else None
            requirement = got[index] if index < len(got) else None
            scored.append(
                Scored(_outcome(label, requirement), language, label, requirement)
            )
    return scored


def _outcome(label: Label | None, found: Requirement | None) -> Outcome:
    if found is None:
        return "missed"
    if label is None:
        return "unclear" if found.level is None else "wrong"
    level = None if label.level == "unclear" else label.level
    if found.level == level and found.optional == label.optional:
        return "correct"
    if found.level is None and level is not None:
        return "unclear"
    return "wrong"


def measure(labels: LabelFile) -> list[tuple[LabeledSentence, list[Scored]]]:
    """Every sentence of ``labels`` with its scored requirements."""
    return [
        (entry, score(entry.labels, sentence_requirements(entry.sentence)))
        for entry in labels.sentences
    ]


def tally(measured: Iterable[tuple[LabeledSentence, list[Scored]]]) -> Counter[Outcome]:
    """How often each outcome occurs."""
    return Counter(s.outcome for _, scored in measured for s in scored)


# Collection: the files as the script writes them, before labeling.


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
