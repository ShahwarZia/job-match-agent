"""The labeled language dataset: its file format, loading and counts.

Two files, ``dev.json`` and ``holdout.json`` in this folder, hold real ad
sentences that name a language. Each sentence carries labels: the
requirements a careful reader takes from it. The patterns are built on dev;
holdout is measured once at the end, so its number is the honest one.
"""

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.files import load_file
from job_match_agent.language.levels import LEVELS
from job_match_agent.language.names import LANGUAGES, LanguageName

# A plain alias, not a ``type`` statement, like the rating's Fit. One
# Literal, not Level | Literal["unclear"]: errors then name the field only.
LabelLevel = Literal["A1", "A2", "B1", "B2", "C1", "C2", "unclear"]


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
    return load_file(path, LabelFile)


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
