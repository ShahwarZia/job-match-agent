"""Scoring: the parser's requirements against the labels, per sentence.

``score`` compares the parser's requirements with the labels.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal, NamedTuple

from evals.language.labels import Label, LabeledSentence, LabelFile
from job_match_agent.language.ad import Requirement, ad_requirements
from job_match_agent.language.names import LanguageName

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
    """Every sentence of ``labels`` with its scored requirements, read as a
    whole ad would be: a glued heading in a sentence is split off first."""
    return [
        (entry, score(entry.labels, ad_requirements(entry.sentence)))
        for entry in labels.sentences
    ]


def tally(measured: Iterable[tuple[LabeledSentence, list[Scored]]]) -> Counter[Outcome]:
    """How often each outcome occurs."""
    return Counter(s.outcome for _, scored in measured for s in scored)
