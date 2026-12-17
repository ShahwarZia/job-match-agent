"""Splitting a job ad into sentences.

An ad's sentences are its lines, its bullets and its sentence ends. Markdown
headings, bullet marks and ``**`` emphasis are dropped, and whitespace is
collapsed. A period ends a sentence only after a word: not after an
abbreviation ("mind.", "bzw."), a single letter ("z. B.", "u. a."), a word
with an inner period ("z.B.", "B.Sc.") or a number of one or two digits
("3. Lehrjahr"). Ad text is untrusted input, so every step is linear in it.
"""

import re
import unicodedata

from job_match_agent.language.layout import (
    BULLET,
    HEADING_MARK,
    INLINE_BULLET,
    join_wrapped_lines,
    split_glued,
)

# Casefolded, without the final period. Single letters and words with an
# inner period need no entry.
ABBREVIATIONS = frozenset(
    {
        "abs",
        "approx",
        "bspw",
        "bzgl",
        "bzw",
        "ca",
        "dipl",
        "dr",
        "etc",
        "evtl",
        "ggf",
        "ggfs",
        "incl",
        "ing",
        "inkl",
        "max",
        "min",
        "mind",
        "mio",
        "mrd",
        "nr",
        "prof",
        "sog",
        "std",
        "str",
        "tel",
        "tsd",
        "usw",
        "vgl",
        "vs",
        "zzgl",
    }
)

_EMPHASIS = re.compile(r"\*{2,}")
_CLOSERS = "\"')]}»«“”’"
_OPENERS = "\"'([{„«»‚“"


def split_sentences(text: str) -> list[str]:
    """The sentences of ``text``, in order, NFKC-normalized, each on one line
    with single spaces; empty ones are left out. Hard-wrapped lines are
    joined first, and glued headings split off (``layout.py``)."""
    sentences: list[str] = []
    lines = unicodedata.normalize("NFKC", text).splitlines()
    for line in join_wrapped_lines(lines):
        for part in split_glued(_EMPHASIS.sub("", line)):
            for piece in INLINE_BULLET.split(part):
                sentences.extend(_sentences_in(_without_marks(piece)))
    return sentences


def _without_marks(piece: str) -> str:
    """``piece`` without a leading heading mark or bullet."""
    piece = piece.strip()
    heading = HEADING_MARK.match(piece)
    if heading:
        piece = piece[heading.end() :]
    bullet = BULLET.match(piece)
    if bullet:
        piece = piece[bullet.end() :]
    return piece


def _sentences_in(piece: str) -> list[str]:
    sentences: list[str] = []
    current: list[str] = []
    for token in piece.split():
        current.append(token)
        if _ends_sentence(token):
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    return sentences


def _ends_sentence(token: str) -> bool:
    word = token.rstrip(_CLOSERS)
    if not word.endswith((".", "!", "?")):
        return False
    if not word.endswith("."):
        return True
    body = word.rstrip(".").lstrip(_OPENERS)
    return not (
        body.casefold() in ABBREVIATIONS
        or (len(body) == 1 and body.isalpha())
        or "." in body
        or (body.isdigit() and len(body) <= 2)
    )
