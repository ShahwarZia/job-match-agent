"""Repairing an ad's layout before it is split into sentences.

Two kinds of ads break the sentence splitter:

- Hard-wrapped ads (refs starting 12288 are one source) break a sentence
  over several lines, so a level and its language end up in different
  sentences. ``join_wrapped_lines`` joins a line to the next one when the
  line is at least ``MIN_WRAPPED_CHARS`` long (a wrapped line fills its
  width; short lines are headings or list items without bullets), does not
  end with sentence punctuation, the next line is not blank, a bullet, a
  heading mark or a known section heading, and the line's last word or the
  next line's first word starts with a lowercase letter.
- Ads whose headings and items run together put a heading or the next item
  into the clause of a requirement, so an optional word there marks the
  requirement optional. ``split_glued`` starts a new line before a known
  section heading glued into running text ("… Deutschkenntnisse Von
  Vorteil, aber kein Muss:", "… (C1) Benefits …") and after an optional
  word that ends a phrase when a capitalized word follows directly ("…
  Dynamics, von Vorteil Gute Deutschkenntnisse").

Ad text is untrusted input: both steps are linear in it.
"""

import re

MIN_WRAPPED_CHARS = 40  # wrapped dev lines are 47 to 66 characters

HEADING_MARK = re.compile(r"#+\s*")
BULLET = re.compile(r"(?:[-*+•–—·▪◦●■►➢✓✔→>]|\d{1,2}[.)])\s+")
INLINE_BULLET = re.compile("[•▪◦●■►➢✓✔]")
_SENTENCE_ENDS = (".", "!", "?", ":", ";")
_CLOSERS = "\"')]}»«“”’"

# Section headings of BA ads, matched as whole phrases in any case but with
# a capital first letter. Several words each, or a word that is no
# requirement ("Benefits"), so a split in running text does no harm.
SECTION_HEADINGS = (
    "Benefits",
    "Ihre Benefits",
    "Deine Benefits",
    "Ihre Vorteile",
    "Deine Vorteile",
    "Unsere Vorteile",
    "Von Vorteil, aber kein Muss",
    "Was wir bieten",
    "Was wir Ihnen bieten",
    "Was wir dir bieten",
    "Das bieten wir",
    "Das bieten wir dir",
    "Das bieten wir Ihnen",
    "Wir bieten",
    "Wir bieten dir",
    "Wir bieten Ihnen",
    "Unser Angebot",
    "Das bringst du mit",
    "Das bringen Sie mit",
    "Was du mitbringst",
    "Was Sie mitbringen",
    "Ihr Profil",
    "Dein Profil",
    "Ihre Aufgaben",
    "Deine Aufgaben",
    "Das erwartet dich",
    "Das erwartet Sie",
    "Ihre Qualifikationen",
    "Deine Qualifikationen",
    "What we offer",
    "Your profile",
    "Your tasks",
)
_HEADINGS = frozenset(" ".join(h.casefold().split()) for h in SECTION_HEADINGS)
# Longest first, so "Wir bieten Ihnen" wins over "Wir bieten".
_GLUED_HEADING = re.compile(
    r"(?<=\s)(?:"
    + "|".join(
        r"\s+".join(map(re.escape, heading.split()))
        for heading in sorted(SECTION_HEADINGS, key=len, reverse=True)
    )
    + r")(?![^\W_])",
    re.IGNORECASE,
)
# Optional words that end a phrase ("Englisch von Vorteil"); "gerne" and
# "idealerweise" come before what they mark, so they never end one.
_OPTIONAL_END = re.compile(
    r"(?<![^\W_])(?:von\s+vorteil|wünschenswert|ein\s+plus|a\s+plus)\s+(?=[^\W\d_])",
    re.IGNORECASE,
)


def join_wrapped_lines(lines: list[str]) -> list[str]:
    """``lines`` with the lines that a hard wrap broke joined by a space."""
    joined: list[str] = []
    parts: list[str] = []  # the line being joined
    last = ""  # its last physical line, stripped
    for line in lines:
        stripped = line.strip()
        if parts and _is_wrapped(last, stripped):
            parts.append(stripped)
        else:
            if parts:
                joined.append(" ".join(parts))
            parts = [line]
        last = stripped
    if parts:
        joined.append(" ".join(parts))
    return joined


def _is_wrapped(line: str, following: str) -> bool:
    return (
        len(line) >= MIN_WRAPPED_CHARS
        and not line.startswith("#")
        and not line.rstrip(_CLOSERS).endswith(_SENTENCE_ENDS)
        and bool(following)
        and not HEADING_MARK.match(following)
        and not BULLET.match(following)
        and not INLINE_BULLET.match(following)
        and not is_section_heading(following)
        and (_starts_lower(line.split()[-1]) or _starts_lower(following))
    )


def _starts_lower(word: str) -> bool:
    """A wrap breaks a phrase at any word, mostly a lowercase one ("in",
    "und", "gute"); list items without bullets end on a noun and start with
    a capital, so they are never joined."""
    return word[0].islower()


def is_section_heading(line: str) -> bool:
    """True if ``line`` is a known section heading, with or without ":"."""
    return " ".join(line.rstrip(":").casefold().split()) in _HEADINGS


def split_glued(line: str) -> list[str]:
    """``line`` split before glued section headings and after optional
    words that end a phrase. A split needs a letter before it on its line,
    so a heading mark or bullet is never left alone."""
    starts = {
        match.start()
        for match in _GLUED_HEADING.finditer(line)
        if match.group()[0].isupper()
    } | {
        match.end()
        for match in _OPTIONAL_END.finditer(line)
        if match.group()[0].islower() and line[match.end()].isupper()
    }
    pieces: list[str] = []
    previous = 0
    for start in sorted(starts):
        if any(char.isalpha() for char in line[previous:start]):
            pieces.append(line[previous:start])
            previous = start
    pieces.append(line[previous:])
    return pieces
