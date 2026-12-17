"""Which levels bind to a language group, read from the tokens around it.

A level binds to a language group only when it stands directly before it
("Sehr gute│Deutschkenntnisse"), across a fixed bridge ("Gute
Kommunikationsfähigkeiten in│Deutsch", "Fluent in oral and written│English")
or directly after it, read while the words fit a fixed grammar: fillers,
qualifiers, codes, wordings and a bracket ("Deutsch mindestens auf dem
Niveau C1", "Deutschkenntnisse in Wort und Schrift (C1)"). Reading stops at
the first word outside it, so a heading glued onto a requirement is never
read for its level. A level that stands directly before a language belongs
to that language, not to the one before it.
"""

from collections.abc import Sequence
from typing import NamedTuple

from job_match_agent.language.levels import Level
from job_match_agent.language.mentions import MAX_RANGE, is_range
from job_match_agent.language.tokens import Token

MAX_AFTER = 24  # tokens read after a group
MAX_BRACKET = 16  # tokens read inside a bracket after a group
MAX_MODES = 4  # "schriftliche und mündliche": mode words before a language


class _Found(NamedTuple):
    level: Level
    code: bool
    optional: bool


def _before(tokens: list[Token], index: int) -> tuple[_Found, ...]:
    """The levels that end directly before ``tokens[index]``, across at most
    one bridge: [mode words] [skill noun] [in|of] [the|der] [mode words]."""
    position = index - 1
    if position >= 0 and tokens[position].text == "-":
        position -= 1  # "C1-Deutschkenntnisse"
    position = _skip_modes(tokens, position)
    bridge = position
    for _ in range(2):  # "of the", "in der"
        if position >= 0 and tokens[position].kind == "prep":
            position -= 1
    if position >= 0 and tokens[position].kind == "skill":
        position -= 1
    if position != bridge:  # mode words before the bridge too
        position = _skip_modes(tokens, position)
    return _found(_levels_ending_at(tokens, position))


def _skip_modes(tokens: list[Token], position: int) -> int:
    """Back over "schriftliche und mündliche", "oral and written"; a filler
    such as "written and spoken" is one token."""
    for _ in range(MAX_MODES):
        if position < 0 or tokens[position].kind not in ("mode", "filler"):
            break
        position -= 1
        joined = position >= 0 and (
            tokens[position].kind == "and" or tokens[position].text == ","
        )
        if joined and position >= 1 and tokens[position - 1].kind == "mode":
            position -= 1
    return position


def _levels_ending_at(tokens: list[Token], end: int) -> tuple[Token, ...]:
    """The level range that ends at ``end``: "gute bis sehr gute", "B2/C1"."""
    if end < 0 or tokens[end].kind != "level":
        return ()
    start = end
    for _ in range(MAX_RANGE - 1):
        if not (
            start >= 2
            and is_range(tokens[start - 1])
            and tokens[start - 2].kind == "level"
        ):
            break
        start -= 2
    return tuple(tokens[start : end + 1 : 2])


def _after(
    tokens: list[Token], start: int, starts: set[int]
) -> tuple[tuple[_Found, ...], set[int]]:
    """The levels read after a group, and the optional words they used."""
    found: list[_Found] = []
    used: set[int] = set()
    marker: int | None = None  # an optional word waiting for its level
    position = start
    end = min(len(tokens), start + MAX_AFTER)
    for _ in range(MAX_AFTER):
        if position >= end:
            break
        token = tokens[position]
        if token.kind == "level" and token.level is not None:
            if position + 1 in starts:
                break  # "Deutsch gute Englischkenntnisse": it belongs to the next
            found.append(_Found(token.level, token.code, marker is not None))
            if marker is not None:
                used.add(marker)
                marker = None
        elif (
            token.kind == "marker"
            and marker is None
            and _level_follows(tokens, position + 1, end)
        ):
            marker = position
        elif token.text == "(":
            closed = _bracket(tokens, position, found, used)
            if closed is None:
                break
            position = closed
            continue
        elif token.text == "," and _text_kind(tokens, position + 1) in (
            "marker",
            "qualifier",
        ):
            pass  # ", idealerweise C1"
        elif not (
            token.kind in ("filler", "qualifier") or token.text in ("+", "/", ":")
        ) and not is_range(token):
            break
        position += 1
    return tuple(found), used


def _level_follows(tokens: list[Token], start: int, end: int) -> bool:
    """A level comes after ``start``, with only qualifiers between."""
    for position in range(start, end):
        if tokens[position].kind != "qualifier":
            return tokens[position].kind == "level"
    return False


def _bracket(
    tokens: list[Token], start: int, found: list[_Found], used: set[int]
) -> int | None:
    """Read the bracket at ``start``: every level counts, optional in the
    comma part that holds an optional word. Returns the token after ")", or
    None if the bracket does not close within MAX_BRACKET tokens."""
    inside: list[_Found] = []
    part: list[Token] = []
    marker: int | None = None
    for position in range(start + 1, min(len(tokens), start + 1 + MAX_BRACKET)):
        token = tokens[position]
        if token.text in (",", ")"):
            inside += _found(tuple(part), optional=marker is not None)
            if part and marker is not None:
                used.add(marker)
            part, marker = [], None
            if token.text == ")":
                found += inside
                return position + 1
        elif token.kind == "level":
            part.append(token)
        elif token.kind == "marker":
            marker = position
    return None


def _found(levels: Sequence[Token], *, optional: bool = False) -> tuple[_Found, ...]:
    return tuple(
        _Found(token.level, token.code, optional)
        for token in levels
        if token.level is not None
    )


def _text_kind(tokens: list[Token], index: int) -> str:
    return tokens[index].kind if index < len(tokens) else ""
