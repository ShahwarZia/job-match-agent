"""Notes for tool calls that bring no new data: repeats and the next steps.

Keep these texts short: they cost prompt tokens in every later call.
"""

from collections.abc import Iterable
from collections.abc import Set as AbstractSet

MAX_HINT_REFS = 5  # refs named in a next-steps hint; each costs prompt tokens


def repeat_search_note(next_steps: str) -> str:
    """The note for a search whose results were returned earlier."""
    return (
        "Note: the results of this search were already returned earlier "
        f"in this conversation. {next_steps}"
    )


def repeat_details_note(ref: str, next_steps: str) -> str:
    """The note for a ref whose details were returned earlier."""
    return (
        f"Note: the details of {ref} were already returned earlier "
        f"in this conversation. {next_steps}"
    )


def search_next_steps(*, searches: int, max_searches: int) -> str:
    """The calls still possible with only ``search_jobs``."""
    if searches < max_searches:
        return "Next: search with other words, or reply without a tool call."
    return "No more searches are possible in this run, so reply without a tool call."


def next_steps(
    *,
    seen: Iterable[str],
    requested: AbstractSet[str],
    detail_fetches: int,
    max_details: int,
    searches: int,
    max_searches: int,
) -> str:
    """The calls still possible, for a result that brings no new data.

    A new search is offered only while details can still be fetched: its
    refs would be useless otherwise.
    """
    details_left = detail_fetches < max_details
    refs = (
        [ref for ref in seen if ref not in requested][:MAX_HINT_REFS]
        if details_left
        else []
    )
    steps: list[str] = []
    listed = ""
    if refs:
        listed = f"Refs not fetched yet: {', '.join(refs)}. "
        steps.append("call get_job_details with one of them")
    if details_left and searches < max_searches:
        steps.append("search with other words")
    if not steps:
        return "Nothing more can be fetched in this run, so reply without a tool call."
    return (
        f"{listed}Next: {', '.join(steps)}, "
        "or reply without a tool call if you have enough."
    )
