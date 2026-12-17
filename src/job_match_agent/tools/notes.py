"""Notes for tool calls that bring no new data: repeats and the next steps.

Keep these texts short: they cost prompt tokens in every later call.
"""


def repeat_search_note(next_steps: str) -> str:
    """The note for a search whose results were returned earlier."""
    return (
        "Note: the results of this search were already returned earlier "
        f"in this conversation. {next_steps}"
    )


def search_next_steps(*, searches: int, max_searches: int) -> str:
    """The calls still possible with only ``search_jobs``."""
    if searches < max_searches:
        return "Next: search with other words, or reply without a tool call."
    return "No more searches are possible in this run, so reply without a tool call."
