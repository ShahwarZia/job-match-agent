"""What the commands print: the profile call line, the match run's trace
lines, the counts line, the jobs and the JSON. Printing itself stays in
``cli.py``."""

import json
from collections.abc import Sequence

from job_match_agent.agent.events import ModelCallEvent, ToolCallEvent
from job_match_agent.language.check import LanguageCheck
from job_match_agent.pipeline.events import (
    Counts,
    FetchEvent,
    MatchEvent,
    MatchResult,
    PrescoreEvent,
    RatingEvent,
    RatingSkippedEvent,
    RatingStopEvent,
    SearchEvent,
)
from job_match_agent.pipeline.rate import RatedJob
from job_match_agent.profile.extract import Extraction

NO_JOBS = "No jobs found."
NOTHING_READ = "No job ads could be read, so no job was rated."
NOTHING_RATED = "No job was rated."
UNCLEAR_SENTENCE_CHARS = 120  # an unclear requirement's ad sentence below the table


def format_extraction(extraction: Extraction) -> str:
    """The call's line and the dropped entries, for stderr."""
    call = (
        f"profile call: {extraction.duration_s:.1f} s, "
        f"{extraction.prompt_tokens} prompt tokens, "
        f"{extraction.output_tokens} output"
    )
    return "\n".join([call, *(entry.line() for entry in extraction.dropped)])


def format_json(result: MatchResult) -> str:
    """The whole result, for ``--json``."""
    return result.model_dump_json(indent=2)


def format_result(result: MatchResult) -> str:
    """The counts line, then the table or why there is none."""
    counts = result.counts
    if not counts.found:
        body = NO_JOBS
    elif not counts.read:
        body = NOTHING_READ
    elif not result.jobs:
        body = NOTHING_RATED
    else:
        body = format_table(result.jobs)
    return f"{format_counts(counts)}\n\n{body}"


def format_counts(counts: Counts) -> str:
    """ "found 24, read 23 (1 failed), rated 5", with what fell short."""
    read_notes = []
    if counts.failed:
        read_notes.append(f"{counts.failed} failed")
    if counts.not_read:
        read_notes.append(f"{counts.not_read} not read, time budget")
    read = f"read {counts.read}" + (f" ({', '.join(read_notes)})" if read_notes else "")
    rated = f"rated {counts.rated}"
    if counts.rated != counts.to_rate:
        rated += f" of {counts.to_rate}"
    if counts.skipped:
        rated += f" ({counts.skipped} skipped)"
    if counts.rating_stop == "time_budget":
        rated += ", time budget"
    return f"found {counts.found}, {read}, {rated}"


def format_event(event: MatchEvent) -> str:
    """One line per event, for stderr."""
    prefix = f"[{event.elapsed_s:6.1f} s]"
    if isinstance(event, SearchEvent):
        what = json.dumps(event.what, ensure_ascii=False)
        place = f"in {event.where} ({event.radius_km} km)"
        found = "error" if event.error else f"{event.results} of {event.total}"
        return f"{prefix} search {what} {place}: {found}"
    if isinstance(event, FetchEvent):
        failed = f", failed: {', '.join(event.failed)}" if event.failed else ""
        not_read = (
            f", {event.not_read} not read (time budget)" if event.not_read else ""
        )
        return (
            f"{prefix} fetched {event.read} of {event.picked} ads "
            f"({event.found} found){failed}{not_read}"
        )
    if isinstance(event, PrescoreEvent):
        return (
            f"{prefix} pre-score: {event.with_hits} of {event.ads} ads name a "
            f"profile skill, best {event.best}/{event.skills}"
        )
    if isinstance(event, RatingEvent | RatingSkippedEvent):
        stats = event.stats
        call = (
            f"{prefix} rating {event.index}/{event.count} {event.ref}: "
            f"{stats.duration_s:.1f} s, {stats.prompt_tokens} prompt tokens "
            f"({stats.cached_prompt_tokens} cached), {stats.output_tokens} output"
        )
        if isinstance(event, RatingEvent):
            suspect = " (suspect)" if event.suspect else ""
            return f"{call} -> {event.fit}{suspect}"
        return f"{call} -> skipped: {event.reason}"
    if isinstance(event, RatingStopEvent):
        return (
            f"{prefix} rating stopped: time budget, {event.rated} of "
            f"{event.count} tried"
        )
    if isinstance(event, ModelCallEvent):
        calls = (
            "cut off at the token limit"
            if event.cut_off
            else ", ".join(event.tool_calls) or "no tool call"
        )
        return (
            f"{prefix} model call {event.step} (gather): "
            f"{event.duration_s:.1f} s, {event.prompt_tokens} prompt tokens "
            f"({event.cached_prompt_tokens} cached), {event.output_tokens} output "
            f"-> {calls}"
        )
    if isinstance(event, ToolCallEvent):
        arguments = json.dumps(event.arguments, ensure_ascii=False)
        status = "error" if event.error else "repeat" if event.repeat else "ok"
        return (
            f"{prefix}   {event.name} {arguments}: {status}, {event.result_chars} chars"
        )
    return f"{prefix} gathering stopped: {event.reason}"


def format_table(items: Sequence[RatedJob]) -> str:
    """Plain table: rank, fit ("weak?" when the rating is suspect), skills
    (pre-score as hits/profile skills), title, employer, city, languages,
    reason; then one line per unclear language requirement, with its ad
    sentence."""
    header = ("#", "fit", "skills", "title", "employer", "city", "languages", "reason")
    rows = [header] + [
        (
            str(rank),
            item.fit + ("?" if item.rating_suspect else ""),
            f"{item.prescore.score}/{item.prescore.total}",
            _clip(item.title, 45),
            _clip(item.employer, 25),
            item.city or "-",
            format_languages(item.languages),
            item.reason,
        )
        for rank, item in enumerate(items, start=1)
    ]
    # The last column (reason) is not padded.
    last = len(header) - 1
    widths = [max(len(row[column]) for row in rows) for column in range(last)]
    lines = []
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths, strict=False)]
        lines.append("  ".join([*cells, row[last]]))
    unclear = [
        f"row {rank}, {check.language}: {_clip(check.sentence, UNCLEAR_SENTENCE_CHARS)}"
        for rank, item in enumerate(items, start=1)
        for check in item.languages
        if check.verdict == "unclear"
    ]
    if unclear:
        lines += ["", *unclear]
    return "\n".join(lines)


def format_languages(checks: Sequence[LanguageCheck]) -> str:
    """ "German C1: gap (you B2); English B2 plus: ok", or "-" when the ad
    states no language requirement that was found."""
    return "; ".join(_language_cell(check) for check in checks) or "-"


def _language_cell(check: LanguageCheck) -> str:
    name: str = check.language
    if check.required_level is not None:
        name += f" {check.required_level}"
    if check.optional:
        name += " plus"
    if check.verdict == "gap":
        detail = f"you {check.your_level}" if check.in_profile else "not in profile"
        return f"{name}: gap ({detail})"
    if check.verdict == "unclear" and check.required_level is not None:
        return f"{name}: unclear (no level in profile)"
    return f"{name}: {check.verdict}"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
