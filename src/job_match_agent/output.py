"""What the commands print: the profile call line, the match run's trace
lines, the counts line, the jobs and the JSON. Printing itself stays in
``cli.py``.

Text from the BA or the model (titles, employers, cities, sentences,
reasons, skills, URLs, search words) goes through ``clean`` before it is
printed, so an ad cannot send escape sequences to the terminal. The JSON
keeps the original text: its encoder escapes C0, and ``escape_json`` escapes
DEL, C1 and the bidi controls, which JSON allows raw.
"""

import json
import unicodedata
from collections.abc import Sequence
from urllib.parse import urlsplit

from job_match_agent.agent.events import ModelCallEvent, ToolCallEvent
from job_match_agent.language.check import LanguageCheck
from job_match_agent.pipeline.events import (
    Counts,
    FetchEvent,
    LanguageFilterEvent,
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
from job_match_agent.profile.model import Profile

NO_JOBS = "No jobs found."
NOTHING_READ = "No job ads could be read, so no job was rated."
NOTHING_RATED = "No job was rated."
GONE = "this job ad no longer exists"  # a fetch the BA answered with 404
ALL_HIDDEN = "Every ad read has a language gap, so no job was rated."
UNCLEAR_SENTENCE_CHARS = 120  # an unclear requirement's ad sentence
APPLY_SCHEMES = ("http", "https")  # other external URLs are kept in JSON only

# Control characters (C0, DEL, C1 with the 8-bit CSI) and the bidi controls,
# which can reorder what the terminal shows. Tabs and line breaks become a
# space, so words stay apart; everything else is removed.
_BIDI_CONTROLS = (
    "\N{LEFT-TO-RIGHT EMBEDDING}\N{RIGHT-TO-LEFT EMBEDDING}"
    "\N{POP DIRECTIONAL FORMATTING}\N{LEFT-TO-RIGHT OVERRIDE}"
    "\N{RIGHT-TO-LEFT OVERRIDE}\N{LEFT-TO-RIGHT ISOLATE}"
    "\N{RIGHT-TO-LEFT ISOLATE}\N{FIRST STRONG ISOLATE}"
    "\N{POP DIRECTIONAL ISOLATE}"
)
_UNSAFE = {
    code: " " if chr(code).isspace() else None
    for code in range(0xA0)
    if unicodedata.category(chr(code)) == "Cc"
} | dict.fromkeys(map(ord, _BIDI_CONTROLS))


# In JSON text these characters can occur only inside strings, so writing
# them as \uXXXX escapes keeps the JSON valid and its values unchanged.
_JSON_ESCAPES = {
    code: f"\\u{code:04x}"
    for code in (*_UNSAFE, *map(ord, _BIDI_CONTROLS))
    if code >= 0x7F
}


def clean(text: str) -> str:
    """Text from the BA or the model, safe to print to a terminal."""
    return text.translate(_UNSAFE)


def escape_json(text: str) -> str:
    """JSON text with DEL, C1 and the bidi controls escaped, so printing it
    is as safe as printing cleaned text."""
    return text.translate(_JSON_ESCAPES)


def format_extraction(extraction: Extraction) -> str:
    """The call's line and the dropped entries, for stderr. A dropped entry
    can show the model's text, so each line is cleaned."""
    call = (
        f"profile call: {extraction.duration_s:.1f} s, "
        f"{extraction.prompt_tokens} prompt tokens, "
        f"{extraction.output_tokens} output"
    )
    return "\n".join([call, *(clean(entry.line()) for entry in extraction.dropped)])


def format_profile(profile: Profile) -> str:
    """The saved profile as JSON, for stdout."""
    return escape_json(profile.model_dump_json(indent=2))


def format_json(result: MatchResult) -> str:
    """The whole result, for ``--json``."""
    return escape_json(result.model_dump_json(indent=2))


def format_result(result: MatchResult) -> str:
    """The counts line, then the jobs or why there are none."""
    counts = result.counts
    if not counts.found:
        body = NO_JOBS
    elif not counts.read:
        body = NOTHING_READ
    elif counts.hidden_language == counts.read:
        body = ALL_HIDDEN
    elif not counts.rated:
        body = NOTHING_RATED
    elif not result.jobs:
        body = f"No rated job is at least {counts.min_fit}."
    else:
        body = format_jobs(result.jobs)
    return f"{format_counts(counts)}\n\n{body}"


def format_counts(counts: Counts) -> str:
    """ "found 24, read 23 (1 failed), rated 5", with what fell short and
    what was hidden."""
    read_notes = []
    if counts.failed:
        read_notes.append(f"{counts.failed} failed")
    if counts.not_read:
        read_notes.append(f"{counts.not_read} not read, time budget")
    read = f"read {counts.read}" + (f" ({', '.join(read_notes)})" if read_notes else "")
    if counts.hidden_language:
        read += f", {counts.hidden_language} hidden (language gap)"
    rated = f"rated {counts.rated}"
    if counts.rated != counts.to_rate:
        rated += f" of {counts.to_rate}"
    if counts.skipped:
        rated += f" ({counts.skipped} skipped)"
    if counts.rating_stop == "time_budget":
        rated += ", time budget"
    if counts.hidden_fit:
        rated += f", {counts.hidden_fit} hidden (fit below {counts.min_fit})"
    return f"found {counts.found}, {read}, {rated}"


def format_event(event: MatchEvent) -> str:
    """One line per event, for stderr. Search words come from the model in
    request mode and refs from the BA, so the whole line is cleaned."""
    return clean(_event_line(event))


def _event_line(event: MatchEvent) -> str:
    prefix = f"[{event.elapsed_s:6.1f} s]"
    if isinstance(event, SearchEvent):
        what = json.dumps(event.what, ensure_ascii=False)
        place = f"in {event.where} ({event.radius_km} km)"
        found = "error" if event.error else f"{event.results} of {event.total}"
        return f"{prefix} search {what} {place}: {found}"
    if isinstance(event, FetchEvent):
        refs = ", ".join(_failed_ref(ref, event.gone) for ref in event.failed)
        failed = f", failed: {refs}" if event.failed else ""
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
    if isinstance(event, LanguageFilterEvent):
        return (
            f"{prefix} language filter: {event.hidden} of {event.ads} ads hidden "
            "(language gap)"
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


def format_jobs(items: Sequence[RatedJob]) -> str:
    """One block per job, blocks apart by a blank line."""
    return "\n\n".join(
        format_job(rank, item) for rank, item in enumerate(items, start=1)
    )


def format_job(rank: int, item: RatedJob) -> str:
    """A job's block: rank, fit ("weak?" when the rating is suspect), the
    pre-score and the title; employer and city; matched and missing skills,
    languages (with the sentence of each unclear requirement) and the reason;
    the BA link and, for an http(s) URL, where to apply. Empty lines are left
    out; nothing is clipped but the sentences."""
    head = f"{rank}. "
    indent = " " * len(head)
    fit = item.fit + ("?" if item.rating_suspect else "")
    score = f"skills {item.prescore.score}/{item.prescore.total}"
    lines = [f"{head}{fit}  {score}  {clean(item.title)}"]
    place = ", ".join(clean(part) for part in (item.employer, item.city) if part)
    lines.append(indent + place)
    if item.matched_skills:
        lines.append(f"{indent}matched: {_joined(item.matched_skills)}")
    if item.missing_skills:
        lines.append(f"{indent}missing: {_joined(item.missing_skills)}")
    if item.languages:
        lines.append(f"{indent}languages: {format_languages(item.languages)}")
        lines += [
            f"{indent}  {check.language}: "
            + _clip(clean(check.sentence), UNCLEAR_SENTENCE_CHARS)
            for check in item.languages
            if check.verdict == "unclear"
        ]
    lines.append(f"{indent}reason: {clean(item.reason)}")
    lines.append(indent + clean(item.link))
    apply = _apply_url(item.external_url)
    if apply is not None:
        lines.append(f"{indent}apply: {apply}")
    return "\n".join(lines)


def _failed_ref(ref: str, gone: Sequence[str]) -> str:
    return f"{ref} ({GONE})" if ref in gone else ref


def _apply_url(url: str | None) -> str | None:
    """The cleaned URL if it is http or https, else None."""
    if not url:
        return None
    url = clean(url)
    try:
        scheme = urlsplit(url).scheme  # lowercased by urlsplit
    except ValueError:  # a broken URL from the ad, e.g. "http://[x"
        return None
    return url if scheme in APPLY_SCHEMES else None


def _joined(skills: Sequence[str]) -> str:
    return ", ".join(clean(skill) for skill in skills)


def format_languages(checks: Sequence[LanguageCheck]) -> str:
    """ "German C1: gap (you B2); English B2 plus: ok"."""
    return "; ".join(_language_cell(check) for check in checks)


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
