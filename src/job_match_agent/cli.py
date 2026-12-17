"""``job-match profile`` and ``job-match match``.

``job-match profile --cv PATH [--out PATH] [--force] [--model NAME]`` reads
the CV, extracts a profile in one model call and saves it for review. That
call is the only one that sees the CV.

``job-match match [--profile PATH] [--model NAME] [--rate N] [--json]
[REQUEST]`` searches with the profile (or turns REQUEST into searches),
reads every ad found and rates the best N, one model call each.

Trace lines go to stderr; the profile, or the counts line and the jobs, go
to stdout. The CV text is never printed.

Exit codes: 0 success, 1 runtime error (Ollama, the BA, the model's reply,
writing the profile), 2 usage error (arguments, CV file, profile file,
``OLLAMA_*`` settings).
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from jobsuche_client import JobsucheClient

from job_match_agent.agent.events import ModelCallEvent, ToolCallEvent
from job_match_agent.cv import MAX_CV_CHARS, CvError, read_cv
from job_match_agent.language.check import LanguageCheck
from job_match_agent.llm.chat import ReplyCutOffError
from job_match_agent.llm.ollama import ContextOverflowError, OllamaChat, OllamaError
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
from job_match_agent.pipeline.limits import (
    DEFAULT_MATCH_LIMITS,
    MAX_RATE,
    MatchLimits,
)
from job_match_agent.pipeline.rate import RATING_NUM_PREDICT, RatedJob
from job_match_agent.pipeline.run import run_match
from job_match_agent.profile.extract import (
    PROFILE_NUM_PREDICT,
    Extraction,
    extract_profile,
)
from job_match_agent.profile.model import Profile, ProfileError
from job_match_agent.profile.store import (
    DEFAULT_PROFILE_PATH,
    check_can_save,
    load_profile,
    save_profile,
)

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
BA_TIMEOUT_S = 15.0
DEFAULT_RATE = DEFAULT_MATCH_LIMITS.rate
NO_JOBS = "No jobs found."
NOTHING_READ = "No job ads could be read, so no job was rated."
NOTHING_RATED = "No job was rated."
UNCLEAR_SENTENCE_CHARS = 120  # an unclear requirement's ad sentence below the table
MODEL_HELP = "Ollama model (default: OLLAMA_MODEL or llama3.2:3b)"


@dataclass(frozen=True)
class ProfileArgs:
    cv: Path
    out: Path
    force: bool
    model: str | None


@dataclass(frozen=True)
class MatchArgs:
    profile: Path
    model: str | None
    json: bool
    rate: int
    request: str | None  # None: profile mode


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``job-match``. Returns the exit code."""
    args = parse_args(argv)  # exits with 2 on argument errors
    if isinstance(args, ProfileArgs):
        return _profile_command(args)
    return _match_command(args)


def parse_args(argv: Sequence[str] | None) -> ProfileArgs | MatchArgs:
    parser = argparse.ArgumentParser(
        prog="job-match",
        description=(
            "Find jobs on the Bundesagentur für Arbeit job board that match your "
            "profile, with a local Ollama model. Make the profile once with "
            "'job-match profile', review and edit it, then run 'job-match match'."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    profile = commands.add_parser(
        "profile",
        help="make a profile from your CV",
        description=(
            "Read the CV, extract a profile with the model and save it as JSON. "
            "Only this command sends the CV to the model."
        ),
    )
    profile.add_argument(
        "--cv",
        required=True,
        type=Path,
        help=(
            f"CV as .md, .txt, .pdf or .docx, at most {MAX_CV_CHARS:,} "
            "characters of text"
        ),
    )
    profile.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_PROFILE_PATH,
        help=f"where to save the profile (default: {DEFAULT_PROFILE_PATH})",
    )
    profile.add_argument(
        "--force",
        action="store_true",
        help="replace an existing profile, which may hold your edits",
    )
    profile.add_argument("--model", help=MODEL_HELP)
    match = commands.add_parser(
        "match",
        help="find jobs that match your profile",
        description="Search the job board with the profile and rate the jobs.",
    )
    match.add_argument(
        "--profile",
        type=Path,
        default=DEFAULT_PROFILE_PATH,
        help=f"profile from 'job-match profile' (default: {DEFAULT_PROFILE_PATH})",
    )
    match.add_argument("--model", help=MODEL_HELP)
    match.add_argument(
        "--rate",
        type=_rate_count,
        default=DEFAULT_RATE,
        metavar="N",
        help=(
            f"rate the best N jobs by pre-score, 1 to {MAX_RATE}, one model "
            f"call each (default: {DEFAULT_RATE})"
        ),
    )
    match.add_argument("--json", action="store_true", help="print JSON")
    match.add_argument(
        "request",
        nargs="?",
        help=(
            "what you are looking for, e.g. 'Python developer near Kiel'; the "
            "model turns it into searches (default: the profile's first search "
            "terms in its city, searched without a model call)"
        ),
    )
    namespace = parser.parse_args(argv)
    if namespace.command == "profile":
        return ProfileArgs(
            cv=namespace.cv,
            out=namespace.out,
            force=namespace.force,
            model=namespace.model,
        )
    if namespace.request is not None and not namespace.request.strip():
        match.error("REQUEST must not be empty")
    return MatchArgs(
        profile=namespace.profile,
        model=namespace.model,
        json=namespace.json,
        rate=namespace.rate,
        request=namespace.request,
    )


def _rate_count(text: str) -> int:
    try:
        count = int(text)
    except ValueError:
        count = 0
    if not 1 <= count <= MAX_RATE:
        raise argparse.ArgumentTypeError(
            f"must be a whole number from 1 to {MAX_RATE}, got {text!r}"
        )
    return count


def _profile_command(args: ProfileArgs) -> int:
    try:
        # Before the model call: a minute of CPU must not end in a refusal.
        check_can_save(args.out, force=args.force)
        cv_text = read_cv(args.cv)
        model = _make_model(args.model, PROFILE_NUM_PREDICT)
    except (ProfileError, CvError, ValueError) as exc:
        _error(str(exc))
        return EXIT_USAGE
    try:
        extraction = asyncio.run(_extract(model, cv_text))
        print(format_extraction(extraction), file=sys.stderr)
        save_profile(extraction.profile, args.out, force=args.force)
    except ContextOverflowError as exc:
        _error(f"{exc}\nShorten the CV or raise OLLAMA_NUM_CTX.")
        return EXIT_RUNTIME
    except (OllamaError, ReplyCutOffError, ProfileError) as exc:
        _error(str(exc))
        return EXIT_RUNTIME
    print(
        f"profile saved to {args.out}; review and edit it, then run job-match match",
        file=sys.stderr,
    )
    print(extraction.profile.model_dump_json(indent=2))
    return EXIT_OK


def _match_command(args: MatchArgs) -> int:
    try:
        profile = load_profile(args.profile)
        if args.request is None and profile.city is None:
            raise ProfileError(
                f"{args.profile}: the profile has no city; add one or give a REQUEST"
            )
        model = _make_model(args.model, RATING_NUM_PREDICT)
    except (ProfileError, ValueError) as exc:
        _error(str(exc))
        return EXIT_USAGE
    try:
        return asyncio.run(_run(model, profile, args))
    except ContextOverflowError as exc:
        _error(f"{exc}\nShorten the profile or raise OLLAMA_NUM_CTX.")
    except OllamaError as exc:
        _error(str(exc))
    return EXIT_RUNTIME


def _make_model(name: str | None, num_predict: int) -> OllamaChat:
    """Raises ``ValueError`` for invalid ``OLLAMA_*`` settings or an empty name."""
    return OllamaChat.from_env(model=name, num_predict=num_predict)


def _make_client() -> JobsucheClient:
    return JobsucheClient(timeout=BA_TIMEOUT_S)


async def _extract(model: OllamaChat, cv_text: str) -> Extraction:
    async with model:
        return await extract_profile(model, cv_text)


def format_extraction(extraction: Extraction) -> str:
    """The call's line and the dropped entries, for stderr."""
    call = (
        f"profile call: {extraction.duration_s:.1f} s, "
        f"{extraction.prompt_tokens} prompt tokens, "
        f"{extraction.output_tokens} output"
    )
    return "\n".join([call, *(entry.line() for entry in extraction.dropped)])


async def _run(model: OllamaChat, profile: Profile, args: MatchArgs) -> int:
    async with model, _make_client() as client:
        result = await run_match(
            model,
            client,
            profile,
            args.request,
            limits=MatchLimits(rate=args.rate),
            on_event=_print_event,
        )
    counts = result.counts
    if counts.ba_calls and counts.ba_errors == counts.ba_calls:
        _error("the BA job board did not answer any request; try again later")
        return EXIT_RUNTIME
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(format_result(result))
    return EXIT_OK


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


def _print_event(event: MatchEvent) -> None:
    print(format_event(event), file=sys.stderr, flush=True)


def _error(message: str) -> None:
    print(f"job-match: error: {message}", file=sys.stderr)
