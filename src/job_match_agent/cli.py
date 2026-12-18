"""``job-match profile`` and ``job-match match``.

``job-match profile --cv PATH [--out PATH] [--force] [--model NAME]`` reads
the CV, extracts a profile in one model call and saves it for review. That
call is the only one that sees the CV.

``job-match match [--profile PATH] [--model NAME] [--rate N]
[--hide-language-gaps] [--min-fit partial|strong] [--json] [REQUEST]``
searches with the profile (or turns REQUEST into searches), reads every ad
found and rates the best N, one model call each.

Trace lines go to stderr; the profile, or the counts line and the jobs, go
to stdout. ``output.py`` writes their text. The CV text is never printed.

Exit codes: 0 success, 1 runtime error (Ollama, the BA, the model's reply,
writing the profile), 2 usage error (arguments, CV file, profile file,
``OLLAMA_*`` settings).
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from jobsuche_client import JobsucheClient

from job_match_agent.cv import MAX_CV_CHARS, CvError, read_cv
from job_match_agent.llm.chat import ReplyCutOffError
from job_match_agent.llm.ollama import (
    DEFAULT_MODEL,
    ContextOverflowError,
    OllamaChat,
    OllamaError,
)
from job_match_agent.output import (
    format_event,
    format_extraction,
    format_json,
    format_profile,
    format_result,
)
from job_match_agent.pipeline.events import MatchEvent
from job_match_agent.pipeline.filters import MatchFilters, MinFit
from job_match_agent.pipeline.limits import (
    DEFAULT_MATCH_LIMITS,
    MAX_RATE,
    MatchLimits,
)
from job_match_agent.pipeline.rate import RATING_NUM_PREDICT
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
MODEL_HELP = f"Ollama model (default: OLLAMA_MODEL or {DEFAULT_MODEL})"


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
    hide_language_gaps: bool
    min_fit: MinFit | None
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
    match.add_argument(
        "--hide-language-gaps",
        action="store_true",
        help=(
            "before rating, hide ads that require a language level above your "
            "profile's; unclear and optional requirements stay"
        ),
    )
    match.add_argument(
        "--min-fit",
        choices=get_args(MinFit),
        help=(
            "after rating, hide jobs with a lower fit; a doubtful rating, "
            "marked '?', is never hidden"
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
        hide_language_gaps=namespace.hide_language_gaps,
        min_fit=namespace.min_fit,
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
    print(format_profile(extraction.profile))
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


async def _run(model: OllamaChat, profile: Profile, args: MatchArgs) -> int:
    async with model, _make_client() as client:
        result = await run_match(
            model,
            client,
            profile,
            args.request,
            limits=MatchLimits(rate=args.rate),
            filters=MatchFilters(
                hide_language_gaps=args.hide_language_gaps, min_fit=args.min_fit
            ),
            on_event=_print_event,
        )
    counts = result.counts
    if counts.ba_calls and counts.ba_errors == counts.ba_calls:
        _error("the BA job board did not answer any request; try again later")
        return EXIT_RUNTIME
    if args.json:
        print(format_json(result))
    else:
        print(format_result(result))
    return EXIT_OK


def _print_event(event: MatchEvent) -> None:
    print(format_event(event), file=sys.stderr, flush=True)


def _error(message: str) -> None:
    print(f"job-match: error: {message}", file=sys.stderr)
