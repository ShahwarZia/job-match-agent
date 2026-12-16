"""``job-match --cv PATH [--model NAME] [--json] REQUEST``.

Event lines go to stderr as they happen; the report goes to stdout, as a
table or as JSON. The CV text is never printed.

Exit codes: 0 success, 1 runtime error (Ollama, the BA, the report),
2 usage error (arguments, CV file, ``OLLAMA_*`` settings).
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from jobsuche_client import JobsucheClient

from job_match_agent.agent import (
    AgentError,
    AgentEvent,
    ModelCallEvent,
    ReportItem,
    ReportSkippedEvent,
    StopEvent,
    ToolCallEvent,
    run_agent,
)
from job_match_agent.chat import ReplyCutOffError
from job_match_agent.ollama import ContextOverflowError, OllamaChat, OllamaError
from job_match_agent.tools import JobTools

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
CV_SUFFIXES = (".md", ".txt")
# PR 6 replaces the raw CV in the prompt with a compact profile.
MAX_CV_CHARS = 8000
BA_TIMEOUT_S = 15.0
NOTHING_RATED = "No job details were fetched, so no job was rated."


class CvError(Exception):
    """The CV file cannot be used. The message never contains CV text."""


@dataclass(frozen=True)
class Args:
    cv: Path
    model: str | None
    json: bool
    request: str


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``job-match``. Returns the exit code."""
    args = parse_args(argv)  # exits with 2 on argument errors
    try:
        cv_text = read_cv(args.cv)
        model = _make_model(args.model)
    except (CvError, ValueError) as exc:
        _error(str(exc))
        return EXIT_USAGE
    try:
        return asyncio.run(_run(model, cv_text, args))
    except ContextOverflowError as exc:
        _error(f"{exc}\nShorten the CV or raise OLLAMA_NUM_CTX.")
    except (OllamaError, ReplyCutOffError, AgentError) as exc:
        _error(str(exc))
    return EXIT_RUNTIME


def parse_args(argv: Sequence[str] | None) -> Args:
    parser = argparse.ArgumentParser(
        prog="job-match",
        description=(
            "Find jobs on the Bundesagentur für Arbeit job board that match "
            "a CV, with a local Ollama model."
        ),
    )
    parser.add_argument(
        "--cv",
        required=True,
        type=Path,
        help=f"CV as .md or .txt, at most {MAX_CV_CHARS:,} characters",
    )
    parser.add_argument(
        "--model", help="Ollama model (default: OLLAMA_MODEL or llama3.2:3b)"
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument(
        "request", help="what you are looking for, e.g. 'Python developer near Kiel'"
    )
    namespace = parser.parse_args(argv)
    if not namespace.request.strip():
        parser.error("REQUEST must not be empty")
    return Args(
        cv=namespace.cv,
        model=namespace.model,
        json=namespace.json,
        request=namespace.request,
    )


def read_cv(path: Path) -> str:
    """The CV text. Raises ``CvError`` with a message that names only the path."""
    if path.suffix.lower() not in CV_SUFFIXES:
        raise CvError(f"{path}: only .md and .txt CVs are supported for now")
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CvError(f"{path}: file not found") from None
    except UnicodeDecodeError:
        raise CvError(f"{path}: not UTF-8 text") from None
    except OSError as exc:
        raise CvError(f"{path}: cannot read the file ({exc.strerror})") from None
    if not text.strip():
        raise CvError(f"{path}: the CV is empty")
    if len(text) > MAX_CV_CHARS:
        raise CvError(
            f"{path}: the CV has {len(text):,} characters; "
            f"at most {MAX_CV_CHARS:,} are supported for now"
        )
    return text


def _make_model(name: str | None) -> OllamaChat:
    """Raises ``ValueError`` for invalid ``OLLAMA_*`` settings or an empty name."""
    return OllamaChat.from_env(model=name)


def _make_client() -> JobsucheClient:
    return JobsucheClient(timeout=BA_TIMEOUT_S)


async def _run(model: OllamaChat, cv_text: str, args: Args) -> int:
    async with model, _make_client() as client:
        tools = JobTools(client)
        result = await run_agent(
            model, tools, cv_text, args.request, on_event=_print_event
        )
    if tools.job_board_calls and tools.job_board_errors == tools.job_board_calls:
        _error("the BA job board did not answer any request; try again later")
        return EXIT_RUNTIME
    if args.json:
        print(result.model_dump_json(indent=2))
    elif result.report_skipped:
        # The search may have found jobs; none was rated without details.
        print(NOTHING_RATED)
    else:
        print(format_table(result.items))
    return EXIT_OK


def format_event(event: AgentEvent) -> str:
    """One line per event, for stderr."""
    prefix = f"[{event.elapsed_s:6.1f} s]"
    if isinstance(event, ModelCallEvent):
        calls = (
            "cut off at the token limit"
            if event.cut_off
            else ", ".join(event.tool_calls) or "no tool call"
        )
        return (
            f"{prefix} model call {event.step} ({event.purpose}): "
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
    if isinstance(event, StopEvent):
        return f"{prefix} gathering stopped: {event.reason}"
    if isinstance(event, ReportSkippedEvent):
        return f"{prefix} report skipped: no job details were fetched"
    dropped = ", ".join(event.refs_dropped) or "none"
    missing = ", ".join(event.refs_missing) or "none"
    return (
        f"{prefix} report: {event.items_kept} jobs kept, refs dropped: {dropped}, "
        f"refs missing: {missing}"
    )


def format_table(items: Sequence[ReportItem]) -> str:
    """Plain table: rank, fit, title, employer, city, reason."""
    if not items:
        return "No matching jobs found."
    rows = [("#", "fit", "title", "employer", "city", "reason")] + [
        (
            str(rank),
            item.fit,
            _clip(item.title, 45),
            _clip(item.employer, 25),
            item.city or "-",
            item.reason,
        )
        for rank, item in enumerate(items, start=1)
    ]
    # The last column (reason) is not padded.
    widths = [max(len(row[column]) for row in rows) for column in range(5)]
    lines = []
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths, strict=False)]
        lines.append("  ".join([*cells, row[5]]))
    return "\n".join(lines)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _print_event(event: AgentEvent) -> None:
    print(format_event(event), file=sys.stderr, flush=True)


def _error(message: str) -> None:
    print(f"job-match: error: {message}", file=sys.stderr)
