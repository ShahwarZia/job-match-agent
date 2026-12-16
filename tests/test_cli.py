import asyncio
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes import (
    FakeModel,
    cut_off_reply,
    details_call,
    reply,
    report_item,
    report_reply,
    search_call,
)
from jobsuche_client import JobsucheClient

from job_match_agent import cli
from job_match_agent.agent import (
    ModelCallEvent,
    ReportEvent,
    ReportItem,
    ReportSkippedEvent,
    StopEvent,
    ToolCallEvent,
)
from job_match_agent.chat import ChatResult, SystemMessage
from job_match_agent.ollama import ContextOverflowError, OllamaChat, OllamaError

# Any: raw, untyped fixture JSON (see load_fixture in conftest.py).
Loader = Callable[[str], dict[str, Any]]
Handler = Callable[[httpx.Request], httpx.Response]

SAMPLE_CV = Path(__file__).parent.parent / "samples" / "cv_sample.md"
CV_FIXTURES = Path(__file__).parent / "fixtures" / "cv"
# In the sample and in every CV fixture; never printed.
CV_LINES = ("Musterwerk Software GmbH", "alex.muster@example.org")
REQUEST = "Python developer near Kiel"
REF1 = "13645-283946-S"
ENV_VARS = ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_NUM_CTX", "OLLAMA_THINK")


class Patched:
    """The fake model and the model name ``main`` asked for."""

    def __init__(self) -> None:
        self.model: FakeModel | None = None
        self.model_name: str | None = "not called"


def ba_router(load_fixture: Loader) -> Handler:
    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pc/v6/jobs"):
            return httpx.Response(200, json=load_fixture("ba/search_v6_arbeit.json"))
        return httpx.Response(200, json=load_fixture("ba/details_v4.json"))

    return route


def patch(
    monkeypatch: pytest.MonkeyPatch,
    script: Sequence[ChatResult | Exception],
    ba: Handler,
) -> Patched:
    """Swap the CLI's model and BA client for a scripted model and a mock BA."""
    patched = Patched()

    def make_model(name: str | None) -> FakeModel:
        patched.model_name = name
        patched.model = FakeModel(script)
        return patched.model

    def make_client() -> JobsucheClient:
        return JobsucheClient(transport=httpx.MockTransport(ba), max_retries=0)

    monkeypatch.setattr(cli, "_make_model", make_model)
    monkeypatch.setattr(cli, "_make_client", make_client)
    return patched


def good_script() -> list[ChatResult | Exception]:
    return [
        reply("", search_call()),
        reply("", details_call(REF1)),
        reply("Done."),
        report_reply(report_item(REF1, reason="Python and FastAPI match.")),
    ]


def assert_no_cv_text(*outputs: str) -> None:
    for output in outputs:
        for line in CV_LINES:
            assert line not in output


# 1. Success


def test_prints_events_and_table(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    patched = patch(monkeypatch, good_script(), ba_router(load_fixture))

    assert cli.main(["--cv", str(SAMPLE_CV), REQUEST]) == 0

    out, err = capsys.readouterr()
    assert out.splitlines() == [
        "#  fit     title                                          employer  city  "
        "reason",
        "1  strong  Softwareentwickler / Test Engineer C++ und P…  Cs2 ITEC  Kiel  "
        "Python and FastAPI match.",
    ]
    events = err.splitlines()
    assert len(events) == 8
    assert "model call 1 (gather)" in events[0]
    assert 'search_jobs {"what": "Python", "where": "Kiel"}: ok' in events[1]
    assert f'get_job_details {{"ref": "{REF1}"}}: ok' in events[3]
    assert events[4].endswith("-> no tool call")
    assert "gathering stopped: model_done" in events[5]
    assert "model call 4 (report)" in events[6]
    assert events[7].endswith(
        "report: 1 jobs kept, refs dropped: none, refs missing: none"
    )
    assert_no_cv_text(out, err)
    assert patched.model_name is None
    assert patched.model is not None and patched.model.closed


def test_json_output(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    patch(monkeypatch, good_script(), ba_router(load_fixture))

    assert cli.main(["--cv", str(SAMPLE_CV), "--json", REQUEST]) == 0

    out, err = capsys.readouterr()
    result = json.loads(out)
    assert [item["ref"] for item in result["items"]] == [REF1]
    assert result["items"][0]["employer"] == "Cs2 ITEC"
    assert result["stop_reason"] == "model_done"
    assert result["report_skipped"] is False
    assert [event["kind"] for event in result["events"]][-2:] == [
        "model_call",
        "report",
    ]
    assert "report: 1 jobs kept" in err
    assert_no_cv_text(out, err)


@pytest.mark.parametrize("name", ["two_columns.pdf", "two_columns.docx"])
def test_pdf_and_docx_cvs(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    patched = patch(monkeypatch, good_script(), ba_router(load_fixture))

    assert cli.main(["--cv", str(CV_FIXTURES / name), REQUEST]) == 0
    out, err = capsys.readouterr()
    assert patched.model is not None
    system = patched.model.received[0].messages[0]
    assert isinstance(system, SystemMessage)
    assert "Musterstraße 12" in system.content
    assert "Software Developer, Musterwerk Software GmbH, Kiel" in system.content
    assert_no_cv_text(out, err)


def test_cut_off_gathering_still_reports(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call()),
        reply("", details_call(REF1)),
        cut_off_reply(),
        report_reply(report_item(REF1, reason="Python and FastAPI match.")),
    ]
    patch(monkeypatch, script, ba_router(load_fixture))

    assert cli.main(["--cv", str(SAMPLE_CV), REQUEST]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[1].startswith("1  strong  Softwareentwickler")
    events = err.splitlines()
    # The CLI runs on the real clock, so the duration is not checked here.
    assert "model call 3 (gather): " in events[4]
    assert events[4].endswith(
        "3500 prompt tokens (3000 cached), 512 output -> cut off at the token limit"
    )
    assert events[5].endswith("gathering stopped: cut_off")
    assert "model call 4 (report)" in events[6]


def test_model_option_is_passed_on(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    patched = patch(monkeypatch, good_script(), ba_router(load_fixture))

    assert cli.main(["--cv", str(SAMPLE_CV), "--model", "granite4.1:3b", REQUEST]) == 0
    assert patched.model_name == "granite4.1:3b"


def test_no_details_fetched(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = [reply("", search_call()), reply("Done.")]
    patch(monkeypatch, script, ba_router(load_fixture))

    assert cli.main(["--cv", str(SAMPLE_CV), REQUEST]) == 0
    out, err = capsys.readouterr()
    # The search found jobs, so stdout must not claim that none match.
    assert out == "No job details were fetched, so no job was rated.\n"
    assert err.splitlines()[-1].endswith("report skipped: no job details were fetched")


def test_report_kept_no_job(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = [
        reply("", search_call()),
        reply("", details_call(REF1)),
        reply("Done."),
        report_reply(report_item("99999-1-S")),
    ]
    patch(monkeypatch, script, ba_router(load_fixture))

    assert cli.main(["--cv", str(SAMPLE_CV), REQUEST]) == 0
    out, err = capsys.readouterr()
    assert out == "No matching jobs found.\n"
    assert err.splitlines()[-1].endswith(
        f"report: 0 jobs kept, refs dropped: 99999-1-S, refs missing: {REF1}"
    )


def test_one_failed_search_is_not_an_outage(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good = ba_router(load_fixture)
    searches: list[httpx.Request] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pc/v6/jobs"):
            searches.append(request)
            if len(searches) == 1:
                return httpx.Response(503)
        return good(request)

    script = [
        reply("", search_call()),
        reply("", search_call("Softwareentwickler")),
        reply("Done."),
    ]
    patch(monkeypatch, script, flaky)

    assert cli.main(["--cv", str(SAMPLE_CV), REQUEST]) == 0
    out, err = capsys.readouterr()
    assert "search_jobs" in err and ": error," in err
    assert out == "No job details were fetched, so no job was rated.\n"


# 2. Runtime errors: exit 1


def test_job_board_outage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = [
        reply("", search_call()),
        reply("", search_call("Softwareentwickler")),
        reply("Done."),
    ]
    patch(monkeypatch, script, lambda request: httpx.Response(503))

    assert cli.main(["--cv", str(SAMPLE_CV), REQUEST]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.endswith(
        "job-match: error: the BA job board did not answer any request; "
        "try again later\n"
    )


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (
            [OllamaError("Cannot connect to Ollama at http://127.0.0.1:11434")],
            "job-match: error: Cannot connect to Ollama at http://127.0.0.1:11434\n",
        ),
        (
            [ContextOverflowError("Prompt does not fit into num_ctx=8192")],
            "job-match: error: Prompt does not fit into num_ctx=8192\n"
            "Shorten the CV or raise OLLAMA_NUM_CTX.\n",
        ),
        (
            [
                reply("", search_call()),
                reply("", details_call(REF1)),
                reply("Done."),
                reply("no JSON here"),
            ],
            "job-match: error: The model's report is not valid: Invalid JSON",
        ),
        (
            [
                reply("", search_call()),
                reply("", details_call(REF1)),
                reply("Done."),
                cut_off_reply(),
            ],
            "job-match: error: Reply from llama3.2:3b was cut off at the token "
            "limit (done_reason 'length', num_predict=512, num_ctx=8192)\n",
        ),
    ],
)
def test_runtime_errors(
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    script: list[ChatResult | Exception],
    expected: str,
) -> None:
    patched = patch(monkeypatch, script, ba_router(load_fixture))

    assert cli.main(["--cv", str(SAMPLE_CV), REQUEST]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert expected in err
    assert_no_cv_text(err)
    assert patched.model is not None and patched.model.closed


# 3. Usage errors: exit 2


def test_missing_cv_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main([REQUEST])
    assert exc_info.value.code == 2
    assert "the following arguments are required: --cv" in capsys.readouterr().err


def test_help_names_the_cv_formats(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0
    # argparse wraps the help text; compare it with single spaces.
    help_text = " ".join(capsys.readouterr().out.split())
    assert "CV as .md, .txt, .pdf or .docx, at most 8,000 characters of text" in (
        help_text
    )


def test_empty_request(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--cv", str(SAMPLE_CV), "  "])
    assert exc_info.value.code == 2
    assert "REQUEST must not be empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "data", "problem"),
    [
        ("cv.doc", b"SECRET", "only .md, .txt, .pdf and .docx CVs are supported"),
        ("cv.txt", b"\xff\xfeSECRET", "not UTF-8 text"),
        (
            "cv.pdf",
            (CV_FIXTURES / "password.pdf").read_bytes(),
            "the PDF is password-protected; export it without a password",
        ),
    ],
)
def test_cv_errors_exit_with_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    data: bytes,
    problem: str,
) -> None:
    """The reader's own cases are in test_cv.py."""
    path = tmp_path / name
    path.write_bytes(data)

    assert cli.main(["--cv", str(path), REQUEST]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err == f"job-match: error: {path}: {problem}\n"


@pytest.mark.parametrize(
    ("argv", "env", "expected"),
    [
        (["--model", ""], {}, "model must not be empty"),
        ([], {"OLLAMA_THINK": "maybe"}, "OLLAMA_THINK must be 'true' or 'false'"),
        ([], {"OLLAMA_NUM_CTX": "8k"}, "OLLAMA_NUM_CTX must be an integer"),
    ],
)
def test_invalid_model_settings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    env: dict[str, str],
    expected: str,
) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert cli.main(["--cv", str(SAMPLE_CV), *argv, REQUEST]) == 2
    assert expected in capsys.readouterr().err


# 4. Pieces


def test_real_factories(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    model = cli._make_model("granite4.1:3b")
    client = cli._make_client()
    assert isinstance(model, OllamaChat)
    assert isinstance(client, JobsucheClient)

    async def close() -> None:
        await model.aclose()
        await client.aclose()

    asyncio.run(close())


def test_format_event_lines() -> None:
    model_call = ModelCallEvent(
        elapsed_s=12.34,
        step=2,
        purpose="gather",
        duration_s=10.0,
        prompt_tokens=1500,
        cached_prompt_tokens=1200,
        output_tokens=25,
        tool_calls=("get_job_details", "get_job_details"),
        cut_off=False,
    )
    report_call = model_call.model_copy(update={"purpose": "report", "tool_calls": ()})
    cut_off = ModelCallEvent(
        elapsed_s=60.0,
        step=4,
        purpose="gather",
        duration_s=60.0,
        prompt_tokens=3500,
        cached_prompt_tokens=3000,
        output_tokens=512,
        tool_calls=(),
        cut_off=True,
    )
    tool_call = ToolCallEvent(
        elapsed_s=12.5,
        step=2,
        name="get_job_details",
        arguments={"ref": REF1},
        error=True,
        repeat=False,
        result_chars=80,
    )
    repeat_call = tool_call.model_copy(
        update={"error": False, "repeat": True, "result_chars": 300}
    )
    assert cli.format_event(model_call) == (
        "[  12.3 s] model call 2 (gather): 10.0 s, 1500 prompt tokens "
        "(1200 cached), 25 output -> get_job_details, get_job_details"
    )
    assert cli.format_event(report_call).endswith("-> no tool call")
    assert cli.format_event(cut_off) == (
        "[  60.0 s] model call 4 (gather): 60.0 s, 3500 prompt tokens "
        "(3000 cached), 512 output -> cut off at the token limit"
    )
    assert cli.format_event(StopEvent(elapsed_s=60.0, reason="cut_off")) == (
        "[  60.0 s] gathering stopped: cut_off"
    )
    assert cli.format_event(tool_call) == (
        '[  12.5 s]   get_job_details {"ref": "13645-283946-S"}: error, 80 chars'
    )
    assert cli.format_event(repeat_call) == (
        '[  12.5 s]   get_job_details {"ref": "13645-283946-S"}: repeat, 300 chars'
    )
    assert cli.format_event(StopEvent(elapsed_s=30.0, reason="time_budget")) == (
        "[  30.0 s] gathering stopped: time_budget"
    )
    assert cli.format_event(ReportSkippedEvent(elapsed_s=10.0)) == (
        "[  10.0 s] report skipped: no job details were fetched"
    )
    report = ReportEvent(
        elapsed_s=150.0, items_kept=1, refs_dropped=(), refs_missing=("2-S",)
    )
    assert cli.format_event(report) == (
        "[ 150.0 s] report: 1 jobs kept, refs dropped: none, refs missing: 2-S"
    )
    report = ReportEvent(
        elapsed_s=99.0, items_kept=2, refs_dropped=("1-S", "2-S"), refs_missing=()
    )
    assert cli.format_event(report) == (
        "[  99.0 s] report: 2 jobs kept, refs dropped: 1-S, 2-S, refs missing: none"
    )


def test_format_table_without_city() -> None:
    item = ReportItem(
        ref="1-S",
        fit="weak",
        title="Data Engineer",
        employer="Beispiel AG",
        city=None,
        matched_skills=(),
        missing_skills=(),
        reason="Few overlaps.",
    )
    assert cli.format_table([item]).splitlines()[1] == (
        "1  weak  Data Engineer  Beispiel AG  -     Few overlaps."
    )
