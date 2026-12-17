import asyncio
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes import (
    SAMPLE_CV,
    SAMPLE_PROFILE,
    FakeModel,
    cut_off_reply,
    draft_reply,
    rating_reply,
    reply,
    sample_profile,
    search_call,
)
from jobsuche_client import JobsucheClient

from job_match_agent import cli
from job_match_agent.agent import ModelCallEvent, StopEvent, ToolCallEvent
from job_match_agent.language import LanguageCheck, LanguageName, Level, Verdict
from job_match_agent.llm import (
    ChatResult,
    ContextOverflowError,
    OllamaChat,
    OllamaError,
    SystemMessage,
    UserMessage,
)
from job_match_agent.pipeline import (
    CallStats,
    Counts,
    FetchEvent,
    MatchResult,
    Prescore,
    PrescoreEvent,
    RatedJob,
    RatingEvent,
    RatingSkippedEvent,
    RatingStopEvent,
    SearchEvent,
)
from job_match_agent.profile import Profile, save_profile

# Any: raw, untyped fixture JSON (see load_fixture in conftest.py).
Loader = Callable[[str], dict[str, Any]]
Handler = Callable[[httpx.Request], httpx.Response]

CV_FIXTURES = Path(__file__).parent / "fixtures" / "cv"
# In the sample and in every CV fixture; never printed, never in a match prompt.
CV_LINES = ("Musterwerk Software GmbH", "alex.muster@example.org")
REQUEST = "Python developer near Kiel"
REF1 = "13645-283946-S"
ENV_VARS = ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_NUM_CTX", "OLLAMA_THINK")
SAMPLE_JSON = SAMPLE_PROFILE.read_text(encoding="utf-8")
CALL_LINE = "profile call: 10.0 s, 100 prompt tokens, 20 output"


class Patched:
    """The fake model and what ``main`` asked the factory for."""

    def __init__(self) -> None:
        self.model: FakeModel | None = None
        self.model_name: str | None = "not called"
        self.num_predict: int | None = None


def ba_router(
    load_fixture: Loader, requests: list[httpx.Request] | None = None
) -> Handler:
    """The recorded search for every search, the recorded ad for every ref."""

    def route(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        if request.url.path.endswith("/pc/v6/jobs"):
            return httpx.Response(200, json=load_fixture("ba/search_v6_arbeit.json"))
        return httpx.Response(200, json=load_fixture("ba/details_v4.json"))

    return route


def no_ba(request: httpx.Request) -> httpx.Response:
    raise AssertionError("the profile command must not reach the BA")


def patch(
    monkeypatch: pytest.MonkeyPatch,
    script: Sequence[ChatResult | Exception],
    ba: Handler = no_ba,
) -> Patched:
    """Swap the CLI's model and BA client for a scripted model and a mock BA."""
    patched = Patched()

    def make_model(name: str | None, num_predict: int) -> FakeModel:
        patched.model_name = name
        patched.num_predict = num_predict
        patched.model = FakeModel(script)
        return patched.model

    def make_client() -> JobsucheClient:
        return JobsucheClient(transport=httpx.MockTransport(ba), max_retries=0)

    monkeypatch.setattr(cli, "_make_model", make_model)
    monkeypatch.setattr(cli, "_make_client", make_client)
    return patched


def write_profile(tmp_path: Path, profile: Profile | None = None) -> Path:
    path = tmp_path / "profile.json"
    save_profile(profile or sample_profile(), path)
    return path


def assert_no_cv_text(*outputs: str) -> None:
    for output in outputs:
        for line in CV_LINES:
            assert line not in output


def exit_code(argv: list[str]) -> int | str | None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    return exc_info.value.code


# 1. profile: success


def test_profile_saves_and_prints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    patched = patch(monkeypatch, [draft_reply(sample_profile())])
    out_path = tmp_path / "new" / "profile.json"

    assert cli.main(["profile", "--cv", str(SAMPLE_CV), "--out", str(out_path)]) == 0

    out, err = capsys.readouterr()
    assert out == SAMPLE_JSON
    assert out_path.read_text(encoding="utf-8") == SAMPLE_JSON
    assert err == (
        f"{CALL_LINE}\n"
        f"profile saved to {out_path}; review and edit it, then run job-match match\n"
    )
    assert_no_cv_text(out, err)
    assert (patched.model_name, patched.num_predict) == (None, 1024)
    assert patched.model is not None and patched.model.closed
    [call] = patched.model.received
    assert call.tools == ()


def test_profile_prints_dropped_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = sample_profile()
    draft = profile.model_copy(
        update={"skills": (*profile.skills, "COBOL", "alex.muster@example.org")}
    )
    patch(monkeypatch, [draft_reply(draft)])
    out_path = tmp_path / "profile.json"

    assert cli.main(["profile", "--cv", str(SAMPLE_CV), "--out", str(out_path)]) == 0

    out, err = capsys.readouterr()
    assert out == SAMPLE_JSON
    assert err.splitlines()[:3] == [
        CALL_LINE,
        'dropped skills "COBOL": not in the CV',
        "dropped skills: looks like contact details",
    ]
    assert_no_cv_text(out, err)


@pytest.mark.parametrize("name", ["two_columns.pdf", "two_columns.docx"])
def test_profile_from_pdf_and_docx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    patched = patch(monkeypatch, [draft_reply(sample_profile())])

    argv = ["profile", "--cv", str(CV_FIXTURES / name), "--out", str(tmp_path / "p")]
    assert cli.main(argv) == 0
    out, err = capsys.readouterr()
    assert patched.model is not None
    system = patched.model.received[0].messages[0]
    assert isinstance(system, SystemMessage)
    assert "Musterstraße 12" in system.content
    assert "Software Developer, Musterwerk Software GmbH, Kiel" in system.content
    assert_no_cv_text(out, err)


def test_profile_default_path_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)  # data/ here is a temporary folder
    patched = patch(monkeypatch, [draft_reply(sample_profile())])

    argv = ["profile", "--cv", str(SAMPLE_CV), "--model", "granite4.1:3b"]
    assert cli.main(argv) == 0
    assert (tmp_path / "data" / "profile.json").read_text(encoding="utf-8") == (
        SAMPLE_JSON
    )
    assert patched.model_name == "granite4.1:3b"


def test_force_replaces_after_the_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_path = tmp_path / "profile.json"
    out_path.write_text("my edits\n", encoding="utf-8")
    patch(monkeypatch, [draft_reply(sample_profile())])

    argv = ["profile", "--cv", str(SAMPLE_CV), "--out", str(out_path), "--force"]
    assert cli.main(argv) == 0
    assert out_path.read_text(encoding="utf-8") == SAMPLE_JSON


# 2. profile: errors


def test_existing_profile_is_refused_before_the_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_path = tmp_path / "profile.json"
    out_path.write_text("my edits\n", encoding="utf-8")
    patched = patch(monkeypatch, [draft_reply(sample_profile())])

    assert cli.main(["profile", "--cv", str(SAMPLE_CV), "--out", str(out_path)]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err == (
        f"job-match: error: {out_path}: a profile exists already and may hold "
        "your edits; use --force to replace it\n"
    )
    assert patched.model is None
    assert out_path.read_text(encoding="utf-8") == "my edits\n"


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        pytest.param(
            [OllamaError("Cannot connect to Ollama at http://127.0.0.1:11434")],
            "job-match: error: Cannot connect to Ollama at http://127.0.0.1:11434\n",
            id="ollama",
        ),
        pytest.param(
            [ContextOverflowError("Prompt does not fit into num_ctx=8192")],
            "job-match: error: Prompt does not fit into num_ctx=8192\n"
            "Shorten the CV or raise OLLAMA_NUM_CTX.\n",
            id="context-overflow",
        ),
        pytest.param(
            [cut_off_reply()],
            "job-match: error: Reply from llama3.2:3b was cut off at the token "
            "limit (done_reason 'length', num_predict=512, num_ctx=8192)\n",
            id="cut-off",
        ),
        pytest.param(
            [reply("alex.muster@example.org")],
            "job-match: error: The model's profile is not valid: Invalid JSON: "
            "expected value at line 1 column 1\n",
            id="invalid",
        ),
        pytest.param(
            [
                draft_reply(
                    sample_profile().model_copy(
                        update={"search_terms": ("alex.muster@example.org",)}
                    )
                )
            ],
            "job-match: error: The model's profile has no usable search term\n",
            id="no-search-term",
        ),
    ],
)
def test_profile_runtime_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    script: list[ChatResult | Exception],
    expected: str,
) -> None:
    """With --force an existing profile stays as it was."""
    out_path = tmp_path / "profile.json"
    out_path.write_text("my edits\n", encoding="utf-8")
    patched = patch(monkeypatch, script)

    argv = ["profile", "--cv", str(SAMPLE_CV), "--out", str(out_path), "--force"]
    assert cli.main(argv) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.endswith(expected)
    assert_no_cv_text(err)
    assert out_path.read_text(encoding="utf-8") == "my edits\n"
    assert patched.model is not None and patched.model.closed


def test_profile_write_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "file").write_text("", encoding="utf-8")
    out_path = tmp_path / "file" / "profile.json"
    patch(monkeypatch, [draft_reply(sample_profile())])

    assert cli.main(["profile", "--cv", str(SAMPLE_CV), "--out", str(out_path)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err == (
        f"{CALL_LINE}\n"
        f"job-match: error: {out_path}: cannot write the file (File exists)\n"
    )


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
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    data: bytes,
    problem: str,
) -> None:
    """The reader's own cases are in test_cv.py."""
    path = tmp_path / name
    path.write_bytes(data)
    patched = patch(monkeypatch, [])

    argv = ["profile", "--cv", str(path), "--out", str(tmp_path / "p.json")]
    assert cli.main(argv) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err == f"job-match: error: {path}: {problem}\n"
    assert patched.model is None


def test_profile_needs_a_cv(capsys: pytest.CaptureFixture[str]) -> None:
    assert exit_code(["profile"]) == 2
    assert "the following arguments are required: --cv" in capsys.readouterr().err


# 3. match: success


TABLE_HEADER = (
    "#  fit     skills  title                                          employer  "
    "city  languages                      reason"
)
# The fixture ad asks for "Gute Deutsch- und Englischkenntnisse": B2 and B2;
# the sample profile has German B2 and English C1. It names "Python", one of
# the profile's 15 skills.
TABLE_ROW = (
    "{rank}  {fit}  1/15    Softwareentwickler / Test Engineer C++ und P…  "
    "Cs2 ITEC  Kiel  German B2: ok; English B2: ok  {reason}"
)


def test_profile_mode_prints_counts_and_table(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script: list[ChatResult | Exception] = [
        rating_reply("weak", reason="Few overlaps."),
        rating_reply(reason="Python matches."),
    ]
    requests: list[httpx.Request] = []
    patched = patch(monkeypatch, script, ba_router(load_fixture, requests))
    profile_path = write_profile(tmp_path)

    assert cli.main(["match", "--profile", str(profile_path), "--rate", "2"]) == 0

    out, err = capsys.readouterr()
    assert out.splitlines() == [
        "found 25, read 25, rated 2",
        "",
        TABLE_HEADER,
        TABLE_ROW.format(rank=1, fit="strong", reason="Python matches."),
        TABLE_ROW.format(rank=2, fit="weak  ", reason="Few overlaps."),
    ]
    events = err.splitlines()
    assert len(events) == 8
    assert events[0].endswith('search "Softwareentwickler" in Kiel (25 km): 25 of 27')
    assert events[3].endswith('search "Software Developer" in Kiel (25 km): 25 of 27')
    assert events[4].endswith("fetched 25 of 25 ads (25 found)")
    assert events[5].endswith("pre-score: 25 of 25 ads name a profile skill, best 1/15")
    assert events[6].endswith(
        f"rating 1/2 {REF1}: 10.0 s, 1500 prompt tokens (750 cached), 20 output -> weak"
    )
    assert "rating 2/2 10001-1004060594-S" in events[7]
    # Profile mode: four searches by code, then one call per rated job.
    searches = [r for r in requests if r.url.path.endswith("/pc/v6/jobs")]
    assert [r.url.params["was"] for r in searches] == [
        "Softwareentwickler",
        "Python-Entwickler",
        "Backend-Entwickler",
        "Software Developer",
    ]
    assert {
        (r.url.params["wo"], r.url.params["umkreis"], r.url.params["size"])
        for r in searches
    } == {("Kiel", "25", "25")}
    assert len(requests) == 4 + 25
    assert (patched.model_name, patched.num_predict) == (None, 256)
    assert patched.model is not None and patched.model.closed
    assert len(patched.model.received) == 2
    first = patched.model.received[0]
    assert first.tools == ()
    assert first.messages[1].content.startswith(
        "Title: Softwareentwickler / Test Engineer C++ und Python (m/w/d)\n"
    )


def test_match_json_output(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script: list[ChatResult | Exception] = [
        rating_reply("partial", missing=["C++", "Rust"])
    ]
    patch(monkeypatch, script, ba_router(load_fixture))
    profile_path = write_profile(tmp_path)

    argv = ["match", "--profile", str(profile_path), "--json", "--rate", "1"]
    assert cli.main(argv) == 0

    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["counts"] == {
        "mode": "profile",
        "ba_calls": 29,
        "ba_errors": 0,
        "found": 25,
        "read": 25,
        "failed": 0,
        "not_read": 0,
        "to_rate": 1,
        "rated": 1,
        "skipped": 0,
        "rating_stop": "done",
    }
    [job] = result["jobs"]
    assert (job["ref"], job["employer"], job["fit"]) == (REF1, "Cs2 ITEC", "partial")
    assert job["prescore"] == {"hits": ["Python"], "total": 15}
    assert (job["matched_skills"], job["missing_skills"]) == (["Python"], ["C++"])
    assert job["missing_dropped"] == 1  # Rust is not in the ad
    assert job["rating_suspect"] is False  # one contradiction is not enough
    sentence = "Gute Deutsch- und Englischkenntnisse in Wort und Schrift"
    assert job["languages"] == [
        {
            "language": "German",
            "required_level": "B2",
            "optional": False,
            "in_profile": True,
            "your_level": "B2",
            "verdict": "ok",
            "sentence": sentence,
        },
        {
            "language": "English",
            "required_level": "B2",
            "optional": False,
            "in_profile": True,
            "your_level": "C1",
            "verdict": "ok",
            "sentence": sentence,
        },
    ]
    assert len(result["unrated"]) == 24
    assert result["unrated"][0]["ref"] == "10001-1004060594-S"
    assert result["unrated"][0]["languages"] == job["languages"]
    kinds = [event["kind"] for event in result["events"]]
    assert kinds == ["search"] * 4 + ["fetch", "prescore", "rating"]
    assert "-> partial" in err


def test_profile_mode_rates_five_by_default(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)  # data/ here is a temporary folder
    save_profile(sample_profile(), Path("data/profile.json"))
    script: list[ChatResult | Exception] = [rating_reply() for _ in range(5)]
    patched = patch(monkeypatch, script, ba_router(load_fixture))

    assert cli.main(["match", "--model", "granite4.1:3b"]) == 0
    assert patched.model_name == "granite4.1:3b"
    assert patched.model is not None and len(patched.model.received) == 5
    assert capsys.readouterr().out.startswith("found 25, read 25, rated 5\n")


def test_request_mode_lets_the_model_search(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script: list[ChatResult | Exception] = [
        reply("", search_call("Softwareentwickler")),
        reply("Done."),
        rating_reply(reason="Python matches."),
    ]
    patched = patch(monkeypatch, script, ba_router(load_fixture))
    profile_path = write_profile(tmp_path)

    argv = ["match", "--profile", str(profile_path), "--rate", "1", REQUEST]
    assert cli.main(argv) == 0

    out, err = capsys.readouterr()
    assert out.splitlines()[0] == "found 25, read 25, rated 1"
    events = err.splitlines()
    assert "model call 1 (gather)" in events[0]
    assert (
        'search_jobs {"what": "Softwareentwickler", "where": "Kiel"}: ok' in (events[1])
    )
    assert events[2].endswith("-> no tool call")
    assert events[3].endswith("gathering stopped: model_done")
    assert events[4].endswith("fetched 25 of 25 ads (25 found)")
    assert "rating 1/1" in events[6]
    assert patched.model is not None
    gather_call = patched.model.received[0]
    assert gather_call.messages[1] == UserMessage(content=REQUEST)
    assert [spec.name for spec in gather_call.tools] == ["search_jobs"]
    assert patched.model.received[2].tools == ()


def test_match_without_city_needs_a_request(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    no_city = sample_profile().model_copy(update={"city": None})
    profile_path = write_profile(tmp_path, no_city)
    patched = patch(monkeypatch, [reply("Done.")], ba_router(load_fixture))

    assert cli.main(["match", "--profile", str(profile_path)]) == 2
    assert capsys.readouterr().err == (
        f"job-match: error: {profile_path}: the profile has no city; add one or "
        "give a REQUEST\n"
    )
    assert patched.model is None

    # With a request, the model may stop without searching: nothing found.
    assert cli.main(["match", "--profile", str(profile_path), REQUEST]) == 0
    assert capsys.readouterr().out == "found 0, read 0, rated 0\n\nNo jobs found.\n"


def test_profile_then_match_keeps_the_cv_out(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CV reaches the model once, in the profile call; the match run
    sees only the saved profile."""
    profile_path = tmp_path / "profile.json"
    extraction = patch(monkeypatch, [draft_reply(sample_profile())])
    argv = ["profile", "--cv", str(SAMPLE_CV), "--out", str(profile_path)]
    assert cli.main(argv) == 0
    script: list[ChatResult | Exception] = [rating_reply()]
    matching = patch(monkeypatch, script, ba_router(load_fixture))
    assert cli.main(["match", "--profile", str(profile_path), "--rate", "1"]) == 0

    assert extraction.model is not None and matching.model is not None
    extraction_prompt = extraction.model.received[0].messages[0].content
    assert all(line in extraction_prompt for line in CV_LINES)
    match_prompts = [
        message.content for call in matching.model.received for message in call.messages
    ]
    assert_no_cv_text(*match_prompts, *capsys.readouterr())


def test_skipped_ratings_do_not_stop_the_run(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script: list[ChatResult | Exception] = [
        cut_off_reply(),
        reply("no JSON SECRET"),
        rating_reply(reason="Python matches."),
    ]
    patch(monkeypatch, script, ba_router(load_fixture))
    profile_path = write_profile(tmp_path)

    assert cli.main(["match", "--profile", str(profile_path), "--rate", "3"]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[0] == "found 25, read 25, rated 1 of 3 (2 skipped)"
    assert out.splitlines()[3].startswith("1  strong")
    events = err.splitlines()
    assert events[6].endswith(
        "3500 prompt tokens (3000 cached), 512 output "
        "-> skipped: cut off at the token limit"
    )
    assert "-> skipped: invalid reply: Invalid JSON" in events[7]
    assert "SECRET" not in out + err


def test_every_rating_skipped(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    patch(monkeypatch, [cut_off_reply()], ba_router(load_fixture))
    profile_path = write_profile(tmp_path)

    assert cli.main(["match", "--profile", str(profile_path), "--rate", "1"]) == 0
    assert capsys.readouterr().out == (
        "found 25, read 25, rated 0 of 1 (1 skipped)\n\nNo job was rated.\n"
    )


def test_one_failed_search_is_not_an_outage(
    tmp_path: Path,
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

    patch(monkeypatch, [rating_reply()], flaky)
    profile_path = write_profile(tmp_path)

    assert cli.main(["match", "--profile", str(profile_path), "--rate", "1"]) == 0
    out, err = capsys.readouterr()
    assert err.splitlines()[0].endswith(
        'search "Softwareentwickler" in Kiel (25 km): error'
    )
    assert out.startswith("found 25, read 25, rated 1\n")


def test_failed_ads_are_counted(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good = ba_router(load_fixture)

    def no_details(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pc/v6/jobs"):
            return good(request)
        return httpx.Response(503)

    patched = patch(monkeypatch, [], no_details)

    assert cli.main(["match", "--profile", str(write_profile(tmp_path))]) == 0
    out, err = capsys.readouterr()
    assert out == (
        "found 25, read 0 (25 failed), rated 0\n\n"
        "No job ads could be read, so no job was rated.\n"
    )
    assert f"fetched 0 of 25 ads (25 found), failed: {REF1}, " in err
    assert patched.model is not None and patched.model.received == []


# 4. match: runtime errors, exit 1


def test_job_board_outage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    patched = patch(monkeypatch, [], lambda request: httpx.Response(503))

    assert cli.main(["match", "--profile", str(write_profile(tmp_path))]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.endswith(
        "job-match: error: the BA job board did not answer any request; "
        "try again later\n"
    )
    assert patched.model is not None and patched.model.received == []


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        pytest.param(
            [OllamaError("Cannot connect to Ollama at http://127.0.0.1:11434")],
            "job-match: error: Cannot connect to Ollama at http://127.0.0.1:11434\n",
            id="ollama",
        ),
        pytest.param(
            [ContextOverflowError("Prompt does not fit into num_ctx=8192")],
            "job-match: error: Prompt does not fit into num_ctx=8192\n"
            "Shorten the profile or raise OLLAMA_NUM_CTX.\n",
            id="context-overflow",
        ),
    ],
)
@pytest.mark.parametrize("request_mode", [False, True])
def test_match_runtime_errors(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    script: list[ChatResult | Exception],
    expected: str,
    request_mode: bool,
) -> None:
    """In the gathering call of request mode, or in a rating call."""
    patched = patch(monkeypatch, script, ba_router(load_fixture))
    argv = ["match", "--profile", str(write_profile(tmp_path))]
    if request_mode:
        argv.append(REQUEST)

    assert cli.main(argv) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert expected in err
    assert patched.model is not None and patched.model.closed


# 5. match: usage errors, exit 2


def test_match_without_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)  # no data/ here
    patched = patch(monkeypatch, [])

    assert cli.main(["match", REQUEST]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err == (
        "job-match: error: data/profile.json: no profile yet; run job-match "
        "profile --cv FILE first\n"
    )
    assert patched.model is None


def test_match_with_invalid_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = json.loads(SAMPLE_JSON)
    data["skils"] = data.pop("skills")
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(data), encoding="utf-8")
    patch(monkeypatch, [])

    assert cli.main(["match", "--profile", str(profile_path), REQUEST]) == 2
    assert capsys.readouterr().err == (
        f"job-match: error: {profile_path}: skills: Field required; "
        "skils: Extra inputs are not permitted\n"
    )


def test_empty_request(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    profile_path = write_profile(tmp_path)
    assert exit_code(["match", "--profile", str(profile_path), "  "]) == 2
    assert "REQUEST must not be empty" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "11", "x", "2.5"])
def test_rate_is_one_to_ten(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert exit_code(["match", "--rate", value]) == 2
    assert (
        f"argument --rate: must be a whole number from 1 to 10, got {value!r}"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("value", ["1", "10"])
def test_rate_accepts_its_bounds(value: str) -> None:
    args = cli.parse_args(["match", "--rate", value])
    assert isinstance(args, cli.MatchArgs) and args.rate == int(value)
    assert cli.parse_args(["match"]) == cli.MatchArgs(
        profile=Path("data/profile.json"),
        model=None,
        json=False,
        rate=5,
        request=None,
    )


# 6. Both commands


@pytest.mark.parametrize(
    ("argv", "env", "expected"),
    [
        (["--model", ""], {}, "model must not be empty"),
        ([], {"OLLAMA_THINK": "maybe"}, "OLLAMA_THINK must be 'true' or 'false'"),
        ([], {"OLLAMA_NUM_CTX": "8k"}, "OLLAMA_NUM_CTX must be an integer"),
    ],
)
@pytest.mark.parametrize("command", ["profile", "match"])
def test_invalid_model_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    argv: list[str],
    env: dict[str, str],
    expected: str,
) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    out_path = tmp_path / "out.json"
    options = {
        "profile": ["--cv", str(SAMPLE_CV), "--out", str(out_path)],
        "match": ["--profile", str(write_profile(tmp_path)), REQUEST],
    }[command]

    assert cli.main([command, *argv, *options]) == 2
    assert expected in capsys.readouterr().err
    assert not out_path.exists()


def test_old_form_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    assert exit_code(["--cv", str(SAMPLE_CV), REQUEST]) == 2
    assert "argument COMMAND: invalid choice:" in capsys.readouterr().err


def test_a_command_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    assert exit_code([]) == 2
    assert "the following arguments are required: COMMAND" in (capsys.readouterr().err)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        pytest.param(
            ["--help"],
            (
                "profile make a profile from your CV",
                "match find jobs that match your profile",
            ),
            id="main",
        ),
        pytest.param(
            ["profile", "--help"],
            (
                "Only this command sends the CV to the model.",
                "CV as .md, .txt, .pdf or .docx, at most 8,000 characters of text",
                "where to save the profile (default: data/profile.json)",
                "replace an existing profile, which may hold your edits",
            ),
            id="profile",
        ),
        pytest.param(
            ["match", "--help"],
            (
                "profile from 'job-match profile' (default: data/profile.json)",
                "rate the best N jobs by pre-score, 1 to 10, one model call each "
                "(default: 5)",
                "the model turns it into searches (default: the profile's first "
                "search terms in its city, searched without a model call)",
                "print JSON",
            ),
            id="match",
        ),
    ],
)
def test_help(
    capsys: pytest.CaptureFixture[str], argv: list[str], expected: tuple[str, ...]
) -> None:
    assert exit_code(argv) == 0
    # argparse wraps the help text; compare it with single spaces.
    help_text = " ".join(capsys.readouterr().out.split())
    for text in expected:
        assert text in help_text


# 7. Pieces


def test_real_factories(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    model = cli._make_model("granite4.1:3b", 1024)
    client = cli._make_client()
    assert isinstance(model, OllamaChat)
    assert isinstance(client, JobsucheClient)

    async def close() -> None:
        await model.aclose()
        await client.aclose()

    asyncio.run(close())


def test_profile_command_sends_num_predict(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real factory: the profile call goes out with num_predict 1024."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # Any: the raw request JSON.
    bodies: list[dict[str, Any]] = []

    def ollama(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(503)

    real_from_env = OllamaChat.from_env

    def from_env(*, model: str | None, num_predict: int) -> OllamaChat:
        return real_from_env(
            model=model, num_predict=num_predict, transport=httpx.MockTransport(ollama)
        )

    monkeypatch.setattr(OllamaChat, "from_env", staticmethod(from_env))
    out_path = tmp_path / "profile.json"

    assert cli.main(["profile", "--cv", str(SAMPLE_CV), "--out", str(out_path)]) == 1
    assert [body["options"]["num_predict"] for body in bodies] == [1024]
    assert not out_path.exists()


def test_format_event_lines() -> None:
    model_call = ModelCallEvent(
        elapsed_s=12.34,
        step=2,
        duration_s=10.0,
        prompt_tokens=1500,
        cached_prompt_tokens=1200,
        output_tokens=25,
        tool_calls=("search_jobs", "search_jobs"),
        cut_off=False,
    )
    no_call = model_call.model_copy(update={"tool_calls": ()})
    cut_off = ModelCallEvent(
        elapsed_s=60.0,
        step=4,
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
        name="search_jobs",
        arguments={"what": "Koch", "where": "Kiel"},
        error=True,
        repeat=False,
        result_chars=80,
    )
    repeat_call = tool_call.model_copy(
        update={"error": False, "repeat": True, "result_chars": 300}
    )
    assert cli.format_event(model_call) == (
        "[  12.3 s] model call 2 (gather): 10.0 s, 1500 prompt tokens "
        "(1200 cached), 25 output -> search_jobs, search_jobs"
    )
    assert cli.format_event(no_call).endswith("-> no tool call")
    assert cli.format_event(cut_off) == (
        "[  60.0 s] model call 4 (gather): 60.0 s, 3500 prompt tokens "
        "(3000 cached), 512 output -> cut off at the token limit"
    )
    assert cli.format_event(StopEvent(elapsed_s=60.0, reason="cut_off")) == (
        "[  60.0 s] gathering stopped: cut_off"
    )
    assert cli.format_event(tool_call) == (
        '[  12.5 s]   search_jobs {"what": "Koch", "where": "Kiel"}: error, 80 chars'
    )
    assert cli.format_event(repeat_call) == (
        '[  12.5 s]   search_jobs {"what": "Koch", "where": "Kiel"}: repeat, 300 chars'
    )
    assert cli.format_event(StopEvent(elapsed_s=30.0, reason="time_budget")) == (
        "[  30.0 s] gathering stopped: time_budget"
    )


STATS = CallStats(
    duration_s=31.24, prompt_tokens=1480, cached_prompt_tokens=402, output_tokens=96
)


def test_format_pipeline_event_lines() -> None:
    search = SearchEvent(
        elapsed_s=1.0,
        what="Python-Entwickler",
        where="Kiel",
        radius_km=25,
        results=25,
        total=140,
        error=False,
    )
    assert cli.format_event(search) == (
        '[   1.0 s] search "Python-Entwickler" in Kiel (25 km): 25 of 140'
    )
    failed = search.model_copy(update={"error": True, "results": 0, "total": 0})
    assert cli.format_event(failed).endswith("(25 km): error")
    fetch = FetchEvent(
        elapsed_s=20.0, found=40, picked=30, read=30, failed=(), not_read=0
    )
    assert cli.format_event(fetch) == "[  20.0 s] fetched 30 of 30 ads (40 found)"
    short = fetch.model_copy(update={"read": 18, "failed": ("1-S", "2-S")})
    short = short.model_copy(update={"not_read": 10})
    assert cli.format_event(short) == (
        "[  20.0 s] fetched 18 of 30 ads (40 found), failed: 1-S, 2-S, "
        "10 not read (time budget)"
    )
    prescore = PrescoreEvent(elapsed_s=20.0, ads=30, with_hits=12, best=6, skills=15)
    assert cli.format_event(prescore) == (
        "[  20.0 s] pre-score: 12 of 30 ads name a profile skill, best 6/15"
    )
    rating = RatingEvent(
        elapsed_s=51.3,
        index=2,
        count=5,
        ref="1-S",
        stats=STATS,
        fit="partial",
        suspect=False,
    )
    assert cli.format_event(rating) == (
        "[  51.3 s] rating 2/5 1-S: 31.2 s, 1480 prompt tokens (402 cached), "
        "96 output -> partial"
    )
    suspect = rating.model_copy(update={"fit": "weak", "suspect": True})
    assert cli.format_event(suspect).endswith("96 output -> weak (suspect)")
    skipped = RatingSkippedEvent(
        elapsed_s=51.3,
        index=2,
        count=5,
        ref="1-S",
        reason="cut off at the token limit",
        stats=STATS,
    )
    assert cli.format_event(skipped).endswith(
        "96 output -> skipped: cut off at the token limit"
    )
    stop = RatingStopEvent(elapsed_s=590.0, rated=3, count=5)
    assert cli.format_event(stop) == (
        "[ 590.0 s] rating stopped: time budget, 3 of 5 tried"
    )


def _counts(**changes: Any) -> Counts:
    # Any: field values of several types, checked by the model.
    base: dict[str, Any] = {
        "mode": "profile",
        "ba_calls": 30,
        "ba_errors": 0,
        "found": 24,
        "read": 24,
        "failed": 0,
        "not_read": 0,
        "to_rate": 5,
        "rated": 5,
        "skipped": 0,
        "rating_stop": "done",
    }
    return Counts.model_validate(base | changes)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "found 24, read 24, rated 5"),
        ({"read": 23, "failed": 1}, "found 24, read 23 (1 failed), rated 5"),
        (
            {"read": 13, "not_read": 10, "rated": 0, "rating_stop": "time_budget"},
            "found 24, read 13 (10 not read, time budget), rated 0 of 5, time budget",
        ),
        (
            {"read": 12, "failed": 2, "not_read": 10},
            "found 24, read 12 (2 failed, 10 not read, time budget), rated 5",
        ),
        (
            {"rated": 3, "rating_stop": "time_budget"},
            "found 24, read 24, rated 3 of 5, time budget",
        ),
        (
            {"rated": 2, "skipped": 1, "rating_stop": "time_budget"},
            "found 24, read 24, rated 2 of 5 (1 skipped), time budget",
        ),
        ({"rated": 4, "skipped": 1}, "found 24, read 24, rated 4 of 5 (1 skipped)"),
        (
            {"found": 0, "read": 0, "to_rate": 0, "rated": 0},
            "found 0, read 0, rated 0",
        ),
    ],
)
def test_format_counts(changes: dict[str, Any], expected: str) -> None:
    assert cli.format_counts(_counts(**changes)) == expected


def _item(
    languages: tuple[LanguageCheck, ...] = (), city: str | None = None
) -> RatedJob:
    return RatedJob(
        ref="1-S",
        title="Data Engineer",
        employer="Beispiel AG",
        city=city,
        prescore=Prescore(hits=("SQL", "Python", "pandas", "Docker"), total=12),
        fit="weak",
        matched_skills=(),
        missing_skills=(),
        missing_dropped=0,
        rating_suspect=False,
        reason="Few overlaps.",
        languages=languages,
    )


def _result(counts: Counts, jobs: tuple[RatedJob, ...]) -> MatchResult:
    return MatchResult(counts=counts, jobs=jobs, unrated=(), events=(), duration_s=1.0)


def test_format_result() -> None:
    table = cli.format_result(_result(_counts(rated=1, to_rate=1), (_item(),)))
    assert table.splitlines()[:3] == [
        "found 24, read 24, rated 1",
        "",
        "#  fit   skills  title          employer     city  languages  reason",
    ]
    nothing = _counts(found=0, read=0, to_rate=0, rated=0)
    assert cli.format_result(_result(nothing, ())).endswith("\n\nNo jobs found.")
    unread = _counts(read=0, failed=24, to_rate=0, rated=0)
    assert cli.format_result(_result(unread, ())).endswith(
        "\n\nNo job ads could be read, so no job was rated."
    )
    skipped = _counts(rated=0, skipped=5)
    assert cli.format_result(_result(skipped, ())).endswith("\n\nNo job was rated.")


def _check(
    required: Level | None,
    verdict: Verdict,
    *,
    language: LanguageName = "German",
    optional: bool = False,
    in_profile: bool = True,
    yours: Level | None = "B2",
    sentence: str = "Deutschkenntnisse erforderlich",
) -> LanguageCheck:
    return LanguageCheck(
        language=language,
        required_level=required,
        optional=optional,
        in_profile=in_profile,
        your_level=yours,
        verdict=verdict,
        sentence=sentence,
    )


def test_format_table_without_city_and_languages() -> None:
    # "-" for no requirement found, never "no gap".
    assert cli.format_table([_item()]).splitlines()[1] == (
        "1  weak  4/12    Data Engineer  Beispiel AG  -     -          Few overlaps."
    )


def test_format_table_marks_a_suspect_rating() -> None:
    suspect = _item().model_copy(update={"rating_suspect": True})
    assert cli.format_table([suspect]).splitlines()[1] == (
        "1  weak?  4/12    Data Engineer  Beispiel AG  -     -          Few overlaps."
    )


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        ((), "-"),
        (
            (
                _check("C1", "gap"),
                _check("B2", "ok", language="English", optional=True, yours="C1"),
            ),
            "German C1: gap (you B2); English B2 plus: ok",
        ),
        (
            (_check("B2", "gap", language="French", in_profile=False, yours=None),),
            "French B2: gap (not in profile)",
        ),
        ((_check(None, "unclear"),), "German: unclear"),
        ((_check(None, "unclear", optional=True),), "German plus: unclear"),
        ((_check(None, "ok", yours="C2"),), "German: ok"),
        (
            (_check("C1", "unclear", yours=None),),
            "German C1: unclear (no level in profile)",
        ),
    ],
)
def test_format_languages(checks: tuple[LanguageCheck, ...], expected: str) -> None:
    assert cli.format_languages(checks) == expected


def test_unclear_requirements_below_the_table() -> None:
    long_sentence = "Englischkenntnisse für " + "Kunden " * 30
    items = [
        _item((_check("B2", "ok"),), city="Kiel"),
        _item(
            (
                _check(None, "unclear"),
                _check(None, "unclear", language="English", sentence=long_sentence),
            )
        ),
    ]
    lines = cli.format_table(items).splitlines()
    assert lines[3:] == [
        "",
        "row 2, German: Deutschkenntnisse erforderlich",
        f"row 2, English: {long_sentence[: cli.UNCLEAR_SENTENCE_CHARS - 1]}…",
    ]
