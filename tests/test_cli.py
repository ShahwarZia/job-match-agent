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
from job_match_agent.llm import (
    ChatResult,
    ContextOverflowError,
    OllamaChat,
    OllamaError,
    SystemMessage,
    UserMessage,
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
BA_LINK = "https://www.arbeitsagentur.de/jobsuche/jobdetail/"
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


EXTERNAL_URL = (
    "https://www.get-in-engineering.de/jobsuche/p283946?utm_source="
    "arbeitsagentur&utm_medium=organic&utm_campaign=launch-basic"
)


def job_block(rank: int, fit: str, ref: str, reason: str) -> list[str]:
    """The fixture ad asks for "Gute Deutsch- und Englischkenntnisse": B2 and
    B2; the sample profile has German B2 and English C1. It names "Python",
    one of the profile's 15 skills."""
    return [
        f"{rank}. {fit}  skills 1/15  "
        "Softwareentwickler / Test Engineer C++ und Python (m/w/d)",
        "   Cs2 ITEC, Kiel",
        "   matched: Python",
        "   languages: German B2: ok; English B2: ok",
        f"   reason: {reason}",
        f"   {BA_LINK}{ref}",
        f"   apply: {EXTERNAL_URL}",
    ]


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
        *job_block(1, "strong", "10001-1004060594-S", "Python matches."),
        "",
        *job_block(2, "weak", REF1, "Few overlaps."),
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
        "gone": 0,
        "not_read": 0,
        "hidden_language": 0,
        "to_rate": 1,
        "rated": 1,
        "skipped": 0,
        "rating_stop": "done",
        "min_fit": None,
        "hidden_fit": 0,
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
    external = EXTERNAL_URL
    assert (job["link"], job["external_url"]) == (f"{BA_LINK}{REF1}", external)
    assert len(result["unrated"]) == 24
    unrated = result["unrated"][0]
    assert unrated["ref"] == "10001-1004060594-S"
    assert unrated["languages"] == job["languages"]
    assert unrated["link"] == f"{BA_LINK}10001-1004060594-S"
    assert unrated["external_url"] == external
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
    assert out.splitlines()[2].startswith("1. strong  skills 1/15")
    assert out.count("\n1. ") + out.count("\n2. ") == 1  # one block
    events = err.splitlines()
    assert events[6].endswith(
        "3500 prompt tokens (3000 cached), 512 output "
        "-> skipped: cut off at the token limit"
    )
    assert "-> skipped: invalid reply: Invalid JSON" in events[7]
    assert "SECRET" not in out + err


def _no_german(tmp_path: Path) -> Path:
    """The sample profile without German: every fixture ad has a required
    gap ("Gute Deutsch- und Englischkenntnisse")."""
    profile = sample_profile()
    english = tuple(entry for entry in profile.languages if entry.language != "German")
    assert len(english) == len(profile.languages) - 1
    return write_profile(tmp_path, profile.model_copy(update={"languages": english}))


@pytest.mark.parametrize("as_json", [False, True])
def test_hide_language_gaps(
    as_json: bool,
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    patched = patch(monkeypatch, [], ba_router(load_fixture))
    argv = ["match", "--profile", str(_no_german(tmp_path)), "--hide-language-gaps"]

    assert cli.main(argv + (["--json"] if as_json else [])) == 0
    out, err = capsys.readouterr()
    assert patched.model is not None and patched.model.received == []  # no rating
    assert "language filter: 25 of 25 ads hidden (language gap)" in err
    if not as_json:
        assert out.splitlines() == [
            "found 25, read 25, 25 hidden (language gap), rated 0",
            "",
            "Every ad read has a language gap, so no job was rated.",
        ]
        return
    result = json.loads(out)
    assert result["counts"]["hidden_language"] == 25
    assert (result["jobs"], result["unrated"]) == ([], [])
    hidden = result["hidden"][0]
    assert hidden["link"] == f"{BA_LINK}{REF1}"
    assert [check["verdict"] for check in hidden["languages"]] == ["gap", "ok"]


@pytest.mark.parametrize("as_json", [False, True])
def test_min_fit(
    as_json: bool,
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script: list[ChatResult | Exception] = [
        rating_reply("partial", reason="Some overlap."),
        rating_reply("strong", reason="Python matches."),
    ]
    patch(monkeypatch, script, ba_router(load_fixture))
    argv = ["match", "--profile", str(write_profile(tmp_path)), "--rate", "2"]
    argv += ["--min-fit", "strong"] + (["--json"] if as_json else [])

    assert cli.main(argv) == 0
    out, _ = capsys.readouterr()
    if not as_json:
        assert out.splitlines() == [
            "found 25, read 25, rated 2, 1 hidden (fit below strong)",
            "",
            *job_block(1, "strong", "10001-1004060594-S", "Python matches."),
        ]
        return
    result = json.loads(out)
    assert (result["counts"]["min_fit"], result["counts"]["hidden_fit"]) == (
        "strong",
        1,
    )
    assert [job["fit"] for job in result["jobs"]] == ["strong"]
    [hidden] = result["hidden_by_fit"]
    assert (hidden["ref"], hidden["fit"], hidden["reason"]) == (
        REF1,
        "partial",
        "Some overlap.",
    )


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


def test_ads_taken_down_are_failed_but_no_ba_error(
    tmp_path: Path,
    load_fixture: Loader,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good = ba_router(load_fixture)

    def taken_down(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pc/v6/jobs"):
            return good(request)
        return httpx.Response(404)

    patch(monkeypatch, [], taken_down)

    argv = ["match", "--profile", str(write_profile(tmp_path)), "--json"]
    assert cli.main(argv) == 0
    out, err = capsys.readouterr()
    counts = json.loads(out)["counts"]
    assert (counts["failed"], counts["gone"], counts["ba_errors"]) == (25, 25, 0)
    assert f"failed: {REF1} (this job ad no longer exists), " in err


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
        hide_language_gaps=False,
        min_fit=None,
        request=None,
    )


@pytest.mark.parametrize("value", ["weak", "great", ""])
def test_min_fit_is_partial_or_strong(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert exit_code(["match", "--min-fit", value]) == 2
    err = capsys.readouterr().err
    assert f"argument --min-fit: invalid choice: {value!r}" in err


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
                "Ollama model (default: OLLAMA_MODEL or qwen3.5:4b)",
            ),
            id="profile",
        ),
        pytest.param(
            ["match", "--help"],
            (
                "profile from 'job-match profile' (default: data/profile.json)",
                "Ollama model (default: OLLAMA_MODEL or qwen3.5:4b)",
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
