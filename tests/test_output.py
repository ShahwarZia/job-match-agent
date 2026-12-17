"""What the commands print: trace lines, the counts line and the jobs."""

from typing import Any

import pytest
from fakes import sample_profile

from job_match_agent import output
from job_match_agent.agent import ModelCallEvent, StopEvent, ToolCallEvent
from job_match_agent.language import LanguageCheck, LanguageName, Level, Verdict
from job_match_agent.pipeline import (
    CallStats,
    Counts,
    FetchEvent,
    LanguageFilterEvent,
    MatchResult,
    Prescore,
    PrescoreEvent,
    RatedJob,
    RatingEvent,
    RatingSkippedEvent,
    RatingStopEvent,
    SearchEvent,
)
from job_match_agent.profile import Dropped, Extraction

STATS = CallStats(
    duration_s=31.24, prompt_tokens=1480, cached_prompt_tokens=402, output_tokens=96
)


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
    assert output.format_event(model_call) == (
        "[  12.3 s] model call 2 (gather): 10.0 s, 1500 prompt tokens "
        "(1200 cached), 25 output -> search_jobs, search_jobs"
    )
    assert output.format_event(no_call).endswith("-> no tool call")
    assert output.format_event(cut_off) == (
        "[  60.0 s] model call 4 (gather): 60.0 s, 3500 prompt tokens "
        "(3000 cached), 512 output -> cut off at the token limit"
    )
    assert output.format_event(StopEvent(elapsed_s=60.0, reason="cut_off")) == (
        "[  60.0 s] gathering stopped: cut_off"
    )
    assert output.format_event(tool_call) == (
        '[  12.5 s]   search_jobs {"what": "Koch", "where": "Kiel"}: error, 80 chars'
    )
    assert output.format_event(repeat_call) == (
        '[  12.5 s]   search_jobs {"what": "Koch", "where": "Kiel"}: repeat, 300 chars'
    )
    assert output.format_event(StopEvent(elapsed_s=30.0, reason="time_budget")) == (
        "[  30.0 s] gathering stopped: time_budget"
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
    assert output.format_event(search) == (
        '[   1.0 s] search "Python-Entwickler" in Kiel (25 km): 25 of 140'
    )
    failed = search.model_copy(update={"error": True, "results": 0, "total": 0})
    assert output.format_event(failed).endswith("(25 km): error")
    fetch = FetchEvent(
        elapsed_s=20.0,
        found=40,
        picked=30,
        read=30,
        failed=(),
        gone=(),
        not_read=0,
    )
    assert output.format_event(fetch) == "[  20.0 s] fetched 30 of 30 ads (40 found)"
    short = fetch.model_copy(update={"read": 18, "failed": ("1-S", "2-S")})
    short = short.model_copy(update={"not_read": 10})
    assert output.format_event(short) == (
        "[  20.0 s] fetched 18 of 30 ads (40 found), failed: 1-S, 2-S, "
        "10 not read (time budget)"
    )
    gone = short.model_copy(update={"gone": ("2-S",), "not_read": 0})
    assert output.format_event(gone) == (
        "[  20.0 s] fetched 18 of 30 ads (40 found), "
        "failed: 1-S, 2-S (this job ad no longer exists)"
    )
    prescore = PrescoreEvent(elapsed_s=20.0, ads=30, with_hits=12, best=6, skills=15)
    assert output.format_event(prescore) == (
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
    assert output.format_event(rating) == (
        "[  51.3 s] rating 2/5 1-S: 31.2 s, 1480 prompt tokens (402 cached), "
        "96 output -> partial"
    )
    suspect = rating.model_copy(update={"fit": "weak", "suspect": True})
    assert output.format_event(suspect).endswith("96 output -> weak (suspect)")
    skipped = RatingSkippedEvent(
        elapsed_s=51.3,
        index=2,
        count=5,
        ref="1-S",
        reason="cut off at the token limit",
        stats=STATS,
    )
    assert output.format_event(skipped).endswith(
        "96 output -> skipped: cut off at the token limit"
    )
    language = LanguageFilterEvent(elapsed_s=20.0, ads=29, hidden=18)
    assert output.format_event(language) == (
        "[  20.0 s] language filter: 18 of 29 ads hidden (language gap)"
    )
    stop = RatingStopEvent(elapsed_s=590.0, rated=3, count=5)
    assert output.format_event(stop) == (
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
        "gone": 0,
        "not_read": 0,
        "hidden_language": 0,
        "to_rate": 5,
        "rated": 5,
        "skipped": 0,
        "rating_stop": "done",
        "min_fit": None,
        "hidden_fit": 0,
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
            {"found": 29, "read": 29, "hidden_language": 18},
            "found 29, read 29, 18 hidden (language gap), rated 5",
        ),
        (
            {"min_fit": "partial", "hidden_fit": 2},
            "found 24, read 24, rated 5, 2 hidden (fit below partial)",
        ),
        ({"min_fit": "strong"}, "found 24, read 24, rated 5"),
        (
            {
                "rated": 3,
                "rating_stop": "time_budget",
                "min_fit": "strong",
                "hidden_fit": 1,
            },
            "found 24, read 24, rated 3 of 5, time budget, 1 hidden (fit below strong)",
        ),
        (
            {"read": 23, "failed": 1, "hidden_language": 3},
            "found 24, read 23 (1 failed), 3 hidden (language gap), rated 5",
        ),
        (
            {"found": 0, "read": 0, "to_rate": 0, "rated": 0},
            "found 0, read 0, rated 0",
        ),
    ],
)
def test_format_counts(changes: dict[str, Any], expected: str) -> None:
    assert output.format_counts(_counts(**changes)) == expected


def _item(
    languages: tuple[LanguageCheck, ...] = (), city: str | None = None
) -> RatedJob:
    return RatedJob(
        ref="1-S",
        title="Data Engineer",
        employer="Beispiel AG",
        city=city,
        link="https://www.arbeitsagentur.de/jobsuche/jobdetail/1-S",
        external_url=None,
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
    return MatchResult(
        counts=counts,
        jobs=jobs,
        unrated=(),
        hidden=(),
        hidden_by_fit=(),
        events=(),
        duration_s=1.0,
    )


def test_format_result() -> None:
    text = output.format_result(_result(_counts(rated=1, to_rate=1), (_item(),)))
    assert text == (f"found 24, read 24, rated 1\n\n{output.format_jobs([_item()])}")
    nothing = _counts(found=0, read=0, to_rate=0, rated=0)
    assert output.format_result(_result(nothing, ())).endswith("\n\nNo jobs found.")
    unread = _counts(read=0, failed=24, to_rate=0, rated=0)
    assert output.format_result(_result(unread, ())).endswith(
        "\n\nNo job ads could be read, so no job was rated."
    )
    skipped = _counts(rated=0, skipped=5)
    assert output.format_result(_result(skipped, ())).endswith("\n\nNo job was rated.")
    all_hidden = _counts(hidden_language=24, to_rate=0, rated=0)
    assert output.format_result(_result(all_hidden, ())) == (
        "found 24, read 24, 24 hidden (language gap), rated 0\n\n"
        "Every ad read has a language gap, so no job was rated."
    )
    below = _counts(min_fit="partial", hidden_fit=5)
    assert output.format_result(_result(below, ())) == (
        "found 24, read 24, rated 5, 5 hidden (fit below partial)\n\n"
        "No rated job is at least partial."
    )


def test_format_json() -> None:
    result = _result(_counts(rated=1, to_rate=1), (_item(),))
    assert output.format_json(result) == result.model_dump_json(indent=2)


# Each kind the JSON encoder leaves raw: DEL, a C1 control, the 8-bit CSI
# and a bidi override; C0 such as ESC the encoder escapes itself.
UNSAFE_TITLE = "Data\x7f Engineer\x85 \x9b31m\N{RIGHT-TO-LEFT OVERRIDE}x\x1b"


def test_format_json_escapes_what_the_encoder_leaves_raw() -> None:
    item = _item().model_copy(update={"title": UNSAFE_TITLE})
    result = _result(_counts(rated=1, to_rate=1), (item,))
    text = output.format_json(result)
    assert all(char.isprintable() or char in "\n" for char in text)
    assert r"Data\u007f Engineer\u0085 \u009b31m\u202ex\u001b" in text
    assert MatchResult.model_validate_json(text) == result


def test_format_profile_escapes_like_the_json() -> None:
    profile = sample_profile().model_copy(update={"city": "Kiel\x9b\u2066"})
    text = output.format_profile(profile)
    assert r'"city": "Kiel\u009b\u2066"' in text
    assert text.replace(r"\u009b\u2066", "") == sample_profile().model_dump_json(
        indent=2
    )


def test_escape_json_leaves_other_text_alone() -> None:
    text = '{"a": "Zürich – 東京 \\u0085\\n"}'
    assert output.escape_json(text) == text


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


LINK = "https://www.arbeitsagentur.de/jobsuche/jobdetail/1-S"


def test_a_block_with_every_line() -> None:
    long_title = "Frontend Entwickler (m/w/d) in Direktvermittlung, " * 3
    long_sentence = "Englischkenntnisse für " + "Kunden " * 30
    item = _item(
        (
            _check("C1", "gap", yours="B1"),
            _check(None, "unclear", language="English", sentence=long_sentence),
        ),
        city="Holtsee",
    ).model_copy(
        update={
            "title": long_title,
            "fit": "partial",
            "rating_suspect": True,
            "matched_skills": ("Vue 3", "JavaScript"),
            "missing_skills": ("Angular", "Spring"),
            "external_url": "https://example.org/jobs/1?utm=x",
        }
    )
    clipped = long_sentence[: output.UNCLEAR_SENTENCE_CHARS - 1] + "…"
    assert output.format_job(1, item).splitlines() == [
        f"1. partial?  skills 4/12  {long_title}",  # the title is never clipped
        "   Beispiel AG, Holtsee",
        "   matched: Vue 3, JavaScript",
        "   missing: Angular, Spring",
        "   languages: German C1: gap (you B1); English: unclear",
        f"     English: {clipped}",
        "   reason: Few overlaps.",
        f"   {LINK}",
        "   apply: https://example.org/jobs/1?utm=x",
    ]


def test_a_block_leaves_out_empty_lines() -> None:
    assert output.format_job(10, _item()).splitlines() == [
        "10. weak  skills 4/12  Data Engineer",
        "    Beispiel AG",
        "    reason: Few overlaps.",
        f"    {LINK}",
    ]


def test_jobs_are_blocks_apart_by_a_blank_line() -> None:
    text = output.format_jobs([_item(), _item()])
    assert text.split("\n\n") == [
        output.format_job(1, _item()),
        output.format_job(2, _item()),
    ]


@pytest.mark.parametrize(
    "url",
    [None, "", "javascript:alert(1)", "www.example.org/job", "http://[broken"],
)
def test_apply_only_for_http_urls(url: str | None) -> None:
    item = _item().model_copy(update={"external_url": url})
    assert "apply:" not in output.format_job(1, item)


def test_apply_for_an_upper_case_scheme() -> None:
    item = _item().model_copy(update={"external_url": "HTTP://example.org"})
    assert output.format_job(1, item).endswith("\n   apply: HTTP://example.org")


ESC = "\x1b[31m"
CSI = "\x9b2J"  # the 8-bit form of ESC [
RLO = "\N{RIGHT-TO-LEFT OVERRIDE}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Plain Ümläut – text", "Plain Ümläut – text"),
        (f"Koch{ESC}in", "Koch[31min"),
        (f"a{CSI}b", "a2Jb"),
        (f"evil{RLO}gpj.exe", "evilgpj.exe"),
        ("a\tb\nc\r\nd\x00e\x7f", "a b c  de"),
        ("\N{LEFT-TO-RIGHT ISOLATE}x\N{POP DIRECTIONAL ISOLATE}", "x"),
    ],
)
def test_clean(text: str, expected: str) -> None:
    assert output.clean(text) == expected


def test_a_block_prints_no_control_characters() -> None:
    """Every text from the BA or the model in a block goes through clean."""
    unsafe = f"{ESC}{CSI}{RLO}\x07"
    item = _item(
        (_check(None, "unclear", sentence=f"Deutsch{unsafe}"),), city=f"Kiel{unsafe}"
    ).model_copy(
        update={
            "title": f"Koch{unsafe} (m/w/d)",
            "employer": f"Beispiel{unsafe} AG",
            "matched_skills": (f"SQL{unsafe}",),
            "missing_skills": (f"Rust{unsafe}",),
            "reason": f"Few{unsafe} overlaps.",
            "link": f"{LINK}{unsafe}",
            "external_url": f"https://example.org/{unsafe}",
        }
    )
    block = output.format_job(1, item)
    for char in ("\x1b", "\x9b", RLO, "\x07"):
        assert char not in block
    assert "1. weak  skills 4/12  Koch[31m2J (m/w/d)" in block
    assert "apply: https://example.org/[31m2J" in block


def test_trace_lines_print_no_control_characters() -> None:
    search = SearchEvent(
        elapsed_s=1.0,
        what=f"Koch{ESC}",
        where=f"Kiel{CSI}",
        radius_km=25,
        results=0,
        total=0,
        error=True,
    )
    assert output.format_event(search) == (
        '[   1.0 s] search "Koch\\u001b[31m" in Kiel2J (25 km): error'
    )
    tool = ToolCallEvent(
        elapsed_s=1.0,
        step=1,
        name="search_jobs",
        arguments={"what": f"Koch{CSI}"},
        error=False,
        repeat=False,
        result_chars=10,
    )
    # json.dumps escapes C0 but not C1: clean removes the 8-bit CSI.
    assert output.format_event(tool) == (
        '[   1.0 s]   search_jobs {"what": "Koch2J"}: ok, 10 chars'
    )


def test_the_profile_call_line_prints_no_control_characters() -> None:
    extraction = Extraction(
        profile=sample_profile(),
        dropped=(
            Dropped(field="skills", value=f"Ru{ESC}st", reason="not in the CV"),
            Dropped(field="city", value=None, reason="too long"),
        ),
        duration_s=10.0,
        prompt_tokens=100,
        output_tokens=20,
    )
    assert output.format_extraction(extraction).splitlines() == [
        "profile call: 10.0 s, 100 prompt tokens, 20 output",
        'dropped skills "Ru[31mst": not in the CV',
        "dropped city: too long",
    ]


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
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
    assert output.format_languages(checks) == expected
