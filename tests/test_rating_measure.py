"""Measuring one model: Ollama's admin calls, the raw file and the run."""

import json
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import httpx
import pytest
from fakes import (
    FakeClock,
    FakeModel,
    cut_off_reply,
    rating_reply,
    reply,
    sample_profile,
)
from pydantic import JsonValue, ValidationError

from evals.files import DatasetError, replace_file
from evals.rating.dataset import AdsFile, FrozenAd
from evals.rating.ollama_admin import UNLOAD_CHECKS, OllamaAdmin
from evals.rating.raw import (
    MODELS,
    NUM_CTX,
    Conditions,
    ModelSpec,
    RawFile,
    RawRating,
    Task,
    check_can_continue,
    cpu_name,
    load_raw,
    make_task,
    raw_path,
)
from evals.rating.run import measure_model
from evals.rating.scoring import ModelRating
from job_match_agent.llm import ChatResult, OllamaError, SystemMessage
from job_match_agent.pipeline import CallStats, rating_system_prompt

TODAY = date(2026, 12, 17)
SPEC = MODELS[0]
BASE_URL = "http://ollama.invalid"


def _ads(*refs: str, description: str = "Wir suchen Python und Go.") -> AdsFile:
    return AdsFile(
        frozen=TODAY,
        queries=(),
        ads=tuple(
            FrozenAd(
                ref=ref,
                title="Python Developer",
                employer="Beispiel GmbH",
                city="Kiel",
                description=description,
            )
            for ref in refs
        ),
    )


def _task(*refs: str) -> Task:
    return make_task(sample_profile(), _ads(*refs))


def _conditions(task: Task, **changes: JsonValue) -> Conditions:
    fields: dict[str, JsonValue] = {
        "model": SPEC.name,
        "digest": "abc",
        "ollama_version": "0.40.22",
        "cpu": "Test CPU",
        "think": SPEC.think,
        "task_sha256": task.sha256,
    }
    return Conditions.model_validate(fields | changes)


class FakeOllama:
    """Ollama's admin endpoints, with the models in RAM as state."""

    def __init__(self, loaded: Sequence[str] = (), *, stuck: bool = False) -> None:
        self.loaded = list(loaded)
        self.stuck = stuck
        self.posted: list[JsonValue] = []
        self.slept: list[float] = []

    def admin(self) -> OllamaAdmin:
        async def sleep(seconds: float) -> None:
            self.slept.append(seconds)

        transport = httpx.MockTransport(self._answer)
        return OllamaAdmin(BASE_URL, transport=transport, sleep=sleep)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.22"})
        if request.url.path == "/api/tags":
            models = [{"name": SPEC.name, "digest": "abc", "size": 1}]
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/ps":
            running = [{"name": name, "digest": "x"} for name in self.loaded]
            return httpx.Response(200, json={"models": running})
        body = json.loads(request.content)
        self.posted.append(body)
        if body.get("keep_alive") != 0:
            self.loaded.append(body["model"])
        elif not self.stuck:
            self.loaded.remove(body["model"])
        return httpx.Response(200, json={"done": True})


# Ollama's admin calls


@pytest.mark.anyio
async def test_admin_reads_version_and_digests() -> None:
    async with FakeOllama().admin() as admin:
        assert await admin.version() == "0.40.22"
        assert await admin.digests() == {SPEC.name: "abc"}


@pytest.mark.anyio
async def test_admin_loads_and_unloads() -> None:
    ollama = FakeOllama(["other:1b"])
    async with ollama.admin() as admin:
        await admin.unload_all()
        assert ollama.loaded == []
        await admin.load(SPEC.name, NUM_CTX)
    assert ollama.loaded == [SPEC.name]
    assert ollama.posted == [
        {"model": "other:1b", "prompt": "", "keep_alive": 0},
        {"model": SPEC.name, "options": {"num_ctx": 8192}},
    ]


@pytest.mark.anyio
async def test_a_model_that_stays_loaded_is_an_error() -> None:
    ollama = FakeOllama(["other:1b"], stuck=True)
    async with ollama.admin() as admin:
        with pytest.raises(OllamaError, match="still loaded"):
            await admin.unload_all()
    assert ollama.slept == [1.0] * UNLOAD_CHECKS


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (_refuse, r"No response from Ollama for /api/version \(ConnectError\)"),
        (lambda _: httpx.Response(500), "HTTP 500 from Ollama for /api/version"),
        (lambda _: httpx.Response(200, json={}), "Invalid reply from Ollama"),
    ],
)
@pytest.mark.anyio
async def test_admin_errors(
    answer: Callable[[httpx.Request], httpx.Response], message: str
) -> None:
    transport = httpx.MockTransport(answer)
    async with OllamaAdmin(BASE_URL, transport=transport) as admin:
        with pytest.raises(OllamaError, match=message):
            await admin.version()


# The task


def test_the_task_uses_the_real_prompts() -> None:
    task = _task("A", "B")
    assert task.refs == ["A", "B"]
    assert task.system == rating_system_prompt(sample_profile(), task.schema)
    assert task.skills == sample_profile().skills


def test_the_task_hash_follows_the_ads() -> None:
    profile = sample_profile()
    assert _task("A").sha256 == _task("A").sha256
    long = make_task(profile, _ads("A", description="x" * 4000))
    longer = make_task(profile, _ads("A", description="x" * 4001))  # same prompt
    assert len({_task("A").sha256, long.sha256, longer.sha256}) == 3


def test_models() -> None:
    assert [(spec.name, spec.think) for spec in MODELS] == [
        ("llama3.2:3b", None),
        ("granite4.1:3b", None),
        ("qwen3.5:4b", False),
    ]


# The run


async def _run(
    ollama: FakeOllama,
    model: FakeModel,
    task: Task,
    started: RawFile | None = None,
) -> tuple[list[RawFile], list[str]]:
    saved: list[RawFile] = []
    lines: list[str] = []
    async with ollama.admin() as admin:
        result = await measure_model(
            admin,
            model,
            task,
            conditions=_conditions(task),
            started=started,
            today=TODAY,
            save=saved.append,
            progress=lines.append,
            clock=FakeClock(),
        )
    assert result == (saved[-1] if saved else started)
    return saved, lines


@pytest.mark.anyio
async def test_every_ad_is_rated_and_saved_at_once() -> None:
    ollama = FakeOllama(["other:1b"])
    task = _task("A", "B", "C")
    model = FakeModel(
        [
            rating_reply("strong", matched=["Python"], missing=["Go"]),
            cut_off_reply(),
            reply("no JSON"),
        ]
    )
    saved, lines = await _run(ollama, model, task)

    assert [len(raw.ratings) for raw in saved] == [1, 2, 3]
    raw = saved[-1]
    assert raw.is_complete(task.refs)
    assert not saved[0].is_complete(task.refs)
    assert (raw.conditions, raw.started) == (_conditions(task), TODAY)
    first, second, third = raw.ratings
    assert first.job is not None
    assert (first.job.fit, first.job.missing_skills) == ("strong", ("Go",))
    assert second.skipped == "cut off at the token limit"
    assert third.skipped is not None
    assert third.skipped.startswith("invalid reply")
    assert lines[:3] == [
        "llama3.2:3b: loaded in 0.0 s",
        "llama3.2:3b 1/3 A: 10.0 s -> strong",
        "llama3.2:3b 2/3 B: 10.0 s -> skipped: cut off at the token limit",
    ]
    assert ollama.loaded == []
    # The calls are those of the tool: system prompt, schema, no tools.
    assert model.received[0].messages[0] == SystemMessage(content=task.system)
    assert model.received[0].response_format == task.schema


@pytest.mark.anyio
async def test_a_stopped_run_goes_on_at_the_next_ad(tmp_path: Path) -> None:
    task = _task("A", "B", "C")
    path = raw_path(tmp_path, SPEC.name)
    script: list[ChatResult | Exception] = [rating_reply("weak"), OllamaError("down")]
    async with FakeOllama().admin() as admin:
        with pytest.raises(OllamaError, match="down"):
            await measure_model(
                admin,
                FakeModel(script),
                task,
                conditions=_conditions(task),
                started=None,
                today=TODAY,
                save=lambda raw: replace_file(path, raw),
                progress=lambda line: None,
            )
    started = load_raw(path, SPEC, task)
    assert started is not None
    assert [rating.ref for rating in started.ratings] == ["A"]

    model = FakeModel([rating_reply("strong"), rating_reply("partial")])
    saved, lines = await _run(FakeOllama(), model, task, started)
    assert saved[-1].is_complete(task.refs)
    assert saved[-1].ratings[0] == started.ratings[0]
    assert lines[1].startswith("llama3.2:3b 2/3 B: ")


# The raw file


STATS = CallStats(
    duration_s=10, prompt_tokens=100, cached_prompt_tokens=50, output_tokens=20
)


def _skipped(ref: str) -> RawRating:
    return RawRating(ref=ref, job=None, skipped="invalid reply", stats=STATS)


def _raw(task: Task, *refs: str) -> RawFile:
    return RawFile(
        conditions=_conditions(task),
        started=TODAY,
        load_s=4,
        ratings=tuple(_skipped(ref) for ref in refs),
    )


def test_raw_path_has_no_colon() -> None:
    assert raw_path(Path("x"), "llama3.2:3b") == Path("x/raw-llama3.2-3b.json")


def test_no_raw_file_yet(tmp_path: Path) -> None:
    assert load_raw(tmp_path / "raw.json", SPEC, _task("A")) is None


def test_ratings_of_another_task_or_setting_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"
    task = _task("A", "B")
    replace_file(path, _raw(task, "A"))
    assert load_raw(path, SPEC, task) == _raw(task, "A")
    for spec, other in (
        (SPEC, _task("A", "C")),
        (ModelSpec(SPEC.name, False), task),
        (MODELS[1], task),
    ):
        with pytest.raises(DatasetError, match="other ads, prompts or settings"):
            load_raw(path, spec, other)


def test_ratings_out_of_order_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"
    task = _task("A", "B")
    replace_file(path, _raw(task, "B"))
    with pytest.raises(DatasetError, match="order of the ads"):
        load_raw(path, SPEC, task)


def test_a_started_file_needs_the_same_ollama(tmp_path: Path) -> None:
    task = _task("A", "B")
    raw = _raw(task, "A")
    check_can_continue(tmp_path, raw, _conditions(task))
    for changes in ({"digest": "new"}, {"ollama_version": "1"}, {"cpu": "other"}):
        with pytest.raises(DatasetError, match="another model digest"):
            check_can_continue(tmp_path, raw, _conditions(task, **changes))


def test_a_raw_rating_is_a_job_or_a_skip() -> None:
    with pytest.raises(ValidationError, match="needs a job or a skip reason"):
        RawRating(ref="A", job=None, skipped=None, stats=STATS)


@pytest.mark.anyio
async def test_scored_keeps_counts_and_flags() -> None:
    task = _task("A")
    # SQL is a profile skill and Rust is not in the ad: both contradict.
    script = [rating_reply("weak", matched=["Python"], missing=["SQL", "Rust", "Go"])]
    saved, _ = await _run(FakeOllama(), FakeModel(script), task)
    [rating] = saved[-1].ratings
    assert rating.scored() == ModelRating("A", "weak", 1, 1, True, rating.stats)
    assert _skipped("A").scored() == ModelRating("A", None, 0, 0, False, STATS)


def test_cpu_name() -> None:
    text = "processor\t: 0\nmodel name\t: Beispiel 5 5500U\nmodel name\t: other\n"
    assert cpu_name(text) == "Beispiel 5 5500U"
    assert cpu_name("processor: 0\nmodel name:\n") == "unknown"
