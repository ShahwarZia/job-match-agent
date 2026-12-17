"""One model's raw ratings: ``data/evals/rating/raw-MODEL.json``.

The file grows by one rating at a time, so a stopped run goes on where it
ended. It stays on this PC: it holds titles and the models' reasons. It also
records what it was measured with, so old and new ratings never mix.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Self

from pydantic import model_validator

from evals.files import DatasetError, load_file
from evals.rating.dataset import AdsFile
from evals.rating.scoring import ModelRating
from job_match_agent.base import _Frozen
from job_match_agent.llm.chat import JsonObject
from job_match_agent.pipeline.prescore import Prescored, prescore_ads
from job_match_agent.pipeline.rate import (
    RATING_NUM_PREDICT,
    CallStats,
    RatedJob,
    rating_prompt,
    rating_schema,
    rating_system_prompt,
)
from job_match_agent.profile.model import Profile

NUM_CTX = 8192


@dataclass(frozen=True)
class ModelSpec:
    name: str
    think: bool | None  # None leaves "think" out of the request


MODELS = (
    ModelSpec("llama3.2:3b", None),
    ModelSpec("granite4.1:3b", None),
    ModelSpec("qwen3.5:4b", False),
)


@dataclass(frozen=True)
class Task:
    """What every model gets: the real rating prompts of the frozen ads."""

    system: str
    schema: JsonObject
    items: tuple[Prescored, ...]
    skills: tuple[str, ...]

    @property
    def refs(self) -> list[str]:
        return [item.ad.ref for item in self.items]

    @property
    def sha256(self) -> str:
        """Changes with the ads, the profile, the prompts and the schema,
        which the system prompt contains."""
        digest = hashlib.sha256(self.system.encode("utf-8"))
        for item in self.items:
            # The description too: the prompt cuts it, the checks read it all.
            description = item.ad.details.description or ""
            for text in (item.ad.ref, rating_prompt(item), description):
                digest.update(b"\0" + text.encode("utf-8"))
        return digest.hexdigest()


def make_task(profile: Profile, ads: AdsFile) -> Task:
    schema = rating_schema(profile.skills)
    return Task(
        system=rating_system_prompt(profile, schema),
        schema=schema,
        items=tuple(prescore_ads([ad.to_fetched() for ad in ads.ads], profile.skills)),
        skills=tuple(profile.skills),
    )


class Conditions(_Frozen):
    """What a raw file was measured with."""

    model: str
    digest: str
    ollama_version: str
    cpu: str
    think: bool | None
    num_ctx: int = NUM_CTX
    num_predict: int = RATING_NUM_PREDICT
    task_sha256: str


class RawRating(_Frozen):
    """One reply: the checked rating, or why there is none."""

    ref: str
    job: RatedJob | None
    skipped: str | None  # never the reply text
    stats: CallStats

    @model_validator(mode="after")
    def _one_of_both(self) -> Self:
        if (self.job is None) == (self.skipped is None):
            raise ValueError("needs a job or a skip reason")
        return self

    def scored(self) -> ModelRating:
        """The part the scoring and the results need."""
        job = self.job
        if job is None:
            return ModelRating(self.ref, None, 0, 0, False, self.stats)
        return ModelRating(
            ref=self.ref,
            fit=job.fit,
            matched=len(job.matched_skills),
            missing=len(job.missing_skills),
            suspect=job.rating_suspect,
            stats=self.stats,
        )


class RawFile(_Frozen):
    conditions: Conditions
    started: date
    load_s: float  # loading the model, in no rating's time
    ratings: tuple[RawRating, ...] = ()

    def with_rating(self, rating: RawRating) -> Self:
        return self.model_copy(update={"ratings": (*self.ratings, rating)})

    def is_complete(self, refs: Sequence[str]) -> bool:
        return [rating.ref for rating in self.ratings] == list(refs)


def raw_path(folder: Path, model: str) -> Path:
    return folder / f"raw-{model.replace(':', '-')}.json"


def load_raw(path: Path, spec: ModelSpec, task: Task) -> RawFile | None:
    """The raw file of ``spec``, or None without one. Ratings of another
    task, other settings or another ad order are refused, never mixed in."""
    if not path.exists():
        return None
    raw = load_file(path, RawFile)
    found = raw.conditions
    expected = (spec.name, spec.think, NUM_CTX, RATING_NUM_PREDICT, task.sha256)
    if (
        found.model,
        found.think,
        found.num_ctx,
        found.num_predict,
        found.task_sha256,
    ) != expected:
        raise DatasetError(
            f"{path}: measured with other ads, prompts or settings; move the file "
            "away to measure this model again"
        )
    done = [rating.ref for rating in raw.ratings]
    if done != task.refs[: len(done)]:
        raise DatasetError(f"{path}: its ratings do not follow the order of the ads")
    return raw


def check_can_continue(path: Path, raw: RawFile, now: Conditions) -> None:
    """Raise unless the rest of a started file would be measured with the
    same model, Ollama and CPU."""
    if raw.conditions != now:
        raise DatasetError(
            f"{path}: started with another model digest, Ollama version or CPU; "
            "move the file away to measure this model again"
        )


def cpu_name(cpuinfo: str) -> str:
    """The CPU's name from the text of ``/proc/cpuinfo``."""
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name" and value.strip():
            return value.strip()
    return "unknown"
