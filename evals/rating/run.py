"""Rating every frozen ad with one model, with the tool's own rating code."""

import time
from collections.abc import Callable
from datetime import date

from evals.rating.ollama_admin import OllamaAdmin
from evals.rating.raw import NUM_CTX, Conditions, RawFile, RawRating, Task
from job_match_agent.llm.chat import ChatModel
from job_match_agent.pipeline.rate import Skipped, rate_job


async def measure_model(
    admin: OllamaAdmin,
    model: ChatModel,
    task: Task,
    *,
    conditions: Conditions,
    started: RawFile | None,
    today: date,
    save: Callable[[RawFile], None],
    progress: Callable[[str], None],
    clock: Callable[[], float] = time.monotonic,
) -> RawFile:
    """Rate the ads that ``started`` does not hold yet, saving after each.

    Only this model is loaded meanwhile, and loading it counts in no
    rating. ``OllamaError`` propagates; what is saved stays.
    """
    await admin.unload_all()
    before = clock()
    await admin.load(conditions.model, NUM_CTX)
    load_s = clock() - before
    progress(f"{conditions.model}: loaded in {load_s:.1f} s")
    raw = started or RawFile(conditions=conditions, started=today, load_s=load_s)
    done = len(raw.ratings)
    for number, item in enumerate(task.items[done:], start=done + 1):
        result = await rate_job(model, task.system, task.schema, item, task.skills)
        if isinstance(result, Skipped):
            rating = RawRating(
                ref=item.ad.ref, job=None, skipped=result.reason, stats=result.stats
            )
            outcome = f"skipped: {result.reason}"
        else:
            rating = RawRating(
                ref=item.ad.ref, job=result.job, skipped=None, stats=result.stats
            )
            outcome = result.job.fit
        raw = raw.with_rating(rating)
        save(raw)
        progress(
            f"{conditions.model} {number}/{len(task.items)} {item.ad.ref}: "
            f"{result.stats.duration_s:.1f} s -> {outcome}"
        )
    await admin.unload_all()
    return raw
