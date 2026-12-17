"""Rate the frozen ads with every model and write the results.

    uv run python -m evals.rating.measure [--models NAME ...]

Needs data/evals/rating/ads.json and the finished evals/rating/labels.json.
Per model: unloads every other model, rates each ad with the tool's own
rating code, and saves data/evals/rating/raw-MODEL.json after each ad. A
finished model is skipped, and a stopped one goes on at the next ad, so just
run it again after an error or Ctrl-C.

Once all three models are finished it writes evals/rating/results.md and
results.json. Running it again then only builds these files again, without
Ollama. To measure a model again, move its raw file away.

OLLAMA_BASE_URL is read from the environment; the other settings are fixed
in ``raw.py``. Needs Ollama, so the user runs it, not Claude.

Exit codes: 0 done; 1 stopped, Ollama error, or a file is missing, invalid or
was measured under other conditions; 2 arguments.
"""

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from evals.files import DatasetError, replace_file
from evals.rating.dataset import (
    ADS_PATH,
    LABELS_PATH,
    SAMPLE_PROFILE,
    check_same_ads,
    load_ads,
    load_labels,
)
from evals.rating.ollama_admin import OllamaAdmin
from evals.rating.raw import (
    MODELS,
    NUM_CTX,
    Conditions,
    ModelSpec,
    RawFile,
    Task,
    check_can_continue,
    cpu_name,
    load_raw,
    make_task,
    raw_path,
)
from evals.rating.report import build_results, results_md
from evals.rating.run import measure_model
from job_match_agent.llm.ollama import DEFAULT_BASE_URL, OllamaChat, OllamaError
from job_match_agent.pipeline.rate import RATING_NUM_PREDICT
from job_match_agent.profile.model import ProfileError
from job_match_agent.profile.store import load_profile

RAW_FOLDER = ADS_PATH.parent
RESULTS_JSON = LABELS_PATH.with_name("results.json")
RESULTS_MD = LABELS_PATH.with_name("results.md")


async def _measure(todo: Sequence[ModelSpec], task: Task) -> None:
    base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)
    cpu = cpu_name(Path("/proc/cpuinfo").read_text(encoding="utf-8"))
    async with OllamaAdmin(base_url) as admin:
        version = await admin.version()
        digests = await admin.digests()
        for spec in todo:
            if spec.name not in digests:
                raise OllamaError(f"{spec.name} is missing. Run `ollama pull` for it")
        for spec in todo:
            path = raw_path(RAW_FOLDER, spec.name)
            started = load_raw(path, spec, task)
            conditions = Conditions(
                model=spec.name,
                digest=digests[spec.name],
                ollama_version=version,
                cpu=cpu,
                think=spec.think,
                task_sha256=task.sha256,
            )
            if started is not None:
                check_can_continue(path, started, conditions)

            def save(raw: RawFile, path: Path = path) -> None:
                replace_file(path, raw)

            async with OllamaChat(
                model=spec.name,
                base_url=base_url,
                num_ctx=NUM_CTX,
                num_predict=RATING_NUM_PREDICT,
                think=spec.think,
            ) as model:
                await measure_model(
                    admin,
                    model,
                    task,
                    conditions=conditions,
                    started=started,
                    today=date.today(),
                    save=save,
                    progress=lambda line: print(line, file=sys.stderr, flush=True),
                )


def _finished(spec: ModelSpec, task: Task) -> RawFile | None:
    raw = load_raw(raw_path(RAW_FOLDER, spec.name), spec, task)
    return raw if raw is not None and raw.is_complete(task.refs) else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="measure", description="Rate the frozen ads with every model."
    )
    names = [spec.name for spec in MODELS]
    parser.add_argument("--models", nargs="+", choices=names, default=names)
    args = parser.parse_args(argv)
    try:
        ads = load_ads(ADS_PATH)
        labels = load_labels(LABELS_PATH)
        check_same_ads(ads, labels)
        task = make_task(load_profile(SAMPLE_PROFILE), ads)
        todo = [
            spec
            for spec in MODELS
            if spec.name in args.models and _finished(spec, task) is None
        ]
        if todo:
            asyncio.run(_measure(todo, task))
        raws = [raw for spec in MODELS if (raw := _finished(spec, task)) is not None]
    except (DatasetError, OllamaError, ProfileError) as exc:
        print(f"measure: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped; run it again to go on at the next ad", file=sys.stderr)
        return 1
    if len(raws) < len(MODELS):
        print(f"{len(raws)} of {len(MODELS)} models finished, no results written yet")
        return 0
    replace_file(RESULTS_JSON, build_results(ads, labels, raws))
    RESULTS_MD.write_text(results_md(ads, labels, raws), encoding="utf-8")
    print(f"results written to {RESULTS_MD} and {RESULTS_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
