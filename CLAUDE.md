# job-match-agent

Job-match agent over the Bundesagentur für Arbeit Jobsuche API, built on
jobsuche-client and a local Ollama model.

## Commands
- Install: `uv sync`
- Lint: `uv run ruff check`
- Format: `uv run ruff format`
- Type check: `uv run mypy src tests scripts`
- Tests: `uv run pytest`
- Coverage: `uv run pytest --cov=job_match_agent --cov-branch --cov-report=term-missing --cov-fail-under=100`

## Workflow rules
- Propose a plan before editing files. Wait for my approval.
- After every change run `ruff check`, `ruff format`, `mypy` and `pytest`. All must pass.
- Never commit, push or open PRs. Leave changes uncommitted and suggest one commit message per logical change.
- Do not add dependencies without asking.
- Type hints on every function (mypy strict). No `Any` without a comment explaining why.
- Edit files with the edit tool, never with shell scripts.
- Every loop and retry is bounded (`for ... in range`).
- Every HTTP or model call has an explicit timeout.

## Pinned on purpose
- Python 3.14: uv 0.13 defaults to 3.15, and markitdown supports Python only up to 3.14.
- jobsuche-client is pinned at tag `v0.1.0` via `[tool.uv.sources]`.
- Change neither without asking.

## Ollama
- Ollama 0.40.x runs on Windows, CPU only. From WSL it is at `http://127.0.0.1:11434`.
- Short prompts take 10 to 20 s including model load; a 5,442-token prompt took about 105 s.
- Models: `llama3.2:3b`, `granite4.1:3b`, `qwen3.5:4b`. Send `think: false` for qwen3.5 (`OLLAMA_THINK=false`).
- Keep one model in RAM at a time. Unload with `POST /api/generate` `{"model": ..., "prompt": "", "keep_alive": 0}`.
- `OllamaChat` always sends `stream`, `truncate` and `shift` as false. A prompt longer than `num_ctx` then returns HTTP 400 "the prompt is longer than the context length ...", which becomes `ContextOverflowError`. With truncate false, a prompt above num_ctx/2 is accepted: 5,442 tokens of 8,192 were evaluated; the exact limit was not measured.
- Configuration: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_THINK`. See `.env.example`, and load it with `uv run --env-file .env ...`.

## Recording Ollama fixtures
- `uv run python scripts/record_ollama_replies.py`, with Ollama running and all three models pulled. It takes several minutes.
- It overwrites `tests/fixtures/ollama/*.json`, so re-record only on purpose, for example after an Ollama upgrade. Then review the diff and adapt the client, never the fixtures.
- I run it myself. Claude does not run it.

## Job tools
- Two tools: `search_jobs(what, where, radius_km)` and `get_job_details(ref)` in `tools.py`.
- Privacy: the length limits (`what` ≤ 80, `where` ≤ 60 characters) keep CV text out of BA queries. Do not loosen them without asking.
- Per run: 2 searches, 4 details, 10 results per search, descriptions cut to 1,500 characters. Failed BA calls count toward the limits; invalid arguments do not.
- Unknown arguments are ignored with a "Note: ..." line; every other expected problem becomes an "Error: ..." tool result. Unexpected exceptions propagate.
- Facts for the report and the language check come from `JobTools.details`, never from the model's output.
- `tests/fixtures/ba/` are byte-identical copies of jobsuche-client's recorded fixtures. Refresh them only by copying, never edit them.

## Privacy
- Never read, print, log or commit a real CV or anything under `data/`.
- Tests and demos use fictional data only.

## Tests
- Unit tests never touch the network or Ollama. Use `httpx.MockTransport` and recorded fixtures.
- Never edit a fixture to make a test pass.
