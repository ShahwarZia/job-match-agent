# job-match-agent

Job-match agent over the Bundesagentur für Arbeit Jobsuche API, built on
jobsuche-client and a local Ollama model.

## Commands
- Install: `uv sync`
- Lint: `uv run ruff check`
- Format: `uv run ruff format`
- Type check: `uv run mypy src tests`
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

## Privacy
- Never read, print, log or commit a real CV or anything under `data/`.
- Tests and demos use fictional data only.

## Tests
- Unit tests never touch the network or Ollama. Use `httpx.MockTransport` and recorded fixtures.
- Never edit a fixture to make a test pass.
