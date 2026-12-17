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
- Run (needs Ollama and the BA API; I run it myself): `uv run job-match match --profile samples/profile_sample.json "Python developer near Kiel"`
- Extract a profile (needs Ollama; I run it myself): `uv run job-match profile --cv samples/cv_sample.md --out data/sample_profile.json`. Never `data/profile.json`: that is my real profile.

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
- Python 3.14: everything is tested on 3.14, while uv 0.13 defaults to 3.15. Moving to 3.15 is a change of its own.
- jobsuche-client is pinned at tag `v0.1.0` via `[tool.uv.sources]`.
- Change neither without asking.

## Layout
One responsibility per file, under `src/job_match_agent/`. Each folder's `__init__.py` re-exports its public names (`from job_match_agent.agent import run_agent`); code inside `src/` imports from the defining module, tests from the package.
- `cli.py`: the `profile` and `match` commands only: read arguments, wire objects, print.
- `cv.py`: `read_cv` and `clean_text`.
- `schema.py`: shared schema helpers (`model_schema`, `strip_titles`, `compact_errors`).
- `llm/chat.py`: message types, `ToolSpec`, `ChatResult`, the `ChatModel` contract, `ReplyCutOffError`.
- `llm/ollama.py`: `OllamaChat`, `OllamaError`, `ContextOverflowError`.
- `tools/jobs.py`: `JobTools`: the two tools, their specs, per-run limits and `dispatch`.
- `tools/args.py`: tool names, argument models with their length limits, argument validation.
- `tools/notes.py`: the repeat notes and the next-step hint (`next_steps`).
- `tools/results.py`: result texts: compact JSON, `is_error_result`, BA error texts, `first_city`.
- `profile/model.py`: `Profile`, `ProfileDraft`, `Bounds`, `Dropped`, `ProfileError`.
- `profile/extract.py`: the extraction prompt, `profile_schema` and `extract_profile`.
- `profile/check.py`: `check_profile` and `normalize`.
- `profile/store.py`: `save_profile`, `load_profile`, `check_can_save`.
- `agent/loop.py`: `run_agent`, which reads as the run's steps, and `_run_tool_calls`.
- `agent/prompts.py`: the system message, `profile_text`, `TOOL_REMINDER` with `add_reminder`/`drop_reminder`, the report prompt, `default_request`.
- `agent/report.py`: report bounds, `report_schema`, the draft and item types, `parse_report`, the fact check `_check_facts`, `AgentError`.
- `agent/events.py`: the event types and `AgentResult`.
- `agent/limits.py`: `AgentLimits`, `DEFAULT_LIMITS`, `report_reserve_reached`.
- `agent/base.py`: `_Frozen`, the base of limits, events and report items.

## Ollama
- Ollama 0.40.x runs on Windows, CPU only. From WSL it is at `http://127.0.0.1:11434`.
- Short prompts take 10 to 20 s including model load; a 5,442-token prompt took about 105 s.
- Models: `llama3.2:3b`, `granite4.1:3b`, `qwen3.5:4b`. Send `think: false` for qwen3.5 (`OLLAMA_THINK=false`).
- Keep one model in RAM at a time. Unload with `POST /api/generate` `{"model": ..., "prompt": "", "keep_alive": 0}`.
- `OllamaChat` (`llm/ollama.py`) always sends `stream`, `truncate` and `shift` as false. A prompt longer than `num_ctx` then returns HTTP 400 "the prompt is longer than the context length ...", which becomes `ContextOverflowError`. With truncate false, a prompt above num_ctx/2 is accepted: 5,442 tokens of 8,192 were evaluated; the exact limit was not measured.
- A reply that hits `num_predict` (`done_reason` "length") raises `ReplyCutOffError`. It belongs to the `ChatModel` contract in `llm/chat.py`, not to `OllamaError`, and carries the call's duration and token counts, never the reply text.
- Every model decodes the same way: `temperature` 0 and `presence_penalty` 0 (qwen3.5's modelfile sets 1.5), so model comparisons stay fair.
- Templates: llama3.2 shows the tool list only inside the last user message; granite4.1 puts it into the system block after our system message; qwen3.5 renders in built-in Go code (`RENDERER qwen3.5`), not visible via `/api/show`.
- Configuration: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_THINK`. See `.env.example`, and load it with `uv run --env-file .env ...`.

## Recording Ollama fixtures
- `uv run python scripts/record_ollama_replies.py`, with Ollama running and all three models pulled. It takes several minutes.
- It overwrites `tests/fixtures/ollama/*.json`, so re-record only on purpose, for example after an Ollama upgrade. Then review the diff and adapt the client, never the fixtures.
- I run it myself. Claude does not run it.

## CV reader
- `read_cv` in `cv.py` picks the reader by suffix, in any case: `.md` and `.txt` (UTF-8; a BOM is dropped), `.pdf` and `.docx`. Any other suffix is a `CvError` that lists these four.
- PDF: pdfminer.six (MIT), `extract_text` with default layout settings. It keeps two columns apart and umlauts intact. DOCX: mammoth (BSD-2-Clause), `extract_raw_text`: one paragraph per line, a two-column table read cell by cell. Not markitdown (about 200 MB of onnxruntime and numpy for file-type detection we don't need; it flattens DOCX table cells into one line) and not Docling (torch with CUDA, 2.7 GB).
- Measured column gap: pdfminer kept two columns drawn row by row apart at 10 pt, but merged a sidebar line with a main line at 6 and 4 pt; at about 10 pt the result depends on which glyphs meet at the column edge. The fixture uses 24 pt, so the test checks our code, not pdfminer's tuning.
- Cleanup (`clean_text`, every format, in order): Unicode NFKC; drop pdfminer's "(cid:N)" placeholders; split lines at every line break (pdfminer's page-break form feed, `\r\n`, `\r`, Word's vertical tab); drop private-use characters (icon fonts) and control characters other than tab; strip trailing whitespace; collapse runs of blank lines into one, none at the start or end. The 8,000-character limit applies after cleanup.
- Caps: files are read up to 10 MB (one byte past the cap at most); PDFs up to 10 pages, counted from the page tree before any page is read; a DOCX may unpack to at most 50 MB (the sizes listed in the zip, which bound what zipfile returns). A PDF's compressed streams are not bounded: pdfminer has no setting for that.
- Errors: `CvError` names the path and the problem, never file content and never a parser's message. Cases: unsupported suffix, not found, not readable, larger than 10 MB, not UTF-8, PDF cannot be parsed, PDF password-protected, more than 10 pages, PDF without readable text (suggests exporting a text PDF or a DOCX), DOCX cannot be parsed (also a password-protected DOCX or an old .doc: both are OLE containers, not zips), DOCX unpacks to more than 50 MB, empty after cleanup, too long after cleanup.
- Deliberate exception to "unexpected exceptions propagate": `_parse` catches every exception around the parser calls only (both pdfminer calls, the zip check and mammoth), which work on the file's bytes in memory, so whatever they raise is about the file. Besides their own classes (`PDFSyntaxError`, `PSEOF`, `PDFPasswordIncorrect`, `zipfile.BadZipFile`, `ExpatError`), both raise built-in ones on damaged files (pdfminer: `ValueError`, `TypeError`, `AttributeError`, `AssertionError`; mammoth: `OSError`, `zlib.error`), and their messages can quote the file (pdfminer: `/b'trailerSECRET'`). `CvError` is raised `from None`, so no traceback carries the original.
- pdfminer logs warnings that quote raw PDF values; its `pdfminer` logger gets a `NullHandler` and `propagate = False`, so nothing reaches stderr or the root logger. Neither library calls `warnings.warn` with file content (pdfminer's one call is a fixed `DeprecationWarning`).
- Fixtures: `scripts/make_cv_fixtures.py` writes `tests/fixtures/cv/` (one- and two-column PDFs, a two-column DOCX, a PDF without text, a password-protected PDF) from the fictional Alex Muster, with umlauts. Regenerating gives byte-identical files with the locked versions (reportlab invariant mode, fixed DOCX core properties and zip times). It is offline and fictional, so Claude may run it. Never edit these fixtures by hand.
- mammoth ships no type hints: a mypy override for that module only. reportlab is checked through `types-reportlab`.

## Job tools
- Two tools: `search_jobs(what, where, radius_km)` and `get_job_details(ref)`, run by `JobTools` in `tools/jobs.py`.
- Each tool description states its per-run limit from the `JobTools` settings ("At most 2 calls per run."). Never put the calls left into a description: the specs must stay the same in every call, or the cached prompt prefix breaks for models that put tools into the system block.
- Privacy: the length limits (`what` ≤ 80, `where` ≤ 60 characters, in `tools/args.py`) keep CV text out of BA queries. Do not loosen them without asking.
- Per run: 2 searches, 4 details, 10 results per search, descriptions cut to 1,500 characters. Failed BA calls count toward the limits; invalid arguments and repeats do not.
- Unknown arguments are ignored with a "Note: ..." line; every other expected problem becomes an "Error: ..." tool result. Unexpected exceptions propagate.
- Repeats cost no BA call and no slot. A `search_jobs` call that matches an earlier successful search (`what` and `where` casefolded with whitespace collapsed, `radius_km` as validated), or a `get_job_details` call for a ref already fetched, gets a "Note: ..." that its result was returned earlier. A search that failed at the BA is not remembered, so trying it again reaches the BA and counts. `repeated_calls` counts repeats.
- Next steps (`tools/notes.py`; `JobTools._next_steps` passes its counters to `next_steps`): both repeat notes and both limit errors end with the calls still possible, on the same line. While detail slots remain: up to 5 refs never requested, in first-seen order. While search and detail slots both remain: "search with other words". Always: "or reply without a tool call". With neither option, one sentence says nothing more can be fetched in this run. A ref counts as requested where its details call is counted, so a ref whose call failed is not listed. Keep these texts short: they cost prompt tokens in every later call.
- Facts for the report and the language check come from `JobTools.details`, never from the model's output.
- `tests/fixtures/ba/` are byte-identical copies of jobsuche-client's recorded fixtures. Refresh them only by copying, never edit them.

## Agent loop
- `run_agent` in `agent/loop.py`. Limits (`agent/limits.py`): 6 model calls, the last one always the report call; a 600 s time budget, of which 120 s are reserved for the report.
- `run_agent` takes a `Profile`, never the CV. Messages: one system message with the instructions and the profile, identical in every call so Ollama caches it; then the request as a user message.
- The system message names the profile's search terms ("German first … Use one title per search."), the city with `radius_km` ("unless the request names another place"; without a city: "search where the request says"), and a `<profile>` block from `profile_text` (`agent/prompts.py`): lines Skills, Roles, Education and Languages, empty ones left out. Years read "2020 to 2022", "2022 to today", "until 2022" or "ongoing"; a language reads "German (B2)", or the name alone without a level.
- The report prompt asks for fit "judged against the profile".
- Gathering is a `for ... in range` loop. It stops with `model_done` (a reply without tool calls), `max_calls`, `time_budget` (only the report reserve is left) or `cut_off` (a reply hit `num_predict`). `time_budget` is checked by `report_reserve_reached`.
- The system prompt asks for one short sentence and no tool call once the model has enough. Our code never uses that text, and a long reply costs a minute or more on CPU.
- Before every further gathering call, one short user message reminds the model to call a tool or reply. llama3.2 needs it to see the tool list again. It is never sent before the report call. `add_reminder` adds it, `drop_reminder` removes it after a cut-off reply.
- A cut-off gathering reply ends gathering, not the run: the trace shows the call with its stats, its tool calls are lost and never run, the reminder sent before it is removed, and the report is made from what was fetched. A cut-off report reply raises `ReplyCutOffError`.
- The report covers exactly the fetched jobs. Its JSON schema (`report_schema` in `agent/report.py`) goes into `format` and into the prompt: `ref` is an `enum` of the fetched refs in fetch order, and the items array has `minItems` and `maxItems` equal to their number. Ollama turns `format` into a grammar, so the model can use only these refs (it could still repeat one). The prompt lists each job by ref and title.
- Without fetched details there is no report call: a `report_skipped` event, no items and `AgentResult.report_skipped`.
- Report bounds: at most `max_details` items, 5 skills of up to 20 characters per list, and a one-sentence reason of up to 100 characters, so the report fits `num_predict` 512. Longer values are cut in code, never rejected.
- Facts from code (`_check_facts` in `agent/report.py`): only items whose ref is in `JobTools.details` survive. Title, employer and city come from the BA. Dropped refs are recorded, and so are fetched refs without a kept item (`refs_missing`). Items are sorted by fit (strong, partial, weak), keeping the model's order within each level.
- Every step emits a typed event (`agent/events.py`: model call, tool call, stop, report skipped, report) with `elapsed_s`. A model call event carries `cut_off`. A tool call event carries `error` and `repeat` (answered from an earlier result, set when `JobTools.repeated_calls` rose during the dispatch). `OllamaError` propagates; an invalid report raises `AgentError` (from `parse_report`) with messages that leave out input values.
- Never put Pydantic models with docstrings or `type` aliases into schemas the model reads: docstrings become descriptions and `type` aliases become `$defs`.

## Profile
- `profile/`: data types in `model.py`, extraction in `extract.py`, the check in `check.py`, storage in `store.py`. How a match run uses the profile (`profile_text`, `default_request`) is in `agent/prompts.py`. The job seeker makes the profile once from the CV, reviews and edits it, and every match run uses it instead of the CV.
- Model `Profile` (Pydantic, frozen, unknown fields are an error because they are likely typos in a hand edit): `version` (1), `search_terms` (1 or more; German first, then English titles; not checked against the CV), `city` (or null), `radius_km` (0 to 100; set by code to 25, never extracted), `skills`, `roles` (`title`, `start_year`, `end_year`; years 1900 to 2100, null end means ongoing, start not after end), `education`, `languages` (`language`, `level` as written in the CV or null; PR 7 maps levels to CEFR). Never a name, contact details, address, date of birth, nationality or employer.
- Extraction (`profile/extract.py`): `extract_profile` makes one model call without tools. The system message holds the instructions and the cleaned CV; the user message holds the request and the schema. `profile_schema()` is built by hand, flat (no `$defs`), and also goes into `format`. The call runs with `PROFILE_NUM_PREDICT` 1024; match runs keep 512. The model's draft (`ProfileDraft`, unknown fields ignored) goes through the check. A cut-off reply raises `ReplyCutOffError`. A reply that is not valid JSON for the draft raises `ProfileError` "The model's profile is not valid: …", whose message leaves out input values. Neither error contains the reply text.
- Two sets of bounds (`Bounds`), count and characters per entry:

  | Field | Draft (`DRAFT_BOUNDS`) | Stored (`STORED_BOUNDS`) |
  |---|---|---|
  | search_terms | 6 × 40 | 10 × 60 |
  | city | 40 | 60 |
  | skills | 25 × 24 | 40 × 40 |
  | roles (title) | 6 × 50 | 10 × 80 |
  | education | 3 × 60 | 5 × 100 |
  | languages (name, level) | 4 × 20, 30 | 6 × 30, 40 |

  The draft bounds go into the schema and fit `num_predict` 1024: the pretty-printed worst case is 2,647 characters, about 880 tokens (estimated at 3 characters per token). The stored bounds limit hand edits: at most about 4,500 characters (1,500 tokens) of profile in a match prompt, less than the 8,000-character CV. A search term has at least 2 characters, like `search_jobs`' `what`.
- Facts from code (`profile/check.py`): `check_profile` compares every CV-derived entry with the CV after `normalize`: NFKC, dash variants (‐ ‑ ‒ – — −) to "-", typographic quotes to straight ones, casefold, whitespace including line breaks collapsed. An entry must occur as a whole phrase: `(?<!\w)` and `(?!\w)` around the escaped phrase, not `\b`, so "C++", "C#" and ".NET" match. Years must occur in the CV as four-digit numbers. Roles are checked as whole items (title and both years), and so are languages (name and level).
- Check order. Fields: search_terms, city, skills, roles, education, languages. Per entry: contact details ("@", "://", "www."), a legal form (search terms only), empty, too short, too long, not in the CV or a year problem, repeated, more than the count. Failing entries are dropped and listed as `dropped FIELD "VALUE": REASON`. The value is shown only for "not in the CV" and year problems, where it is the model's text; the other reasons may quote the CV, so they show no value. No search term left raises `ProfileError` "The model's profile has no usable search term".
- The extraction prompt translates only `search_terms`. Role titles, language names and levels stay exactly as written in the CV, in the CV's language: a live run had the model translate role titles and language names into German, and the check dropped all of them.
- Live runs also showed projects within a job listed as roles, employer and project names as search terms, and the mother tongue and lower degrees left out; the prompt now asks for employments with their years, job titles only, every language and every degree.
- Search terms with a company legal form as a whole word (GmbH, AG, KG, e.V., Ltd, Inc, LLC) are dropped as "looks like an employer", without the value. Not SE: it is also in "Java SE". Only search terms are checked this way.
- Limit of the check: it proves that each value occurs in the CV, not that a level belongs to its language or that years belong to their role. "Englisch C2" passes when the CV has "Englisch" and "C2" anywhere. PR 7 reads language levels from the CV in code.
- Storage (`profile/store.py`): `save_profile` writes UTF-8 JSON, indented by 2, umlauts kept, with a final newline, and creates missing folders. Default path `data/profile.json`. Without `force`, an existing file is never replaced (`check_can_save`: "a profile exists already and may hold your edits; use --force to replace it"). The JSON goes first to a temporary file in the same folder (`.NAME.*.tmp`), is flushed and fsynced, then replaces the target with `os.replace`; on any `OSError` the temporary file is removed and the old profile stays as it was ("cannot write the file (REASON)"), so a full disk never destroys an edited profile.
- Loading: `load_profile` validates against the stored bounds. Every error names the path: "no profile yet; run job-match profile --cv FILE first", "cannot read the file (REASON)", "not UTF-8 text", or the Pydantic errors as `field: problem` without input values (for example "roles.0.title: String should have at most 80 characters").
- `samples/profile_sample.json` is written by hand for the fictional Alex Muster, in exactly the saved format; a test checks that its CV-derived entries pass the check against `samples/cv_sample.md`.

## CLI
- Two subcommands; the old form `job-match --cv PATH REQUEST` is gone and fails with "argument COMMAND: invalid choice" (exit 2).
- `job-match profile --cv PATH [--out PATH] [--force] [--model NAME]`. The CV is `.md`, `.txt`, `.pdf` or `.docx` with at most 8,000 characters after cleanup. `--out` defaults to `data/profile.json`. An existing `--out` without `--force` is refused before the CV is read or the model is built; with `--force` the file is replaced only after a successful extraction. Output: one stderr line for the call ("profile call: 10.0 s, 100 prompt tokens, 20 output"), the dropped entries, "profile saved to PATH; review and edit it, then run job-match match", and the profile JSON on stdout.
- `profile` exit codes: 0 saved; 1 Ollama error, context overflow ("Shorten the CV or raise OLLAMA_NUM_CTX."), cut-off reply, invalid profile, no search term, write failure; 2 arguments, CV file, `OLLAMA_*` values, a profile that exists without `--force`.
- `job-match match [--profile PATH] [--model NAME] [--json] [REQUEST]`. `--profile` defaults to `data/profile.json`. Without REQUEST, the request is built from the profile: "Find jobs as A, B, C or D in Kiel." Without REQUEST and without a city: "PATH: the profile has no city; add one or give a REQUEST" (exit 2).
- `match` event lines go to stderr as they happen; a tool line ends in `ok`, `error` or `repeat`. A cut-off model call ends in "cut off at the token limit"; the report line names the dropped and the missing refs; a skipped report gets "report skipped: no job details were fetched".
- The report goes to stdout as a table, or as JSON with `--json`. A skipped report prints "No job details were fetched, so no job was rated." and never "No matching jobs found.", because the search may have found jobs.
- `match` exit codes: 0 success, also after a cut-off gathering call; 1 runtime error (Ollama, context overflow ("Shorten the profile or raise OLLAMA_NUM_CTX."), a cut-off report reply, invalid report, or every BA call of the run failed); 2 usage error (arguments, an empty REQUEST, a missing or invalid profile, no city without a REQUEST, `OLLAMA_*` values).
- `_make_model(name, num_predict)` in `cli.py` is the one model factory: 1024 for `profile`, 512 for `match`.
- The CV text is never printed by either command, not even in error messages.
- Tests use `FakeModel` and `FakeClock` from `tests/fakes.py`; they never start Ollama or reach the BA.

## Privacy
- Never read, print, log or commit a real CV or anything under `data/`.
- Tests and demos use fictional data only.
- The CV reaches the model once, in the extraction call of `job-match profile`. Match runs see only the profile: no name, no contact details, no employer. A test runs `profile` then `match` and checks that no match prompt contains the sample CV's email or employer.

## Tests
- Unit tests never touch the network or Ollama. Use `httpx.MockTransport` and recorded fixtures.
- Never edit a fixture to make a test pass.
