# job-match-agent

Job-match agent over the Bundesagentur für Arbeit Jobsuche API, built on
jobsuche-client and a local Ollama model.

## Commands
- Install: `uv sync`
- Lint: `uv run ruff check`
- Format: `uv run ruff format`
- Type check: `uv run mypy src tests scripts evals`
- Tests: `uv run pytest`
- Coverage: `uv run pytest --cov=job_match_agent --cov=evals --cov-branch --cov-report=term-missing --cov-fail-under=100`
- Run (needs Ollama and the BA API; I run it myself): profile mode `uv run job-match match --profile samples/profile_sample.json`, request mode `uv run job-match match --profile samples/profile_sample.json "Python developer near Kiel"`.
- Extract a profile (needs Ollama; I run it myself): `uv run job-match profile --cv samples/cv_sample.md --out data/sample_profile.json`. Never `data/profile.json`: that is my real profile.
- Measure the language parser: `uv run python -m evals.language.measure --set dev`. Claude runs it with `--set dev` only; `--set holdout` and `--results` are mine.
- Check a language label file: `uv run python -m evals.language.check_labels evals/language/dev.json`. Claude runs it on `dev.json` only.
- Collect language sentences (needs the BA; I run it myself): `uv run python -m evals.language.collect`; a new holdout alone: `uv run python -m evals.language.collect --holdout-only`.
- Rating eval, all run by me, never by Claude: `uv run python -m evals.rating.freeze_ads` (BA), `uv run python -m evals.rating.check_labels`, `uv run python -m evals.rating.measure` (Ollama). While it measures, run no tests or other heavy work: it distorts the times.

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
One responsibility per file, under `src/job_match_agent/`. Each folder's `__init__.py` re-exports its public names (`from job_match_agent.pipeline import run_match`); code inside `src/` imports from the defining module, tests from the package.
- `cli.py`: the `profile` and `match` commands only: read arguments, wire objects, print, exit codes.
- `output.py`: the text of everything the commands print: the profile call line, trace lines, the counts line, job blocks, the match and profile JSON; `clean` for text from the BA or the model, `escape_json` for JSON.
- `base.py`: `_Frozen`, the base of the limits, events and results of a match run, and of the language checks.
- `board.py`: `JobBoard`, the protocol for the BA's `search` and `details`; `JobsucheClient` satisfies it, tests pass `FakeBoard`.
- `budget.py`: `Budget`, the run's clock and time budget, shared by the agent and the pipeline.
- `text.py`: `normalize` and whole-phrase matching (`phrase_pattern`, `PhraseMatcher`), for the profile check, the pre-score and the rating checks.
- `cv.py`: `read_cv` and `clean_text`.
- `schema.py`: shared schema helpers (`model_schema`, `strip_titles`, `error_lines`, `compact_errors`).
- `llm/chat.py`: message types, `ToolSpec`, `ChatResult`, the `ChatModel` contract, `ReplyCutOffError`.
- `llm/ollama.py`: `OllamaChat`, `OllamaError`, `ContextOverflowError`.
- `tools/search.py`: `SearchTools`: the one tool `search_jobs`, its spec, limit and `dispatch`.
- `tools/args.py`: the tool name, `SearchJobsArgs` with its length limits, argument validation.
- `tools/notes.py`: the repeat note and the next-step hint (`search_next_steps`).
- `tools/results.py`: result texts: compact JSON, `is_error_result`, BA error texts, `first_city`, `job_city`.
- `profile/model.py`: `Profile`, `ProfileDraft`, `Bounds`, `Dropped`, `ProfileError`.
- `profile/extract.py`: the extraction prompt, `profile_schema` and `extract_profile`.
- `profile/check.py`: `check_profile` and `CvText`.
- `profile/store.py`: `save_profile`, `load_profile`, `check_can_save`.
- `agent/loop.py`: `gather`, request mode's search loop, and `_run_tool_calls`.
- `agent/prompts.py`: the gather system message, `TOOL_REMINDER` with `add_reminder`, `profile_text`.
- `agent/events.py`: the model call, tool call and stop events (`GatherEvent`), `StopReason`.
- `agent/limits.py`: `AgentLimits` (model calls, tool reminder).
- `pipeline/run.py`: `run_match`, which reads as the run's steps.
- `pipeline/search.py`: profile mode's searches (`profile_searches`, `run_searches`).
- `pipeline/fetch.py`: `pick_refs` (round-robin, cap), `found_refs`, `ref_places`, `fetch_ads`, `NOT_FOUND`.
- `pipeline/prescore.py`: `Prescore`, `prescore_ads`, `top`, `ad_text`.
- `pipeline/rate.py`: rating bounds, `rating_schema`, the system and job prompts, `rate_job`, the checks (`check_missing`, `is_suspect`), `RatedJob`.
- `pipeline/filters.py`: `MatchFilters`, `NO_FILTERS`, `MinFit`, `has_required_gap`, `is_below_fit`.
- `pipeline/links.py`: `ba_link`, the BA detail page of a ref.
- `pipeline/events.py`: the run's events (`MatchEvent`), `Counts`, `UnratedJob`, `MatchResult`.
- `pipeline/limits.py`: `MatchLimits`, `DEFAULT_MATCH_LIMITS`, `MAX_RATE`.
- `language/names.py`: the 15 languages, their German stems and English names, `broad_languages`, `language_from_name`.
- `language/levels.py`: CEFR levels, the wording table, `level_from_text`.
- `language/layout.py`: repairing an ad's layout before it is split: `join_wrapped_lines`, the fixed `SECTION_HEADINGS`, `split_glued`; the bullet and heading patterns.
- `language/sentences.py`: `split_sentences`.
- `language/tokens.py`: `normalize`, `tokenize` and the fixed word lists.
- `language/mentions.py`: which words name a language, and language groups (`find_groups`).
- `language/binding.py`: binding a level to a group, before it (the bridge) or after it (`MAX_AFTER`, `MAX_BRACKET`, `MAX_MODES`).
- `language/ad.py`: clauses, optional words and negations, merging; `sentence_requirements`, `ad_requirements`.
- `language/check.py`: `LanguageCheck`, `profile_levels`, `verdict`, `check_languages`.
- `language/` never imports from `agent/`, `tools/` or `pipeline/`. `agent/` never imports from `pipeline/`; `pipeline/` imports from all of them.

`evals/` holds the experiments that measure the tool, one folder each with its scripts, labels and generated results; it is not shipped, and `src/` never imports from it. Run its scripts from the repo root with `python -m`. The entry scripts (arguments, clients, printing) are listed by name under `omit` in `pyproject.toml`; every other module counts toward the 100% coverage, so no number is computed in an entry script. Tests import from the defining module (`from evals.language.dataset import score`).
- `evals/files.py`: `DatasetError` (one problem per line in `lines()`), `load_file`, `write_new` (never replaces a file), `replace_file` (in one step).
- `evals/pace.py`: `PacedBoard`, a `JobBoard` asked at most once per second.
- `evals/language/labels.py`: the label file format, `load_labels`, `describe`.
- `evals/language/scoring.py`: `score`, `measure` (through `ad_requirements`), `tally`.
- `evals/language/collection.py`: the personal-data filter, `collect` with `is_holdout`, and a new holdout alone (`lookup_employers`, `HoldoutCollector`, `collect_holdout`); `collection_json`.
- `evals/language/report.py`: `count_set` and `results_md` (a set without a file gets an empty row), from counts only.
- `evals/language/collect.py`, `check_labels.py`, `measure.py`: the entry scripts.
- `evals/rating/dataset.py`: the paths, the formats of `ads.json` and `labels.json`, `load_ads`, `load_labels`, `check_same_ads`.
- `evals/rating/freeze.py`: the searches, `fetch_pool`, `pick_even`, `freeze`.
- `evals/rating/scoring.py`: `code_fit` with its thresholds, `baseline_fit`, `wilson`, `score_fits`, `score_model`.
- `evals/rating/ollama_admin.py`: `OllamaAdmin`: version, digests, load, unload.
- `evals/rating/raw.py`: `MODELS`, the `Task` every model gets, the raw file format and its checks.
- `evals/rating/run.py`: `measure_model`, one model over all ads.
- `evals/rating/report.py`: `build_results` (`results.json`) and `results_md`.
- `evals/rating/freeze_ads.py`, `check_labels.py`, `measure.py`: the entry scripts.

## Ollama
- Ollama 0.40.x runs on Windows, CPU only. From WSL it is at `http://127.0.0.1:11434`.
- Short prompts take 10 to 20 s including model load; a 5,442-token prompt took about 105 s.
- Models: `qwen3.5:4b` (the default, `DEFAULT_MODEL`), `granite4.1:3b`, `llama3.2:3b`. The rating eval chose it: 34 of 50 labels agreed and no strong ad was judged weak or the reverse, against 29 for granite4.1 and 24 for llama3.2, as many as always answering weak (`evals/rating/results.md`). It measured rating only, not profile extraction or request mode.
- Thinking is off: without `OLLAMA_THINK`, `from_env` sends `think: false` for every model (`DEFAULT_THINK`). Leaving `think` out makes Ollama turn thinking on for models that can think. `false` is safe for models that cannot (llama3.2, granite4.1); only `true` is refused for them, with HTTP 400 "does not support thinking". Read in Ollama's `server/routes.go` (`ChatHandler`, 0.40.22 and 0.40.23), not recorded: the fixtures send `think` only to qwen3.5. `OllamaChat` itself still leaves `think` out when built with None, as the rating eval does for the other two models.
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

## Match run
- Hybrid: the model works only where judgment helps (turning a request into searches, rating one job); code does everything else. Live runs of the old agent read 2 to 3 of 10+ jobs found, put the city into the search term, rated a Java job strong for a Python profile and credited an ad's own requirements to the CV.
- `run_match` in `pipeline/run.py` takes a `Profile`, never the CV, and runs these steps:
  1. Searches. Profile mode (no REQUEST): code searches the first 4 search terms as stored (German first), each with the profile's city and `radius_km`, 25 results each; no model call; it needs a city. Request mode: `gather` (see "Request mode").
  2. Fetch every ad found (`pipeline/fetch.py`): refs deduplicated, at most 30, taken round-robin across the searches (the first of each, then the second of each, ...) so one search term cannot fill the cap; one after another; a failure is counted by its ref, never retried beyond the client's own retries. A 404 (`NOT_FOUND`) means the ad was taken down: it counts as failed and as `gone`, shows as "this job ad no longer exists", and is no BA error of the run. Each ref remembers the place of the first search that found it (`ref_places`). Descriptions stay untrimmed.
- City shown: for an ad with several locations, the one whose city equals the search place after `normalize` (`job_city` in `tools/results.py`), else the first (`first_city`). It applies to the list the model sees in request mode, the rating prompt and every job in the result; the rating eval's frozen ads have no place, so its prompts are unchanged.
  3. Pre-score every ad (`pipeline/prescore.py`): the profile skills that occur in title plus description as whole phrases (`text.py`, the profile check's `normalize` and lookarounds), each counted once; the score is the number of hits. The language check runs on every fetched ad. With `hide_language_gaps`, ads with a required gap leave the pool here.
  4. Rate the top N of the pool by pre-score (ties keep the round-robin BA order), one model call each (see "Rating"); N from `--rate`, 1 to 10, default 5.
  5. Order: fit (strong, partial, weak), then pre-score. With `min_fit`, rated jobs below it are hidden here.
- Filters (`MatchFilters` in `pipeline/filters.py`; both off by default):
  - `hide_language_gaps` hides an ad with at least one requirement whose verdict is gap and that is not optional, also when the language is not in the profile. Unclear requirements and optional gaps stay. It acts before rating, so the top N comes from the ads left.
  - `min_fit` (partial or strong; weak would hide nothing) hides rated jobs with a lower fit, never a suspect rating, whose fit may rest on a misread ad. It acts after rating, so it saves no model call, and no further ad is rated in place of a hidden one.
- Limits (`MatchLimits`): a 600 s time budget for the whole run (`Budget`), 4 profile searches, 25 results per search, 30 ads, `rate` 5; request mode 3 model calls, 2 searches, 10 results shown to the model. Every step checks the budget before it starts something new: searches and fetches stop when it is spent (ads left are counted as not read), and a rating starts only while the time left is more than the last rating call took, so a run ends at most one call past its budget. When rating stops early, the jobs rated so far are reported with the stop reason.
- Expected time of a default profile-mode run on the CPU with qwen3.5:4b. Measured in the rating eval: model load 7 s, one rating 27 s (medians: about 1,080 prompt tokens, 119 of them cached, and 60 output tokens; llama3.2 and granite4.1 have about 400 cached). Assumed: searches and 25 to 30 ad fetches 10 to 35 s (0.3 to 1 s per BA call). In total about 150 to 180 s with 5 ratings, 290 to 310 s with `--rate 10`. Request mode adds 2 to 3 gather calls; their time with qwen3.5 is not measured.
- BA failures never stop the run; the CLI fails only if every BA call of the run failed, not counting ads that are gone (a run whose every details call is a 404 exits 0). `OllamaError` propagates. A rating reply that is cut off or invalid skips that job, never the run.
- Events (`pipeline/events.py`, each with `elapsed_s`): search (profile mode), the gather events (request mode), fetch summary (found, picked, read, failed refs, gone refs, not read), pre-score summary (ads, ads with a hit, best score, profile skills), language filter (ads, hidden; only with `hide_language_gaps`), one per rating call (index of count, ref, duration, prompt, cached and output tokens, fit, suspect), rating skipped (with the reason, never the reply text) and rating stop (time budget).
- `MatchResult`: `counts` (mode, BA calls and errors (failed minus gone), found, read, failed, gone, not read, `hidden_language`, to rate, rated (jobs hidden by fit included), skipped, rating stop, `min_fit`, `hidden_fit`), `jobs` (rated and shown, ordered), `unrated` (ads that could have been rated, by pre-score, facts from code only: title, employer, city, links, pre-score, languages), `hidden` (ads with a required language gap, same fields as `unrated`, by pre-score), `hidden_by_fit` (rated jobs below `min_fit`, with the whole rating), `events`, `duration_s`. Every ad read is in exactly one of the four lists.
- Links, from code: `link` is always the BA detail page, `https://www.arbeitsagentur.de/jobsuche/jobdetail/REF` with the ref percent-quoted (`ba_link`); `external_url` is the BA's `externeURL` as given, or null. Every job in the four lists has both.
- `tests/fixtures/ba/` are byte-identical copies of jobsuche-client's recorded fixtures. Refresh them only by copying, never edit them.

## Request mode
- `gather` in `agent/loop.py`: the model turns the REQUEST into searches and nothing else; every job found is fetched and rated by the run afterwards. Limits (`AgentLimits`): 3 model calls; the run's `Budget`.
- One tool, `search_jobs(what, where, radius_km)`, run by `SearchTools` in `tools/search.py`. A search asks the BA for 25 jobs and keeps all of them for the run (`SearchTools.results`); the model sees the first 10 as `{total, jobs: [{title, employer, city}]}`, without refs, which it no longer needs. At most 2 searches per run.
- The tool description states the limit from the settings ("At most 2 calls per run."). Never put the calls left into a description: the specs must stay the same in every call, or the cached prompt prefix breaks for models that put tools into the system block.
- Privacy: the length limits (`what` ≤ 80, `where` ≤ 60 characters, in `tools/args.py`) keep CV text out of BA queries. Do not loosen them without asking.
- `what` must not name the place: when `where` occurs in `what` as a whole phrase (normalized), the call gets "Error: what must not name the place. …" and reaches no BA. Live runs searched "Softwareentwickler Kiel".
- Failed BA calls count toward the limit; invalid arguments and repeats do not. Unknown arguments are ignored with a "Note: ..." line; every other expected problem becomes an "Error: ..." tool result; an unknown tool (also `get_job_details`) is an error. Unexpected exceptions propagate.
- Repeats cost no BA call and no slot: a search that matches an earlier successful one (`what` and `where` casefolded with whitespace collapsed, `radius_km` as validated) gets a "Note: ..." that its results were returned earlier. A search that failed at the BA is not remembered, so trying it again reaches the BA and counts. `repeated_calls` counts repeats.
- Next steps (`search_next_steps` in `tools/notes.py`): the repeat note and the limit error end with "Next: search with other words, or reply without a tool call." while a search is left, else "No more searches are possible in this run, so reply without a tool call." Keep these texts short: they cost prompt tokens in every later call.
- Messages: one system message (`gather_system_prompt`) with the instructions and the profile, identical in every call so Ollama caches it; then the request as a user message. It names the search terms as examples ("what: one job title or skill per search, never a place. German first, for example: …"), the place ("where: Kiel with radius_km 25, unless the request names another place"; without a city: "the place the request names"), and a `<profile>` block from `profile_text` (`agent/prompts.py`): lines Skills, Roles, Education and Languages, empty ones left out. Years read "2020 to 2022", "2022 to today", "until 2022" or "ongoing"; a language reads "German (B2)", or the name alone without a level. The same `profile_text` goes into the rating prompt.
- The loop is `for ... in range`. It stops with `model_done` (a reply without tool calls), `max_calls`, `time_budget` (checked before every call) or `cut_off` (a reply hit `num_predict`: the trace shows the call with its stats, its tool calls are lost and never run, and the run goes on with the searches done). The prompt asks for one short sentence and no tool call once the searches cover the request; our code never uses that text.
- Before every further call, one short user message (`TOOL_REMINDER`, added by `add_reminder`) reminds the model to call a tool or reply. llama3.2 needs it to see the tool list again.
- Events (`agent/events.py`): model call (with `cut_off`), tool call (with `error` and `repeat`, set when `SearchTools.repeated_calls` rose during the dispatch), stop.

## Rating
- `rate_job` in `pipeline/rate.py`: one model call per job, without tools. The system message (`rating_system_prompt`) holds the instructions, the schema and `profile_text`; it is identical for every job of a run, so Ollama caches it. The user message (`rating_prompt`) holds only the job: title, employer, city ("not given" without one) and the description cut to 3,000 characters (with "…"). `format` gets the schema on every call.
- The prompt: fit is strong if the profile covers the ad's main requirements, partial if some, weak if few; a job built on another main technology or trade than the profile's is weak, even with a similar title. matched_skills are profile skills the ad asks for, possibly named differently ("Projektmanagement" for "project management"); missing_skills are skills the ad requires that are not in the profile, never a profile skill; the reason is one short sentence in English. A live run read missing_skills inverted (profile skills the ad does not ask for, with a German reason) and rated the job weak on that reading.
- Schema (`rating_schema`, built by hand, flat): `fit` (strong, partial, weak); `matched_skills`, at most 5, each an `enum` of the profile's skills exactly as stored (repeats removed), so the model cannot name a skill the profile lacks; without profile skills an array with `maxItems` 0; `missing_skills`, at most 5 strings of up to 20 characters; `reason`, up to 160 characters (the grammar would cut mid-word at 100). All four required.
- Bounds, so a reply fits `num_predict` 256 (`RATING_NUM_PREDICT`): the worst case (5 matched skills of 40 characters as stored, 5 missing of 20, a 160-character reason) is 557 characters of compact JSON, 630 pretty-printed, about 210 tokens at 3 characters per token (estimated, not measured; a test keeps it at most 256).
- Facts from code: title, employer and city come from the BA; matched skills are kept only if they are profile skills, each once; a missing skill is cut to 20 characters and dropped unless it occurs in the title or ad text as a whole phrase (normalized) and is not a profile skill (normalized); the drops are counted per job (`missing_dropped`, repeats included). The reason is cut to 100 characters at a word boundary, with "…".
- Suspect ratings (`check_missing`, `is_suspect`): repeats (normalized, after the cut) and empty entries are removed first and count for neither side. A rating is suspect (`RatedJob.rating_suspect`) when at least 2 of the distinct missing skills, and more than half of them, were dropped as contradictions: a profile skill, or not in the ad. Repeats alone never make a rating suspect. The flag changes neither the fit nor the order, but `min_fit` never hides a suspect rating; the job's block shows "weak?", the trace line ends in "(suspect)".
- A cut-off reply skips the job ("cut off at the token limit"); a reply that is not valid JSON for the draft skips it ("invalid reply: field: problem", without input values). Both carry the call's stats, never the reply text.
- Never put Pydantic models with docstrings or `type` aliases into schemas the model reads: docstrings become descriptions and `type` aliases become `$defs`.

## Profile
- `profile/`: data types in `model.py`, extraction in `extract.py`, the check in `check.py`, storage in `store.py`. How a match run shows the profile to the model (`profile_text`) is in `agent/prompts.py`; profile mode searches its first search terms in its city (`pipeline/search.py`), and the pre-score and rating use its skills. The job seeker makes the profile once from the CV, reviews and edits it, and every match run uses it instead of the CV.
- Model `Profile` (Pydantic, frozen, unknown fields are an error because they are likely typos in a hand edit): `version` (1), `search_terms` (1 or more; German first, then English titles; not checked against the CV), `city` (or null), `radius_km` (0 to 100; set by code to 25, never extracted), `skills`, `roles` (`title`, `start_year`, `end_year`; years 1900 to 2100, null end means ongoing, start not after end), `education`, `languages` (`language`, `level` as written in the CV or null; the language check maps the level text to CEFR, see "Language check"). Never a name, contact details, address, date of birth, nationality or employer.
- Extraction (`profile/extract.py`): `extract_profile` makes one model call without tools. The system message holds the instructions and the cleaned CV; the user message holds the request and the schema. `profile_schema()` is built by hand, flat (no `$defs`), and also goes into `format`. The call runs with `PROFILE_NUM_PREDICT` 1024; match runs use 256 (`RATING_NUM_PREDICT`). The model's draft (`ProfileDraft`, unknown fields ignored) goes through the check. A cut-off reply raises `ReplyCutOffError`. A reply that is not valid JSON for the draft raises `ProfileError` "The model's profile is not valid: …", whose message leaves out input values. Neither error contains the reply text.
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
- Facts from code (`profile/check.py`): `check_profile` compares every CV-derived entry with the CV after `normalize` (`text.py`): NFKC, dash variants (‐ ‑ ‒ – — −) to "-", typographic quotes to straight ones, casefold, whitespace including line breaks collapsed. An entry must occur as a whole phrase: `(?<!\w)` and `(?!\w)` around the escaped phrase, not `\b`, so "C++", "C#" and ".NET" match. Years must occur in the CV as four-digit numbers. Roles are checked as whole items (title and both years), and so are languages (name and level).
- Check order. Fields: search_terms, city, skills, roles, education, languages. Per entry: contact details ("@", "://", "www."), a legal form (search terms only), empty, too short, too long, not in the CV or a year problem, repeated, more than the count. Failing entries are dropped and listed as `dropped FIELD "VALUE": REASON`. The value is shown only for "not in the CV" and year problems, where it is the model's text; the other reasons may quote the CV, so they show no value. No search term left raises `ProfileError` "The model's profile has no usable search term".
- The extraction prompt translates only `search_terms`. Role titles, language names and levels stay exactly as written in the CV, in the CV's language: a live run had the model translate role titles and language names into German, and the check dropped all of them.
- Live runs also showed projects within a job listed as roles, employer and project names as search terms, and the mother tongue and lower degrees left out; the prompt now asks for employments with their years, job titles only, every language and every degree.
- Search terms with a company legal form as a whole word (GmbH, AG, KG, e.V., Ltd, Inc, LLC) are dropped as "looks like an employer", without the value. Not SE: it is also in "Java SE". Only search terms are checked this way.
- Limit of the check: it proves that each value occurs in the CV, not that a level belongs to its language or that years belong to their role. "Englisch C2" passes when the CV has "Englisch" and "C2" anywhere. The language check reads levels from the profile's level text, never from the CV, so the job seeker's review of the profile is what makes them right.
- Storage (`profile/store.py`): `save_profile` writes UTF-8 JSON, indented by 2, umlauts kept, with a final newline, and creates missing folders. Default path `data/profile.json`. Without `force`, an existing file is never replaced (`check_can_save`: "a profile exists already and may hold your edits; use --force to replace it"). The JSON goes first to a temporary file in the same folder (`.NAME.*.tmp`), is flushed and fsynced, then replaces the target with `os.replace`; on any `OSError` the temporary file is removed and the old profile stays as it was ("cannot write the file (REASON)"), so a full disk never destroys an edited profile.
- Loading: `load_profile` validates against the stored bounds. Every error names the path: "no profile yet; run job-match profile --cv FILE first", "cannot read the file (REASON)", "not UTF-8 text", or the Pydantic errors as `field: problem` without input values (for example "roles.0.title: String should have at most 80 characters").
- `samples/profile_sample.json` is written by hand for the fictional Alex Muster, in exactly the saved format; a test checks that its CV-derived entries pass the check against `samples/cv_sample.md`.

## Language check
- For every fetched ad, rated or not, code decides whether the ad asks for a language level above the job seeker's (step 3 of the match run). No model call, no event of its own; the rating schema and prompts know nothing of it, and it never changes a fit. Hiding ads with a required gap is the run's job (`hide_language_gaps`, see "Match run").
- Levels A1 < A2 < B1 < B2 < C1 < C2. The wording table (`WORDINGS` in `language/levels.py`) is an assumption, not an official mapping; adjective endings (e, en, er, es, em) count:

  | Level | Wordings |
  |---|---|
  | A2 | Grundkenntnisse, Basiskenntnisse, erste Kenntnisse; basic |
  | B2 | gut; good |
  | C1 | sehr gut, fließend (fliessend), hervorragend, ausgezeichnet; very good, fluent, fluently, fluency |
  | C2 | verhandlungssicher, Muttersprache, muttersprachlich, Muttersprachler(in), Muttersprachniveau, Muttersprachenniveau; business fluent, native, mother tongue |

  An explicit code beats the wording ("Sehr gute Deutschkenntnisse (mindestens B2)" is B2). Of several codes, or of a range, the lowest counts ("B2/C1", "gute bis sehr gute" are B2). Anything else is unclear; a level is never guessed.
- Layout (`language/layout.py`), before the split, every step linear:
  - Hard wraps: a line is joined with the next when it has at least 40 characters (`MIN_WRAPPED_CHARS`), is no "#" heading, does not end in ".", "!", "?", ":" or ";" (closing brackets and quotes ignored), the next line is not blank, a heading mark, a bullet or a known section heading, and the line's last word or the next line's first word starts lowercase. The lowercase rule keeps bullet-less lists apart ("Sehr gute Deutsch- und Englischkenntnisse" / "Französisch von Vorteil").
  - Glued headings: a line is split before a heading from the fixed `SECTION_HEADINGS` (Benefits, Ihre Vorteile, Von Vorteil, aber kein Muss, Was wir bieten, Das bringst du mit, Ihr Profil, What we offer, …) when it starts uppercase as a whole phrase after a space, and after a lowercase "von Vorteil", "wünschenswert", "ein Plus" or "a plus" directly followed by a capitalized word ("SAP von Vorteil Gute Deutschkenntnisse"). A split needs a letter before it, so a heading mark or bullet is never left alone.
- Ads: the untrimmed `description`, split by `split_sentences`; each sentence is normalised (NFKC, dashes U+2010 to U+2015 and U+2212 to "-", soft hyphen removed, whitespace collapsed) and tokenized in one regex pass over fixed word lists (`language/tokens.py`). Ad text is untrusted: no pattern backtracks, every scan has a fixed limit, and tests run 100,000-character lines in under 1 s.
- Mentions (`language/mentions.py`): a German stem names a language inside a "-kenntnisse" compound, as the noun ("Deutsch", "Fachenglisch", "Hochdeutsch") or as an adjective before "Sprach-" ("deutscher Sprache"); a stem followed by "land" never counts. "Deutsche Bahn", "deutschen Markt", "Deutschkurs" and "deutschsprachig" name no requirement. An English name ("German") counts with "language", "languages", "skills", "knowledge" or "speaker(s)" after it, or when a level binds to it: "a German company" names none.
- Groups: languages joined directly by "und", "sowie", "als auch", "and", "as well as", "/", "&", "oder", "bzw." or "or", or a hanging hyphen ("Deutsch- und Englischkenntnisse"), with only "in", an article or the member's own level between ("Deutsch- und gute Englischkenntnisse"). A comma joins only in a list that such a word closes ("Englisch, Polnisch oder Russisch"), and only before it: "A und B, C oder D" is two groups. At most 8 members. Members share the level before the first member and the levels after the last, unless a member has its own. "oder", "bzw." or "or" make every member unclear.
- Binding (`language/binding.py`): a level binds only directly before a group, across one fixed bridge (`LEVEL [schriftlich/mündlich/written/spoken/oral/verbal] [Kenntnisse/Sprachkenntnisse/Kommunikationsfähigkeit(en)/kommunikative Fähigkeiten/knowledge/skills/communication skills] [in/of/the/der/die] [modes] LANGUAGE`), or directly after it, read while the words fit: "in Wort und Schrift", qualifiers (mindestens, mind., min., at least, auf, dem, einem, Niveau, Sprachniveau, level, als), codes, wordings, ranges, "/", ":" and a bracket of at most 16 tokens. After a comma it continues only with a qualifier or an optional word. Reading stops at the first other word, so a glued heading is never read for its level. A level directly before a language belongs to that language, not the one before it. A code not next to a language never binds ("Führerschein Klasse C1").
- Per language: the lowest required code, else the lowest required wording, else unclear. A level marked by an optional word directly before it, or in its bracket's comma part ("(mindestens B2, idealerweise C1)"), gives a second requirement, optional. That optional word does not mark the clause.
- Clauses end at ",", ";" and ":", but not at a list comma inside a group. An optional word in the clause (von Vorteil, wünschenswert, idealerweise, gerne, ein Plus, Pluspunkt, a plus, nice to have) makes a requirement optional; a negation (nicht, kein*, keinerlei, ohne, not, no, without) makes it unclear.
- Merging, within a sentence and across the ad: drop an unclear requirement when the same language has a known level with the same optional flag; drop exact repeats (language, level, optional); keep ad order. A requirement's sentence is cut to 300 characters.
- Comparison (`language/check.py`): profile names in German or English map to one language (`language_from_name`); the level text maps by the rules above (`level_from_text`); a language listed twice counts with its highest known level; unknown names are skipped. Verdicts: ok if your level is at least the required one, or is C2; gap if the required level is known and yours is lower or the language is not in the profile; unclear otherwise. Optional requirements get verdicts too, marked optional.
- Blind spots:
  - The measured number covers only sentences that name one of the 15 languages; "Sprachkenntnisse: C1" or a language outside the list is never seen.
  - Optional words and negations count for the whole clause. Only headings from the fixed list and the four phrase-final optional words are split off; other text glued on without punctuation still shares the clause, so a "gerne" in an unknown glued heading marks the requirement optional.
  - Requirements under an optional heading ("Von Vorteil, aber kein Muss:" followed by lines) are not marked optional: the heading is split off, not carried over.
  - Hard wraps are joined only where a lowercase word meets the break: a wrap between two capitalized words still splits a requirement (level and language in different sentences, so unclear, or an optional word lost). A line ending in a lowercase word, such as an email address, is joined with the next line, and the personal-data filter of `collect` then drops both.
  - Forms outside the fixed lists are not read: "Deutschniveau", "deutschsprachig", "Ausdrucksvermögen", "command of", a coordination with other words between the languages ("Deutsch in Wort und Schrift und Englisch").
  - An English name without a head word or a bound level is not a requirement.
  - The wording table is an assumption, and "Gute Kommunikationsfähigkeiten in Deutsch" reads the level of the skill as the level of the language.

## Language dataset
- `evals/language/dev.json` and `evals/language/holdout.json`: real sentences from BA ads that name a language. Dev is labeled by me; on 2026-12-18 the old holdout (15 sentences, measured once) became part of dev. The new holdout (25 sentences, 36 labels) was collected on 2026-12-18 with `--holdout-only` after the parser fix, labeled by Claude in a separate chat and committed by me. Without `holdout.json`, results.md shows an empty holdout row. Each entry: `id` (start of the sentence's SHA-256), `ref`, `sentence`, `labels` (`language`, `level` A1 to C2 or "unclear", `optional`), in sentence order; two labels of one language pair in order. The labeling rules are in the docstring of `evals/language/collect.py`.
- Collection (`collect`): about 40 ads from 10 queries, Germany-wide, at most one BA request per second; sentences that the broad match finds; personal data dropped (email, web address, phone numbers, and Tel, Telefon, Phone, Mobil, Handy, Fax as whole words); repeats dropped across both files. The split goes by a stable hash of the employer (`is_holdout`, about one in three), so one employer's template sentences stay in one file. The script refuses to overwrite either file.
- A new holdout alone (`--holdout-only`, `collect_holdout`): writes only `holdout.json` next to an existing `dev.json` and refuses to overwrite it. It first looks up the employer of each distinct dev ref at the BA (`lookup_employers`; a 404 or other failure leaves that employer unknown, and the counts are printed). Then it searches the same queries, never fetches a dev ref, skips ads of dev's employers (they do not use up a query's share), and keeps sentences not in dev (compared after NFKC, casefold and collapsed whitespace), without personal data or repeats, until 25 are kept (`--sentences`) or 80 ads were read (`--ads`).
- Loading (`load_labels`) is strict: no null, no unknown language, level or field, unique ids. Errors name the path and field, never a sentence.
- Scoring (`score`), per sentence and language, labels and found requirements paired in order: correct (same level, "unclear" included, and same optional flag); unclear (found unclear where the label has a level, or found unclear without a label); missed (a label left over); wrong (everything else). `test_dev_has_no_wrong` asserts zero wrong on dev.
- Results, 2026-12-18 (`results.md`), scored through `ad_requirements`, so the layout repair applies:
  - Dev (with the old holdout): 74 sentences, 104 labels; correct 102, unclear 2, missed 1, wrong 0. Before the layout fix it was 100, 2, 1, 2: the 2 wrong were headings glued into the requirement. The parser was built on dev, so this number is fitted.
  - Holdout (new, measured once): 25 sentences, 36 labels; correct 27, unclear 5, missed 3, wrong 2. The old holdout, before the fix, had 14 of 18 correct and 2 wrong: a similar correct share (75% against 78%) and fewer wrong (2 of 36 against 2 of 18), on different sentences and too few labels to call it an improvement.
- `evals/language/results.md`: the counts of both sets, never a sentence. Generated by `measure --results`, which I run; regenerate it after a parser change, never edit it by hand. Claude may read it.
- Never open `evals/language/holdout.json` (the new one) and never run anything that reads it. Never edit `dev.json` or `holdout.json`: only I label them (merging the old holdout into dev was the one exception, on my request). A word known only from holdout never goes into the word lists, tests or this file. The old holdout's sentences are dev now and may be used like any dev sentence.

## Rating eval
- Question: which model (llama3.2:3b, granite4.1:3b, qwen3.5:4b with think false), if any, judges fit better than a trivial baseline and a fit computed in code, and how fast each is. It measures the rating prompt and code as they are; never tune them on these ads.
- Ads (`freeze_ads`): the sample profile's 5 search terms in Kiel, Hamburg, Berlin and München, 25 results each; up to 150 ads with a description, round-robin, each text once; ranked by pre-score; 50 picked at evenly spaced ranks, at most 3 per employer. A failed search or too few ads writes nothing. `data/evals/rating/ads.json` holds the texts and stays on this PC.
- Labels: `evals/rating/labels.json` has ref, title and one fit per ad. Claude labels in a separate chat, I review and commit. The labeling rules are in the docstring of `evals/rating/freeze_ads.py`. Both files are sorted by ref and hold no pre-score, so the labeler sees no ranking. No label changes after a result is known. `freeze_ads` never overwrites either file; `measure` refuses to start until every ad has a label.
- Code fit (`scoring.py`), from a rating's checked lists: coverage = matched / (matched + missing kept). Strong: coverage at least 70% and at least 3 matched; partial: at least 40% and at least 1 matched; else weak. The thresholds are an assumption, fixed on 2026-12-17 before any run; never change them because of a result. Dropped missing skills count for neither side, so 3 matched and only dropped missing skills is strong.
- Baseline: always the most common label; a tie goes to the stronger fit.
- Scores, for each model's fit and the code fit from its lists: agreement over all ads with a 95% Wilson interval (a cut-off or invalid reply is a miss), weak judged strong and strong judged weak, and a 3x3 matrix of the valid replies; per model also the valid and suspect counts, and median and total seconds and tokens over all calls.
- Run (`measure`): one model in RAM at a time, loaded before its first rating so no rating's time includes the load; the real `rating_system_prompt` and `rate_job`; num_ctx 8192 and num_predict 256 fixed in code, only `OLLAMA_BASE_URL` comes from the environment.
- Raw files: `data/evals/rating/raw-MODEL.json`, saved after each ad; run the script again to go on after a stop, and finished models are skipped. A raw file made with other ads, prompts or settings is refused, and so is continuing one with another model digest, Ollama version or CPU. To measure a model again, move its raw file away.
- Results: `evals/rating/results.md` and `results.json`, written once all three models are finished; running `measure` again then rebuilds them without Ollama. Never edit them by hand. They hold refs, labels, fits, counts, flags, times and tokens: no ad text, no skill, no reason.
- After a change to the rating prompt, schema, `profile_text` or the sample profile the raw files no longer match, so `measure` refuses them: the committed results then describe the old version. A change to the checks in code (`check_missing`, `is_suspect`) is not noticed: the raw files hold checked lists, so move them away and measure again.
- Claude never opens `evals/rating/labels.json`, `evals/rating/results.json` (it holds every label) or anything under `data/`; `results.md` is fine. Tests use fictional ads and labels.

## CLI
- Two subcommands; the old form `job-match --cv PATH REQUEST` is gone and fails with "argument COMMAND: invalid choice" (exit 2).
- `job-match profile --cv PATH [--out PATH] [--force] [--model NAME]`. The CV is `.md`, `.txt`, `.pdf` or `.docx` with at most 8,000 characters after cleanup. `--out` defaults to `data/profile.json`. An existing `--out` without `--force` is refused before the CV is read or the model is built; with `--force` the file is replaced only after a successful extraction. Output: one stderr line for the call ("profile call: 10.0 s, 100 prompt tokens, 20 output"), the dropped entries, "profile saved to PATH; review and edit it, then run job-match match", and the profile JSON on stdout.
- `profile` exit codes: 0 saved; 1 Ollama error, context overflow ("Shorten the CV or raise OLLAMA_NUM_CTX."), cut-off reply, invalid profile, no search term, write failure; 2 arguments, CV file, `OLLAMA_*` values, a profile that exists without `--force`.
- `job-match match [--profile PATH] [--model NAME] [--rate N] [--hide-language-gaps] [--min-fit partial|strong] [--json] [REQUEST]`. `--profile` defaults to `data/profile.json`. Without REQUEST, profile mode; with REQUEST, request mode. Without REQUEST and without a city: "PATH: the profile has no city; add one or give a REQUEST" (exit 2). `--rate N`: rate the best N jobs by pre-score, a whole number from 1 to 10 (default 5); anything else exits 2 with "must be a whole number from 1 to 10, got 'X'". The two filters are described under "Match run"; `--min-fit` with any other value exits 2.
- `match` event lines go to stderr as they happen: `search "Softwareentwickler" in Kiel (25 km): 25 of 140` (or `: error`); in request mode `model call N (gather): …` (a cut-off call ends in "cut off at the token limit"), a tool line ending in `ok`, `error` or `repeat`, and `gathering stopped: REASON`; `fetched 23 of 24 ads (24 found), failed: REF, 10 not read (time budget)`, a gone ref as `REF (this job ad no longer exists)`; `pre-score: 12 of 23 ads name a profile skill, best 6/15`; with `--hide-language-gaps` `language filter: 18 of 29 ads hidden (language gap)`; `rating 2/5 REF: 31.2 s, 1480 prompt tokens (402 cached), 96 output -> partial` (`-> weak (suspect)` for a suspect rating, `-> skipped: REASON` for a skipped one); `rating stopped: time budget, 3 of 5 tried`.
- Stdout starts with the counts line, then a blank line: "found 24, read 23 (1 failed), rated 5"; "read 20 (10 not read, time budget)"; "rated 4 of 5 (1 skipped)"; "rated 3 of 5, time budget"; "found 29, read 29, 18 hidden (language gap), rated 5"; "rated 5, 2 hidden (fit below partial)". Then the job blocks, or, without any: "No jobs found.", "No job ads could be read, so no job was rated.", "Every ad read has a language gap, so no job was rated.", "No job was rated." or "No rated job is at least partial.".
- One block per shown job (`format_job`), a blank line between blocks:

  ```
  1. weak?  skills 5/25  Frontend Entwickler (m/w/d) in Direktvermittlung
     FERCHAU GmbH Niederlassung Kiel, Holtsee
     matched: Vue 3, JavaScript, HTML
     missing: Angular, Spring
     languages: German C1: gap (you B1); English: unclear
       English: SENTENCE
     reason: Lack of experience with modern build tools.
     https://www.arbeitsagentur.de/jobsuche/jobdetail/12265-508480_JB5320619-S
     apply: https://example.org/jobs/1
  ```

  - "?" marks a suspect rating; "skills" is the pre-score as hits/profile skills. The title is never clipped. Lines are indented by the width of the rank.
  - The matched, missing and languages lines are left out when empty; a block without a languages line means no requirement was found, not "no gap". Without a city the second line is the employer alone.
  - Languages read "German C1: gap (you B2)", "English B2 plus: ok" ("plus" marks optional), "French B2: gap (not in profile)", "German: unclear" or "German C1: unclear (no level in profile)". Each unclear requirement gets its sentence, cut to 120 characters, on a line of its own.
  - `apply:` only for an http or https `external_url`; any other scheme or a broken URL is in the JSON only.
- Sanitising (`clean` in `output.py`): ad and model text is untrusted and could send terminal escape sequences. Control characters (C0, DEL, C1 with the 8-bit CSI) and the bidi controls are removed; tabs and line breaks become a space. It runs on every BA or model text in a block, on every whole trace line and on the `profile` command's dropped entries. Any new printed text from the BA or the model must go through it. JSON is not cleaned and keeps the original text, but `escape_json` writes DEL, C1 and the bidi controls as `\uXXXX` escapes (C0 is escaped by JSON itself), so a terminal never receives them raw; it runs on the `match --json` output and the `profile` command's profile JSON.
- `--json` prints `MatchResult`: `counts`; `jobs`, each with ref, title, employer, city, `link`, `external_url`, `prescore` (`hits`, `total`), fit, matched and missing skills, `missing_dropped`, `rating_suspect`, reason and `languages` (each with `language`, `required_level`, `optional`, `in_profile`, `your_level`, `verdict` and `sentence`); `unrated`; `hidden`; `hidden_by_fit`; `events`; `duration_s`.
- `match` exit codes: 0 success, also after cut-off or invalid replies (they skip a job or end gathering); 1 runtime error (Ollama, context overflow ("Shorten the profile or raise OLLAMA_NUM_CTX."), or every BA call of the run failed); 2 usage error (arguments, an empty REQUEST, a missing or invalid profile, no city without a REQUEST, `OLLAMA_*` values).
- `_make_model(name, num_predict)` in `cli.py` is the one model factory: 1024 for `profile`, 256 for `match` (gather and rating calls).
- The CV text is never printed by either command, not even in error messages.
- Tests use `FakeModel`, `FakeBoard` and `FakeClock` from `tests/fakes.py`; they never start Ollama or reach the BA.

## Privacy
- Never read, print, log or commit a real CV or anything under `data/`.
- Tests and demos use fictional data only. Two exceptions, both from public BA job ads: `evals/language/` holds real sentences, collected without personal data (see "Language dataset"), and `evals/rating/labels.json` holds refs and job titles (see "Rating eval").
- The CV reaches the model once, in the extraction call of `job-match profile`. Match runs see only the profile, plus one public ad per rating call: no name, no contact details, no employer. Only search terms and the place leave the PC as BA queries. A test runs `profile` then `match` and checks that no match prompt contains the sample CV's email or employer.

## Tests
- Unit tests never touch the network or Ollama. Use `httpx.MockTransport` and recorded fixtures.
- Never edit a fixture to make a test pass.
