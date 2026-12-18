# job-match-agent

[![CI](https://github.com/ShahwarZia/job-match-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ShahwarZia/job-match-agent/actions/workflows/ci.yml)

A job search on Germany's public job board (Bundesagentur für Arbeit, BA) returns a list of titles, and similar titles can stand for very different jobs. To find the few that fit your skills and language level you have to open ad after ad, and handing your CV to an online service gives away personal data. job-match-agent reads the ads for you and rates the most promising ones against your profile, with a small language model that runs on your own PC.

## Demo

![A match run in the terminal](docs/demo.gif)

This is how one rated job looks in the terminal (the job is invented):

```
1. strong  skills 4/15  Backend-Entwickler Python (m/w/d)
   Beispiel Software GmbH, Kiel
   matched: Python, FastAPI, PostgreSQL, Docker
   missing: Kubernetes
   languages: German C1: gap (you B2); English B2 plus: ok
   reason: The profile covers the main backend requirements.
   https://www.arbeitsagentur.de/jobsuche/jobdetail/10000-0000000000-S
```

`skills 4/15` counts the profile skills the ad names. `gap` means the ad asks for a higher level than yours, and `plus` marks a language the ad only wishes for.

## How a run works

![One match run: purple boxes are our code, green boxes the model, the grey box the BA job board; green arrows are the hand-offs between code and model](docs/how-a-run-works.svg)

The model does two things, shown by the green arrows: in request mode it turns the request into `search_jobs` tool calls, which our code runs, and it rates one ad per call, whose reply our code checks. Code does everything else, and the model never calls anything itself. A run fetches at most 30 ads, rates the best 5 by default, and starts nothing new once its time budget of 600 seconds is spent ([`limits.py`](src/job_match_agent/pipeline/limits.py)).

## Quick start

You need:

- [uv](https://docs.astral.sh/uv/) and Python 3.14, which uv installs if it is missing
- [Ollama](https://ollama.com/), running, with one of the three measured models: `qwen3.5:4b` (the default), `granite4.1:3b` or `llama3.2:3b`

```
git clone https://github.com/ShahwarZia/job-match-agent.git
cd job-match-agent
uv sync
ollama pull qwen3.5:4b
```

**Try it without a CV**, with the profile of the fictional Alex Muster. Both commands need Ollama and the BA job board:

```
uv run job-match match --profile samples/profile_sample.json
uv run job-match match --profile samples/profile_sample.json "Python developer near Kiel"
```

The first searches with the profile's own search terms and city. The second lets the model turn the request into searches.

**Use your own CV** (`.pdf`, `.docx`, `.md` or `.txt`):

```
uv run job-match profile --cv path/to/your_cv.pdf
uv run job-match match
```

`profile` needs Ollama, but not the job board. It saves `data/profile.json`, which git ignores. Review and edit that file before you run `match`: everything after it relies on the profile, not on the CV.

| Flag of `match` | Effect |
|---|---|
| `--rate N` | Rate the best N ads, 1 to 10 (default 5). Each costs one model call. |
| `--hide-language-gaps` | Before rating, hide ads that require a higher language level than yours. Unclear and optional requirements stay. |
| `--min-fit partial` or `strong` | After rating, hide jobs with a lower fit. A doubtful rating, marked `?`, always stays. |
| `--json` | Print the whole result as JSON, including the ads that were not rated. |

To use another model, add `--model granite4.1:3b`. The Ollama address, model, context size and thinking can also be set in a `.env` file: copy [`.env.example`](.env.example) and run `uv run --env-file .env job-match match`.

## Results

Both evaluations use real BA ads. The tables are quoted from generated files: [`evals/rating/results.md`](evals/rating/results.md) and [`evals/language/results.md`](evals/language/results.md).

### Does the model judge fit well?

| Judge | Agreed with the label | 95% interval | Weak judged strong | Strong judged weak | Seconds per ad |
|---|---:|---:|---:|---:|---:|
| Baseline: always "weak" | 24 of 50 (48%) | 35% to 61% | 0 | 8 | |
| llama3.2:3b | 24 of 50 (48%) | 35% to 61% | 1 | 7 | 19.6 |
| granite4.1:3b | 29 of 50 (58%) | 44% to 71% | 0 | 1 | 21.6 |
| **qwen3.5:4b** (thinking off) | **34 of 50 (68%)** | 54% to 79% | 0 | 0 | 26.8 |
| Fit computed in code, from qwen3.5's skill lists | 23 of 50 (46%) | 33% to 60% | 8 | 0 | |

qwen3.5:4b agreed most often and never confused strong with weak, so it is the default. Its lead over granite4.1:3b may be chance with this few ads. llama3.2:3b did no better than always answering "weak".

**Conditions:** measured on 17 December 2026 with Ollama 0.40.23 on an AMD Ryzen 5 5500U, without a GPU. Seconds per ad are medians. The 50 ads are labeled 8 strong, 18 partial and 24 weak. Claude labeled them in a separate chat and the author reviewed the labels. The profile is the fictional [sample profile](samples/profile_sample.json).

**The ads are not published.** Their texts belong to the employers, and several name contact persons with email addresses or phone numbers. The repository holds only the refs, job titles, labels and results.

### Does the parser read language requirements correctly?

| Set | Sentences | Labels | Correct | Unclear | Missed | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| dev | 74 | 104 | 102 | 2 | 1 | 0 |
| **holdout** | 25 | 36 | **27** | 5 | 3 | 2 |

The parser was built on dev, so that row only shows that it fits its own examples. The holdout row is the honest one: its sentences come from newer ads that share no ad or sentence with dev, nor any employer the job board still listed for a dev ad, and none of them was used to build the parser. "Unclear" means the parser found the language but no level.

The first holdout (14 of 18 labels correct, 2 wrong) became part of dev before the parser learned to join broken line wraps and split off glued headings. Against it, the new holdout shows a similar correct share (75% against 78%) and fewer wrong labels (2 of 36 against 2 of 18). The two sets hold different sentences, and with this few labels that is not enough to call the fix an improvement.

**Conditions:** measured on 18 December 2026 on sentences from real ads. The dev labels are the author's; the new holdout's were proposed by Claude in a separate chat and committed by the author. The parser is plain code, so no model is involved.

## Known limitations

**Rating**

- Small models over-rate. qwen3.5:4b rated 4 of the 18 "partial" ads as strong ([confusion matrix](evals/rating/results.md#confusion-matrices)). In a live request run on 17 December 2026 it also rated two geodata jobs that need GIS as strong, and only one of them was flagged as doubtful.
- The evidence is thin: 50 ads, one profile, and labels proposed by a language model. One job appears twice, posted through two channels with different formatting, so there are 49 distinct jobs. The labeler noticed it while labeling.
- The pre-score, which picks the ads to rate, was never measured. It counts skills by name, so it misses an ad that describes a skill in other words.

**Language check**

- The holdout set has only 25 sentences with 36 labels, and all of them name one of the 15 supported languages. "Sprachkenntnisse: C1" or any other language goes unseen.
- Some wordings are not read, such as "deutschsprachig" or "command of".
- Broken line wraps are joined only where a lowercase word meets the break, so a wrap between two capitalized words can still split a requirement. Only headings from a fixed list are split off.
- Requirements under an optional heading ("Von Vorteil, aber kein Muss:") are not marked optional: the heading is split off, not carried over to the lines below it.
- Mapping words to levels ("sehr gut" to C1) is an assumption, not an official scale.

**Profile extraction and request mode**

- Neither has an evaluation, only one live run each with qwen3.5:4b on 17 December 2026. The [sample CV](samples/cv_sample.md) took 69 seconds. The request "Python developer near Kiel" led to two different searches and took 172 seconds in total.
- Extraction can lose correct entries. An entry that doesn't occur word for word in the CV is dropped and listed. In that run the model merged degree, university and years into one string, so the education stayed empty. This is why you review the profile.

**Job board**

- BA ads are taken down when they are filled or expire, so links stop working. For the same reason, the frozen rating ads can't be fetched again.

## Key decisions and trade-offs

**A hand-written loop, no agent framework.** The agent has one tool and at most three model calls, so [the loop](src/job_match_agent/agent/loop.py) is short enough to read in one go. Every limit, timeout and error is visible, and tests replay it with a scripted model. The price is that everything a framework brings, such as support for other model providers, would have to be written.

**An agent only for free-text requests.** In the first version the agent ran the whole search. In live runs it read 2 or 3 of more than 10 jobs it had found ([notes](CLAUDE.md#match-run)). Now code fetches and scores every ad up to the cap, and the model only decides where judgment helps. Runs are predictable, but the model can't follow up on an interesting ad by itself.

**Facts come from code.** Refs, titles, employers and links come from the job board, never from the model. The reply format lets the model name only skills that are in the profile. A "missing" skill is dropped if it isn't in the ad or is in the profile after all, and a rating with mostly such contradictions is marked `?`. That happened in 12 of 50 ratings with qwen3.5:4b ([results](evals/rating/results.md#replies-and-speed)). These checks catch invented facts, not poor judgment. The fit itself stays with the model, because the fit computed in code did not beat the baseline.

**Language levels in code.** Whether an ad asks for German C1 is a question of reading, not judgment, so a parser answers it for every ad without a model call. When the wording is unclear it says so instead of guessing. The holdout leaves out dev's employers, because employers reuse the same sentences and a random split would put copies on both sides. The trade-off is a fixed list of wordings that will always miss some.

**A reviewed profile instead of the raw CV.** The CV goes to the model once, to extract a profile without name, contact details or employers. You check the profile, and every later run sees only that. It is one more manual step, but it limits where personal data goes and catches extraction errors before they affect a rating.

**Tight bounds for small models on a CPU.** Each rating sees one ad, cut to 3,000 characters, and the reply's fields are sized to fit the output limit ([`rate.py`](src/job_match_agent/pipeline/rate.py)). All 150 rating replies in the evaluation were valid. Instructions and profile stay identical across calls so that Ollama can reuse them from its cache. The gain depends on the model: a median of 400 of 1,210 prompt tokens came from the cache with llama3.2:3b, but only 119 of 1,078 with qwen3.5:4b ([results](evals/rating/results.md#replies-and-speed)).

## Tech stack

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) for the local models, called through httpx
- [jobsuche-client](https://github.com/ShahwarZia/jobsuche-client), the author's typed client for the BA job board
- Pydantic for the data models and for checking model replies
- pdfminer.six and mammoth for reading PDF and DOCX files
- ruff, mypy in strict mode, and pytest; [CI](.github/workflows/ci.yml) requires 100% branch coverage, with the entry scripts of the evaluations left out

`uv run pytest` runs the tests. They need neither Ollama nor the job board.

## Privacy

- The model runs in your own Ollama. Your CV and profile go only to the address in `OLLAMA_BASE_URL`, which is your own PC by default.
- The job board receives search terms, a place, a radius and the refs of the ads to read. In request mode the model writes the search terms. It never sees the CV, and a term can't be longer than 80 characters ([`args.py`](src/job_match_agent/tools/args.py)).
- The profile stores no name, contact details or employers. Extracted search terms that contain contact details or a company's legal form are dropped.
- The CV text is never printed, not even in error messages. Your profile is saved under `data/`, which git ignores.

## License

[MIT](LICENSE). This project is not affiliated with the Bundesagentur für Arbeit.
