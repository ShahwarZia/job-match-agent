"""Record real Ollama /api/chat replies as test fixtures.

Needs a running Ollama with llama3.2:3b, granite4.1:3b and qwen3.5:4b pulled::

    uv run python scripts/record_ollama_replies.py

Overwrites tests/fixtures/ollama/*.json, so re-record only on purpose. Only
one model is loaded at a time: each is unloaded right after its exchanges.
All message content is fictional.
"""

import json
import os
import sys
import time
from pathlib import Path

import httpx
from pydantic import JsonValue

type JsonObject = dict[str, JsonValue]

BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ollama"
# CPU only: one call takes 30 to 60 s, a long prompt more.
TIMEOUT = httpx.Timeout(180.0, connect=5.0)

# (model, think): None leaves "think" out of the request.
MODELS: tuple[tuple[str, bool | None], ...] = (
    ("llama3.2:3b", None),
    ("granite4.1:3b", None),
    ("qwen3.5:4b", False),
)
TEXT_ANSWER_MODEL = "llama3.2:3b"
PROBE_MODEL = "llama3.2:3b"
PROBE_LENGTHS: tuple[tuple[str, int], ...] = (("24k", 24_000), ("40k", 40_000))

OPTIONS: JsonObject = {"num_ctx": 8192, "temperature": 0, "num_predict": 256}
USER_MESSAGE = "Find Python developer jobs in Kiel"
SEARCH_JOBS_TOOL: JsonObject = {
    "type": "function",
    "function": {
        "name": "search_jobs",
        "description": "Search the Bundesagentur für Arbeit job board.",
        "parameters": {
            "type": "object",
            "properties": {
                "what": {
                    "type": "string",
                    "description": "Job title or keywords, e.g. 'data analyst'.",
                },
                "where": {
                    "type": "string",
                    "description": "City or region, e.g. 'Hamburg'.",
                },
            },
            "required": ["what", "where"],
        },
    },
}
# Made-up search result for the second turn. The employers are fictional.
FAKE_TOOL_RESULT = json.dumps(
    [
        {
            "title": "Python Developer (m/w/d)",
            "employer": "Beispiel Software GmbH",
            "city": "Kiel",
        },
        {
            "title": "Backend Engineer Python (m/w/d)",
            "employer": "Muster Daten AG",
            "city": "Kiel",
        },
    ],
    ensure_ascii=False,
)
FILLER = "This is a fictional job listing for a Python developer in Kiel. "


def chat_body(model: str, messages: list[JsonValue], think: bool | None) -> JsonObject:
    """Build a /api/chat request body with the fixed recording settings."""
    body: JsonObject = {
        "model": model,
        "messages": messages,
        "tools": [SEARCH_JOBS_TOOL],
        "stream": False,
        "truncate": False,
        "shift": False,
        "options": OPTIONS,
    }
    if think is not None:
        body["think"] = think
    return body


def filler_text(length: int) -> str:
    """Fictional filler text of exactly ``length`` characters."""
    return (FILLER * (length // len(FILLER) + 1))[:length]


def summarize(status: int, payload: JsonValue) -> str:
    """One line with the fields that matter for the client design."""
    if not isinstance(payload, dict):
        return f"HTTP {status}, non-JSON body"
    if "error" in payload:
        return f"HTTP {status}, error={payload['error']!r}"
    duration = payload.get("total_duration")
    seconds = duration / 1e9 if isinstance(duration, int) else None
    return (
        f"HTTP {status}, done_reason={payload.get('done_reason')!r}, "
        f"prompt_eval_count={payload.get('prompt_eval_count')}, "
        f"eval_count={payload.get('eval_count')}, total_duration={seconds} s"
    )


def record(
    client: httpx.Client,
    name: str,
    version: str,
    body: JsonObject,
    request_record: JsonObject,
) -> JsonValue | None:
    """POST ``body`` to /api/chat and save it as ``<name>.json``.

    Returns the response body, or None when no response arrived.
    """
    print(f"{name}: sending ...", flush=True)
    started = time.monotonic()
    try:
        response = client.post("/api/chat", json=body)
    except httpx.TransportError as exc:
        print(f"{name}: no response ({type(exc).__name__}: {exc})")
        return None
    elapsed = time.monotonic() - started
    try:
        payload: JsonValue = response.json()
    except json.JSONDecodeError:
        payload = response.text
    fixture: JsonObject = {
        "ollama_version": version,
        "request": request_record,
        "status": response.status_code,
        "response": payload,
    }
    path = FIXTURES / f"{name}.json"
    path.write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{name}: {summarize(response.status_code, payload)} ({elapsed:.0f} s wall)")
    return payload


def second_turn_messages(first_reply: JsonValue) -> list[JsonValue] | None:
    """User message, the first reply's assistant message and a fake tool result."""
    if not isinstance(first_reply, dict):
        return None
    assistant = first_reply.get("message")
    if not isinstance(assistant, dict) or not assistant.get("tool_calls"):
        return None
    return [
        {"role": "user", "content": USER_MESSAGE},
        assistant,
        {"role": "tool", "tool_name": "search_jobs", "content": FAKE_TOOL_RESULT},
    ]


def record_model(
    client: httpx.Client, version: str, model: str, think: bool | None
) -> int:
    """Record all exchanges for one model. Returns the number of failures."""
    failures = 0
    slug = model.replace(":", "-")
    body = chat_body(model, [{"role": "user", "content": USER_MESSAGE}], think)
    first = record(client, f"tool_call_{slug}", version, body, body)
    if first is None:
        failures += 1

    if model == TEXT_ANSWER_MODEL:
        messages = second_turn_messages(first)
        if messages is None:
            print(f"text_answer_{slug}: skipped, the first reply has no tool call")
            failures += 1
        else:
            body = chat_body(model, messages, think)
            if record(client, f"text_answer_{slug}", version, body, body) is None:
                failures += 1

    if model == PROBE_MODEL:
        for label, length in PROBE_LENGTHS:
            text = filler_text(length)
            body = chat_body(model, [{"role": "user", "content": text}], think)
            # Store only the length, not the filler text.
            request_record = body | {
                "messages": [{"role": "user", "content_length": len(text)}]
            }
            name = f"overflow_{label}_{slug}"
            if record(client, name, version, body, request_record) is None:
                failures += 1
    return failures


def unload(client: httpx.Client, model: str) -> None:
    """Unload ``model`` from RAM (empty prompt, keep_alive 0)."""
    body: JsonObject = {"model": model, "prompt": "", "keep_alive": 0}
    try:
        response = client.post("/api/generate", json=body)
    except httpx.TransportError as exc:
        print(f"unload {model}: no response ({type(exc).__name__}: {exc})")
        return
    print(f"unload {model}: HTTP {response.status_code}")


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=BASE_URL, timeout=TIMEOUT) as client:
        try:
            version_response = client.get("/api/version")
        except httpx.TransportError as exc:
            print(f"Cannot reach Ollama at {BASE_URL}: {exc}", file=sys.stderr)
            return 1
        version = str(version_response.json()["version"])
        print(f"Ollama {version} at {BASE_URL}")

        failures = 0
        for model, think in MODELS:
            try:
                failures += record_model(client, version, model, think)
            finally:
                unload(client, model)

    if failures:
        print(f"{failures} exchange(s) failed, see above", file=sys.stderr)
        return 1
    print(f"Fixtures written to {FIXTURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
