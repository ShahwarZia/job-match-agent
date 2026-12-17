import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from job_match_agent.llm import (
    AssistantMessage,
    ContextOverflowError,
    JsonObject,
    Message,
    OllamaChat,
    OllamaError,
    ReplyCutOffError,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolSpec,
    UserMessage,
)

pytestmark = pytest.mark.anyio

# Any: raw, untyped fixture JSON (see load_fixture in conftest.py).
Loader = Callable[[str], dict[str, Any]]
Handler = Callable[[httpx.Request], httpx.Response]

USER = UserMessage(content="Find Python developer jobs in Kiel")
SEARCH_JOBS = ToolSpec(
    name="search_jobs",
    description="Search the Bundesagentur für Arbeit job board.",
    parameters={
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
)
SEARCH_JOBS_WIRE = {
    "type": "function",
    "function": {
        "name": SEARCH_JOBS.name,
        "description": SEARCH_JOBS.description,
        "parameters": SEARCH_JOBS.parameters,
    },
}
EXPECTED_CALL = ToolCall(
    name="search_jobs", arguments={"what": "Python developer", "where": "Kiel"}
)
TOOL_CALL_FIXTURES = [
    ("tool_call_llama3.2-3b", "llama3.2:3b", None),
    ("tool_call_granite4.1-3b", "granite4.1:3b", None),
    ("tool_call_qwen3.5-4b", "qwen3.5:4b", False),
]
ENV_VARS = ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_NUM_CTX", "OLLAMA_THINK")


def make_chat(
    handler: Handler,
    *,
    model: str = "llama3.2:3b",
    num_predict: int = 512,
    think: bool | None = None,
) -> tuple[OllamaChat, list[httpx.Request]]:
    """Client whose transport records every request and calls ``handler``."""
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(record)
    chat = OllamaChat(
        model=model, num_predict=num_predict, think=think, transport=transport
    )
    return chat, requests


# Any: raw fixture JSON.
def replay(status: int, body: Any) -> Handler:
    """Handler that answers every request with ``status`` and JSON ``body``."""
    return lambda request: httpx.Response(status, json=body)


def replay_fixture(load_fixture: Loader, name: str) -> Handler:
    """Handler that answers with the response recorded in ``ollama/<name>.json``."""
    fixture = load_fixture(f"ollama/{name}.json")
    return replay(fixture["status"], fixture["response"])


def body_of(request: httpx.Request) -> Any:  # Any: parsed JSON request body.
    return json.loads(request.content)


# 1. Request shape


@pytest.mark.parametrize(("name", "model", "think"), TOOL_CALL_FIXTURES)
async def test_tool_call_round_trip(
    load_fixture: Loader, name: str, model: str, think: bool | None
) -> None:
    """Same input as the recording gives the recorded request and its tool call.

    The recordings predate ``presence_penalty: 0``; the client now adds it.
    """
    fixture = load_fixture(f"ollama/{name}.json")
    chat, requests = make_chat(
        replay(fixture["status"], fixture["response"]),
        model=model,
        num_predict=256,
        think=think,
    )
    async with chat:
        result = await chat.chat([USER], [SEARCH_JOBS])

    assert len(requests) == 1
    recorded = fixture["request"]
    expected = recorded | {"options": recorded["options"] | {"presence_penalty": 0}}
    assert body_of(requests[0]) == expected
    response = fixture["response"]
    assert result.message == AssistantMessage(content="", tool_calls=(EXPECTED_CALL,))
    assert result.done_reason == "stop"
    assert result.prompt_tokens == response["prompt_eval_count"]
    assert result.cached_prompt_tokens == response["prompt_eval_cached_count"]
    assert result.output_tokens == response["eval_count"]
    assert result.duration_s == pytest.approx(response["total_duration"] / 1e9)


async def test_request_maps_every_role_format_and_think(load_fixture: Loader) -> None:
    chat, requests = make_chat(
        replay_fixture(load_fixture, "text_answer_llama3.2-3b"), think=True
    )
    messages: list[Message] = [
        SystemMessage(content="Be brief."),
        USER,
        AssistantMessage(tool_calls=(EXPECTED_CALL,)),
        ToolMessage(tool_name="search_jobs", content="[]"),
    ]
    schema: JsonObject = {
        "type": "object",
        "properties": {"score": {"type": "integer"}},
    }
    async with chat:
        await chat.chat(messages, [SEARCH_JOBS], response_format=schema)

    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:11434/api/chat"
    assert body_of(request) == {
        "model": "llama3.2:3b",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Find Python developer jobs in Kiel"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "search_jobs",
                            "arguments": {"what": "Python developer", "where": "Kiel"},
                        }
                    }
                ],
            },
            {"role": "tool", "tool_name": "search_jobs", "content": "[]"},
        ],
        "tools": [SEARCH_JOBS_WIRE],
        "stream": False,
        "truncate": False,
        "shift": False,
        "options": {
            "num_ctx": 8192,
            "num_predict": 512,
            "temperature": 0.0,
            "presence_penalty": 0.0,
        },
        "format": schema,
        "think": True,
    }


async def test_request_leaves_out_tools_format_and_think(load_fixture: Loader) -> None:
    chat, requests = make_chat(replay_fixture(load_fixture, "text_answer_llama3.2-3b"))
    async with chat:
        await chat.chat([USER, AssistantMessage(content="Which city?"), USER])

    assert body_of(requests[0]) == {
        "model": "llama3.2:3b",
        "messages": [
            {"role": "user", "content": "Find Python developer jobs in Kiel"},
            {"role": "assistant", "content": "Which city?"},
            {"role": "user", "content": "Find Python developer jobs in Kiel"},
        ],
        "stream": False,
        "truncate": False,
        "shift": False,
        "options": {
            "num_ctx": 8192,
            "num_predict": 512,
            "temperature": 0.0,
            "presence_penalty": 0.0,
        },
    }


@pytest.mark.parametrize(("name", "model", "think"), TOOL_CALL_FIXTURES)
async def test_every_model_gets_presence_penalty_zero(
    load_fixture: Loader, name: str, model: str, think: bool | None
) -> None:
    """qwen3.5's modelfile sets presence_penalty 1.5; the client overrides it."""
    chat, requests = make_chat(
        replay_fixture(load_fixture, name), model=model, think=think
    )
    async with chat:
        await chat.chat([USER], [SEARCH_JOBS])

    options = body_of(requests[0])["options"]
    assert options["presence_penalty"] == 0
    assert options["temperature"] == 0


# 2. Parsing replies


async def test_parses_text_answer(load_fixture: Loader) -> None:
    fixture = load_fixture("ollama/text_answer_llama3.2-3b.json")
    chat, _ = make_chat(replay(fixture["status"], fixture["response"]))
    async with chat:
        result = await chat.chat([USER], [SEARCH_JOBS])

    assert result.message.content == fixture["response"]["message"]["content"]
    assert result.message.content.startswith("Here are some Python developer job")
    assert result.message.tool_calls == ()
    assert result.done_reason == "stop"
    assert result.prompt_tokens == 153
    assert result.cached_prompt_tokens == 52
    assert result.output_tokens == 173


async def test_long_prompt_within_num_ctx_is_not_cut(load_fixture: Loader) -> None:
    """24,000 characters fit into 8192 tokens; Ollama evaluated all of them.

    The 186 cached tokens are the prefix shared with the previous request
    (system block, tool list), so only 5,256 tokens were evaluated anew.
    """
    chat, _ = make_chat(replay_fixture(load_fixture, "overflow_24k_llama3.2-3b"))
    async with chat:
        result = await chat.chat([USER], [SEARCH_JOBS])

    assert result.prompt_tokens == 5442
    assert result.cached_prompt_tokens == 186
    assert result.message.tool_calls == (EXPECTED_CALL,)


async def test_missing_token_counts_default_to_zero(load_fixture: Loader) -> None:
    response = load_fixture("ollama/tool_call_llama3.2-3b.json")["response"]
    for field in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count"):
        del response[field]
    chat, _ = make_chat(replay(200, response))
    async with chat:
        result = await chat.chat([USER], [SEARCH_JOBS])

    assert result.prompt_tokens == 0
    assert result.cached_prompt_tokens == 0
    assert result.output_tokens == 0


# 3. Errors


async def test_context_overflow(load_fixture: Loader) -> None:
    chat, _ = make_chat(replay_fixture(load_fixture, "overflow_40k_llama3.2-3b"))
    async with chat:
        with pytest.raises(ContextOverflowError) as exc_info:
            await chat.chat([USER], [SEARCH_JOBS])

    message = str(exc_info.value)
    assert "num_ctx=8192 of llama3.2:3b" in message
    assert "the prompt is longer than the context length" in message


async def test_other_400_is_plain_ollama_error() -> None:
    error = 'invalid format: expected "json" or a JSON schema'
    chat, _ = make_chat(replay(400, {"error": error}))
    async with chat:
        with pytest.raises(OllamaError) as exc_info:
            await chat.chat([USER])

    assert type(exc_info.value) is OllamaError
    assert str(exc_info.value) == (
        f"HTTP 400 from Ollama at http://127.0.0.1:11434/api/chat: {error}"
    )


async def test_404_suggests_pull() -> None:
    chat, _ = make_chat(
        replay(404, {"error": "model 'qwen9:1b' not found"}), model="qwen9:1b"
    )
    async with chat:
        with pytest.raises(OllamaError) as exc_info:
            await chat.chat([USER])

    assert str(exc_info.value) == (
        "HTTP 404 from Ollama at http://127.0.0.1:11434/api/chat: "
        "model 'qwen9:1b' not found. Run `ollama pull qwen9:1b`"
    )


@pytest.mark.parametrize(
    ("content", "detail"),
    [(b"Internal Server Error\n", "Internal Server Error"), (b"", "(empty body)")],
)
async def test_http_error_without_json_uses_raw_body(
    content: bytes, detail: str
) -> None:
    chat, _ = make_chat(lambda request: httpx.Response(500, content=content))
    async with chat:
        with pytest.raises(OllamaError, match="HTTP 500") as exc_info:
            await chat.chat([USER])

    assert str(exc_info.value).endswith(f": {detail}")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            httpx.ConnectError("Connection refused"),
            "Cannot connect to Ollama at http://127.0.0.1:11434/api/chat "
            "(ConnectError). Is it running?",
        ),
        (
            httpx.ConnectTimeout("timed out"),
            "Cannot connect to Ollama at http://127.0.0.1:11434/api/chat "
            "(ConnectTimeout). Is it running?",
        ),
        (
            httpx.ReadTimeout("timed out"),
            "Ollama at http://127.0.0.1:11434/api/chat did not reply within "
            "180 s (ReadTimeout)",
        ),
        (
            httpx.RemoteProtocolError("Server disconnected"),
            "No response from Ollama at http://127.0.0.1:11434/api/chat "
            "(RemoteProtocolError: Server disconnected)",
        ),
    ],
)
async def test_no_response(exc: httpx.RequestError, expected: str) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise exc

    chat, requests = make_chat(fail)
    async with chat:
        with pytest.raises(OllamaError) as exc_info:
            await chat.chat([USER])

    assert len(requests) == 1  # no retries
    assert str(exc_info.value) == expected
    assert exc_info.value.__cause__ is exc


async def test_invalid_json_body() -> None:
    chat, _ = make_chat(lambda request: httpx.Response(200, content=b"<html>"))
    async with chat:
        with pytest.raises(OllamaError, match="^Invalid reply from Ollama at "):
            await chat.chat([USER])


async def test_body_missing_fields() -> None:
    chat, _ = make_chat(replay(200, {"done": True}))
    async with chat:
        with pytest.raises(OllamaError, match="^Invalid reply from Ollama at "):
            await chat.chat([USER])


async def test_tool_arguments_as_string_are_rejected(load_fixture: Loader) -> None:
    """All recorded models send arguments as an object; a string is invalid."""
    response = load_fixture("ollama/tool_call_llama3.2-3b.json")["response"]
    call = response["message"]["tool_calls"][0]["function"]
    call["arguments"] = json.dumps(call["arguments"])
    chat, _ = make_chat(replay(200, response))
    async with chat:
        with pytest.raises(OllamaError, match="^Invalid reply from Ollama at "):
            await chat.chat([USER], [SEARCH_JOBS])


async def test_done_reason_length_raises_reply_cut_off(load_fixture: Loader) -> None:
    response = load_fixture("ollama/text_answer_llama3.2-3b.json")["response"]
    response["done_reason"] = "length"
    reply_text = response["message"]["content"]
    chat, _ = make_chat(replay(200, response), num_predict=64)
    async with chat:
        with pytest.raises(ReplyCutOffError) as exc_info:
            await chat.chat([USER])

    error = exc_info.value
    # Part of the ChatModel contract, not an Ollama failure.
    assert not isinstance(error, OllamaError)
    assert str(error) == (
        "Reply from llama3.2:3b was cut off at the token limit "
        "(done_reason 'length', num_predict=64, num_ctx=8192)"
    )
    # The recorded stats: total_duration 11609530400 ns, 153 prompt tokens
    # (52 cached), 173 output tokens.
    assert (
        error.duration_s,
        error.prompt_tokens,
        error.cached_prompt_tokens,
        error.output_tokens,
    ) == (11.6095304, 153, 52, 173)
    assert len(reply_text) > 100
    assert reply_text not in repr(error.args)
    assert reply_text not in repr(vars(error))


# 4. Construction


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: OllamaChat(model=" "), "model must not be empty"),
        (lambda: OllamaChat(model="m", num_ctx=0), "num_ctx must be >= 1"),
        (lambda: OllamaChat(model="m", num_predict=0), "num_predict must be >= 1"),
        (lambda: OllamaChat(model="m", temperature=-0.1), "temperature must be"),
        (lambda: OllamaChat(model="m", connect_timeout=0), "connect_timeout must"),
        (lambda: OllamaChat(model="m", read_timeout=0), "read_timeout must be"),
    ],
)
def test_constructor_rejects_invalid_values(
    build: Callable[[], OllamaChat], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build()


async def test_from_env_defaults(
    load_fixture: Loader, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    requests: list[httpx.Request] = []
    handler = replay_fixture(load_fixture, "tool_call_qwen3.5-4b")

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    async with OllamaChat.from_env(transport=httpx.MockTransport(record)) as chat:
        await chat.chat([USER])

    body = body_of(requests[0])
    assert str(requests[0].url) == "http://127.0.0.1:11434/api/chat"
    assert body["model"] == "qwen3.5:4b"
    assert body["options"]["num_ctx"] == 8192
    assert body["options"]["num_predict"] == 512
    assert body["think"] is False


async def test_from_env_arguments_override_defaults(
    load_fixture: Loader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.delenv("OLLAMA_THINK", raising=False)
    requests: list[httpx.Request] = []
    handler = replay_fixture(load_fixture, "tool_call_granite4.1-3b")

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(record)
    async with OllamaChat.from_env(
        model="granite4.1:3b", num_predict=1024, transport=transport
    ) as chat:
        await chat.chat([USER])

    body = body_of(requests[0])
    assert body["model"] == "granite4.1:3b"
    assert body["options"]["num_predict"] == 1024
    assert body["think"] is False  # also for a model that cannot think


@pytest.mark.parametrize(("raw", "think"), [("true", True), ("false", False)])
async def test_from_env_reads_all_variables(
    load_fixture: Loader, monkeypatch: pytest.MonkeyPatch, raw: str, think: bool
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test:8080")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("OLLAMA_THINK", raw)
    requests: list[httpx.Request] = []
    handler = replay_fixture(load_fixture, "tool_call_qwen3.5-4b")

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    async with OllamaChat.from_env(transport=httpx.MockTransport(record)) as chat:
        await chat.chat([USER])

    body = body_of(requests[0])
    assert str(requests[0].url) == "http://ollama.test:8080/api/chat"
    assert body["model"] == "qwen3.5:4b"
    assert body["options"]["num_ctx"] == 4096
    assert body["think"] is think


@pytest.mark.parametrize("raw", ["yes", "False", "1", ""])
def test_from_env_rejects_invalid_think(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.setenv("OLLAMA_THINK", raw)
    with pytest.raises(ValueError, match="^OLLAMA_THINK must be 'true' or 'false'"):
        OllamaChat.from_env()


def test_from_env_rejects_invalid_num_ctx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_THINK", raising=False)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8k")
    with pytest.raises(ValueError, match="^OLLAMA_NUM_CTX must be an integer"):
        OllamaChat.from_env()
