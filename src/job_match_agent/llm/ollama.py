"""Async Ollama chat client with tool calling (``POST /api/chat``).

Every request disables streaming, prompt truncation and context shifting,
so a prompt that does not fit raises ``ContextOverflowError`` and is never
cut silently. The client does not retry.
"""

import os
from collections.abc import Sequence
from types import TracebackType
from typing import Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from job_match_agent.llm.chat import (
    AssistantMessage,
    ChatResult,
    JsonObject,
    Message,
    ReplyCutOffError,
    ToolCall,
    ToolMessage,
    ToolSpec,
)

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5:4b"  # rated best, see evals/rating/results.md
# Sent to every model. With "think" left out, Ollama turns thinking on for
# models that can think; false is accepted by those that cannot, and only true
# is refused (HTTP 400; read in Ollama's server/routes.go, 0.40.23).
DEFAULT_THINK = False
DEFAULT_NUM_CTX = 8192
CHAT_PATH = "/api/chat"
# Start of Ollama's HTTP 400 error text when the prompt exceeds num_ctx and
# truncate is false (recorded with Ollama 0.40.22, overflow_40k fixture).
CONTEXT_OVERFLOW_PREFIX = (
    "the prompt is longer than the context length currently available to the model"
)


class OllamaError(Exception):
    """Ollama gave no usable reply. The message says why."""


class ContextOverflowError(OllamaError):
    """The prompt does not fit into the model's context window (num_ctx)."""


class _Response(BaseModel):
    """Base for Ollama reply bodies: fields the client does not use are ignored."""

    model_config = ConfigDict(extra="ignore")


class _Function(_Response):
    name: str
    arguments: JsonObject


class _ToolCall(_Response):
    function: _Function


class _Message(_Response):
    role: Literal["assistant"]
    content: str = ""
    tool_calls: tuple[_ToolCall, ...] = ()


class _ChatResponse(_Response):
    message: _Message
    done_reason: str
    total_duration: int
    # Ollama leaves zero counts out of the body (omitempty).
    prompt_eval_count: int = 0
    prompt_eval_cached_count: int = 0
    eval_count: int = 0


class _ErrorBody(_Response):
    error: str


class OllamaChat:
    """``ChatModel`` over Ollama. Use as ``async with OllamaChat(...) as model``."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = 512,
        temperature: float = 0.0,
        think: bool | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")
        if num_ctx < 1:
            raise ValueError(f"num_ctx must be >= 1, got {num_ctx}")
        if num_predict < 1:
            raise ValueError(f"num_predict must be >= 1, got {num_predict}")
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if connect_timeout <= 0:
            raise ValueError(f"connect_timeout must be > 0, got {connect_timeout}")
        if read_timeout <= 0:
            raise ValueError(f"read_timeout must be > 0, got {read_timeout}")
        self._model = model
        self._num_ctx = num_ctx
        self._num_predict = num_predict
        self._temperature = temperature
        self._think = think
        self._read_timeout = read_timeout
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            transport=transport,
        )

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        num_predict: int = 512,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> Self:
        """Build a client from ``OLLAMA_*`` environment variables.

        ``OLLAMA_BASE_URL`` (default ``http://127.0.0.1:11434``),
        ``OLLAMA_MODEL`` (default ``qwen3.5:4b``; ``model`` overrides it),
        ``OLLAMA_NUM_CTX`` (default 8192) and ``OLLAMA_THINK`` (``true`` or
        ``false``, the default for every model; ``true`` fails for a model
        without a thinking mode). ``num_predict`` is the caller's: it depends
        on the reply, not on the machine.
        """
        if model is None:
            model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
        return cls(
            model=model,
            base_url=os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL),
            num_ctx=_int_from_env("OLLAMA_NUM_CTX", DEFAULT_NUM_CTX),
            num_predict=num_predict,
            think=_bool_from_env("OLLAMA_THINK", DEFAULT_THINK),
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._http.aclose()

    async def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_format: JsonObject | None = None,
    ) -> ChatResult:
        """Send one non-streaming ``POST /api/chat`` and return the reply.

        Raises ``ContextOverflowError`` when the prompt does not fit into
        ``num_ctx``, ``ReplyCutOffError`` when the reply hits ``num_predict``,
        and ``OllamaError`` for every other failure.
        """
        body = self._request_body(messages, tools, response_format)
        request = self._http.build_request("POST", CHAT_PATH, json=body)
        url = str(request.url)
        try:
            response = await self._http.send(request)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OllamaError(
                f"Cannot connect to Ollama at {url} ({type(exc).__name__}). "
                "Is it running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Ollama at {url} did not reply within {self._read_timeout:g} s "
                f"({type(exc).__name__})"
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaError(
                f"No response from Ollama at {url} ({type(exc).__name__}: {exc})"
            ) from exc

        if not response.is_success:
            raise self._http_error(response, url)
        try:
            reply = _ChatResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise OllamaError(f"Invalid reply from Ollama at {url}: {exc}") from exc
        if reply.done_reason == "length":
            raise ReplyCutOffError(
                f"Reply from {self._model} was cut off at the token limit "
                f"(done_reason 'length', num_predict={self._num_predict}, "
                f"num_ctx={self._num_ctx})",
                duration_s=reply.total_duration / 1e9,
                prompt_tokens=reply.prompt_eval_count,
                cached_prompt_tokens=reply.prompt_eval_cached_count,
                output_tokens=reply.eval_count,
            )
        return ChatResult(
            message=AssistantMessage(
                content=reply.message.content,
                tool_calls=tuple(
                    ToolCall(name=call.function.name, arguments=call.function.arguments)
                    for call in reply.message.tool_calls
                ),
            ),
            done_reason=reply.done_reason,
            prompt_tokens=reply.prompt_eval_count,
            cached_prompt_tokens=reply.prompt_eval_cached_count,
            output_tokens=reply.eval_count,
            duration_s=reply.total_duration / 1e9,
        )

    def _request_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_format: JsonObject | None,
    ) -> JsonObject:
        body: JsonObject = {
            "model": self._model,
            "messages": [_to_ollama_message(message) for message in messages],
            "stream": False,
            "truncate": False,
            "shift": False,
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": self._num_predict,
                "temperature": self._temperature,
                # qwen3.5's modelfile sets 1.5. Zero for every model, so all
                # models decode the same way and comparisons stay fair.
                "presence_penalty": 0.0,
            },
        }
        if tools:
            body["tools"] = [_to_ollama_tool(tool) for tool in tools]
        if response_format is not None:
            body["format"] = response_format
        if self._think is not None:
            body["think"] = self._think
        return body

    def _http_error(self, response: httpx.Response, url: str) -> OllamaError:
        """Turn a non-2xx response into an error carrying Ollama's text."""
        detail = _error_text(response)
        if response.status_code == 400 and detail.startswith(CONTEXT_OVERFLOW_PREFIX):
            return ContextOverflowError(
                f"Prompt does not fit into num_ctx={self._num_ctx} of {self._model}. "
                f"Ollama said: {detail}"
            )
        message = f"HTTP {response.status_code} from Ollama at {url}: {detail}"
        if response.status_code == 404:
            message += f". Run `ollama pull {self._model}`"
        return OllamaError(message)


def _to_ollama_message(message: Message) -> JsonObject:
    if isinstance(message, AssistantMessage):
        out: JsonObject = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            out["tool_calls"] = [
                {"function": {"name": call.name, "arguments": call.arguments}}
                for call in message.tool_calls
            ]
        return out
    if isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "tool_name": message.tool_name,
            "content": message.content,
        }
    return {"role": message.role, "content": message.content}


def _to_ollama_tool(tool: ToolSpec) -> JsonValue:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _error_text(response: httpx.Response) -> str:
    """Ollama's ``error`` field, or the raw body if there is none."""
    try:
        return _ErrorBody.model_validate_json(response.content).error
    except ValidationError:
        return response.text.strip() or "(empty body)"


def _int_from_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def _bool_from_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError(f"{name} must be 'true' or 'false', got {raw!r}")
