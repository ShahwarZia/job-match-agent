"""Provider-neutral chat types shared by model clients and the agent.

A model client implements ``ChatModel``. The agent depends only on these
types, so tests can plug in a fake model.
"""

from collections.abc import Sequence
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

type JsonObject = dict[str, JsonValue]


class _Frozen(BaseModel):
    """Immutable, and unknown fields are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class SystemMessage(_Frozen):
    """Instructions for the model."""

    role: Literal["system"] = "system"
    content: str


class UserMessage(_Frozen):
    """A message from the user."""

    role: Literal["user"] = "user"
    content: str


class ToolCall(_Frozen):
    """One tool call requested by the model."""

    name: str
    arguments: JsonObject


class AssistantMessage(_Frozen):
    """A model reply: text, tool calls, or both."""

    role: Literal["assistant"] = "assistant"
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class ToolMessage(_Frozen):
    """The result of one tool call, sent back to the model."""

    role: Literal["tool"] = "tool"
    tool_name: str
    content: str


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


class ToolSpec(_Frozen):
    """A tool the model may call. ``parameters`` is a JSON schema."""

    name: str
    description: str
    parameters: JsonObject


class ChatResult(_Frozen):
    """The reply to one chat request, with token counts and duration.

    ``prompt_tokens`` counts the whole prompt; ``cached_prompt_tokens`` is the
    part of it reused from the previous request and not evaluated again.
    """

    message: AssistantMessage
    done_reason: str
    prompt_tokens: int
    cached_prompt_tokens: int
    output_tokens: int
    duration_s: float


class ReplyCutOffError(Exception):
    """The reply hit the output token limit before it ended.

    Carries the call's stats, never the reply text: an unfinished reply is of
    no use, and it may repeat parts of the prompt.
    """

    def __init__(
        self,
        message: str,
        *,
        duration_s: float,
        prompt_tokens: int,
        cached_prompt_tokens: int,
        output_tokens: int,
    ) -> None:
        super().__init__(message)
        self.duration_s = duration_s
        self.prompt_tokens = prompt_tokens
        self.cached_prompt_tokens = cached_prompt_tokens
        self.output_tokens = output_tokens


class ChatModel(Protocol):
    """Anything that can answer a chat request."""

    async def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_format: JsonObject | None = None,
    ) -> ChatResult:
        """Send ``messages`` and return the model's reply.

        ``response_format`` is a JSON schema the reply content must follow.
        Raises ``ReplyCutOffError`` when the reply hits the output token limit.
        """
