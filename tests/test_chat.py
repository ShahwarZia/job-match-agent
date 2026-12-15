from collections.abc import Sequence

import pytest
from pydantic import TypeAdapter, ValidationError

from job_match_agent.chat import (
    AssistantMessage,
    ChatModel,
    ChatResult,
    JsonObject,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolSpec,
    UserMessage,
)

MESSAGE = TypeAdapter[Message](Message)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"role": "system", "content": "Be brief."}, SystemMessage),
        ({"role": "user", "content": "Hi"}, UserMessage),
        ({"role": "assistant", "content": "Hello"}, AssistantMessage),
        (
            {"role": "tool", "tool_name": "search_jobs", "content": "[]"},
            ToolMessage,
        ),
    ],
)
def test_message_union_picks_class_by_role(
    raw: dict[str, str], expected: type[object]
) -> None:
    assert type(MESSAGE.validate_python(raw)) is expected


def test_message_union_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        MESSAGE.validate_python({"role": "developer", "content": "Hi"})


def test_assistant_message_defaults() -> None:
    message = AssistantMessage()
    assert message.content == ""
    assert message.tool_calls == ()


def test_tool_calls_become_a_tuple() -> None:
    raw = {
        "role": "assistant",
        "tool_calls": [{"name": "search_jobs", "arguments": {"what": "Python"}}],
    }
    message = MESSAGE.validate_python(raw)
    assert isinstance(message, AssistantMessage)
    assert message.tool_calls == (
        ToolCall(name="search_jobs", arguments={"what": "Python"}),
    )


def test_models_are_frozen() -> None:
    message = UserMessage(content="Hi")
    with pytest.raises(ValidationError):
        message.content = "changed"  # type: ignore[misc]


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        MESSAGE.validate_python({"role": "user", "content": "Hi", "name": "x"})


class FakeModel:
    """Minimal ChatModel: answers every request with a fixed text."""

    def __init__(self) -> None:
        self.calls: list[tuple[Sequence[Message], Sequence[ToolSpec]]] = []

    async def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_format: JsonObject | None = None,
    ) -> ChatResult:
        self.calls.append((messages, tools))
        return ChatResult(
            message=AssistantMessage(content="ok"),
            done_reason="stop",
            prompt_tokens=1,
            cached_prompt_tokens=0,
            output_tokens=1,
            duration_s=0.0,
        )


@pytest.mark.anyio
async def test_fake_model_satisfies_chat_model() -> None:
    fake = FakeModel()
    model: ChatModel = fake  # checked by mypy
    result = await model.chat([UserMessage(content="Hi")])
    assert result.message.content == "ok"
    assert fake.calls == [([UserMessage(content="Hi")], ())]
