"""The model side: the provider-neutral chat contract and the Ollama client."""

from job_match_agent.llm.chat import (
    AssistantMessage,
    ChatModel,
    ChatResult,
    JsonObject,
    Message,
    ReplyCutOffError,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolSpec,
    UserMessage,
)
from job_match_agent.llm.ollama import (
    CHAT_PATH,
    CONTEXT_OVERFLOW_PREFIX,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_THINK,
    ContextOverflowError,
    OllamaChat,
    OllamaError,
)

__all__ = [
    "CHAT_PATH",
    "CONTEXT_OVERFLOW_PREFIX",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_NUM_CTX",
    "DEFAULT_THINK",
    "AssistantMessage",
    "ChatModel",
    "ChatResult",
    "ContextOverflowError",
    "JsonObject",
    "Message",
    "OllamaChat",
    "OllamaError",
    "ReplyCutOffError",
    "SystemMessage",
    "ToolCall",
    "ToolMessage",
    "ToolSpec",
    "UserMessage",
]
