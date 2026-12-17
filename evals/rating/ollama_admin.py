"""What the experiment needs from Ollama besides chat: its version, the
models' digests, and loading and unloading, so one model is in RAM at a time.
"""

import asyncio
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Self

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from job_match_agent.llm.ollama import OllamaError

TIMEOUT = httpx.Timeout(180.0, connect=5.0)  # loading a model is slow
UNLOAD_CHECKS = 20  # one per second, until Ollama has freed the RAM


class _Reply(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Version(_Reply):
    version: str


class _Model(_Reply):
    name: str
    digest: str


class _Models(_Reply):
    models: tuple[_Model, ...]


class OllamaAdmin:
    """Every failure is an ``OllamaError``. Nothing is retried."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url, timeout=TIMEOUT, transport=transport
        )
        self._sleep = sleep

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    async def version(self) -> str:
        return (await self._call("GET", "/api/version", _Version)).version

    async def digests(self) -> dict[str, str]:
        """The digest of every pulled model, by name."""
        pulled = await self._call("GET", "/api/tags", _Models)
        return {model.name: model.digest for model in pulled.models}

    async def load(self, model: str, num_ctx: int) -> None:
        """Load ``model`` without a prompt. ``num_ctx`` must be that of the
        calls that follow, or Ollama loads the model again for them."""
        body: dict[str, JsonValue] = {"model": model, "options": {"num_ctx": num_ctx}}
        await self._call("POST", "/api/generate", _Reply, body)

    async def unload_all(self) -> None:
        """Unload every loaded model and wait until none is left."""
        for name in await self._loaded():
            body: dict[str, JsonValue] = {"model": name, "prompt": "", "keep_alive": 0}
            await self._call("POST", "/api/generate", _Reply, body)
        for _ in range(UNLOAD_CHECKS):
            if not await self._loaded():
                return
            await self._sleep(1.0)
        raise OllamaError(f"a model is still loaded after {UNLOAD_CHECKS} s")

    async def _loaded(self) -> list[str]:
        running = await self._call("GET", "/api/ps", _Models)
        return [model.name for model in running.models]

    async def _call[R: _Reply](
        self,
        method: str,
        path: str,
        reply: type[R],
        body: dict[str, JsonValue] | None = None,
    ) -> R:
        try:
            response = await self._http.request(method, path, json=body)
            response.raise_for_status()
            return reply.model_validate_json(response.content)
        except httpx.HTTPStatusError as exc:
            raise OllamaError(
                f"HTTP {exc.response.status_code} from Ollama for {path}"
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaError(
                f"No response from Ollama for {path} ({type(exc).__name__}). "
                "Is it running?"
            ) from exc
        except ValidationError as exc:
            raise OllamaError(f"Invalid reply from Ollama for {path}") from exc
