import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# Any: fixture files are raw, untyped JSON recorded from Ollama; their shape is
# what the code under test validates, so no static type can describe it upfront.
def _load_fixture(name: str) -> dict[str, Any]:
    """Load a JSON fixture file as a dict."""
    with (FIXTURES / name).open(encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    return data


# Any: see _load_fixture.
@pytest.fixture
def load_fixture() -> Callable[[str], dict[str, Any]]:
    """Return a loader for JSON files in tests/fixtures."""
    return _load_fixture
