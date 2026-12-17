"""Reading and writing the experiments' data files."""

import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ValidationError

from job_match_agent.schema import error_lines


class DatasetError(Exception):
    """A data file cannot be used. Never contains a sentence or an ad text.

    ``what`` names the file or the problem; ``problems``, if any, are the
    details, joined by "; " in the message and one per line in ``lines``.
    """

    def __init__(self, what: str, problems: Sequence[str] = ()) -> None:
        message = f"{what}: {'; '.join(problems)}" if problems else what
        super().__init__(message)
        self.what = what
        self.problems = tuple(problems)

    def lines(self) -> list[str]:
        """The message for a terminal: ``what``, then one indented line per
        problem."""
        if not self.problems:
            return [self.what]
        return [f"{self.what}:", *(f"  {problem}" for problem in self.problems)]


def load_file[M: BaseModel](path: Path, model: type[M]) -> M:
    """The JSON file at ``path`` as ``model``. Errors name the path, the
    field and the problem, never the file's values."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DatasetError(f"{path}: cannot read the file ({exc.strerror})") from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise DatasetError(f"{path}: not UTF-8 text") from None
    try:
        return model.model_validate_json(text)
    except ValidationError as exc:
        raise DatasetError(str(path), error_lines(exc)) from None


def write_new(path: Path, model: BaseModel) -> None:
    """Write ``model`` as JSON indented by 2, umlauts kept, with a final
    newline. An existing file is never replaced: ``FileExistsError``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(_json(model))


def replace_file(path: Path, model: BaseModel) -> None:
    """Like ``write_new``, but replaces the file in one step: stopped halfway,
    the old file stays as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.tmp")
    partial.write_text(_json(model), encoding="utf-8")
    os.replace(partial, path)


def _json(model: BaseModel) -> str:
    return model.model_dump_json(indent=2) + "\n"
