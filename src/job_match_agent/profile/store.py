"""Storage: save a profile without losing edits, and load it with checks."""

import contextlib
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from job_match_agent.profile.model import Profile, ProfileError
from job_match_agent.schema import compact_errors

DEFAULT_PROFILE_PATH = Path("data/profile.json")


# Storage


def check_can_save(path: Path, *, force: bool) -> None:
    """Raises ``ProfileError`` if saving to ``path`` would replace a profile
    without ``force``. The CLI calls it before the model call, too."""
    if not force and path.exists():
        raise ProfileError(
            f"{path}: a profile exists already and may hold your edits; "
            "use --force to replace it"
        )


def save_profile(profile: Profile, path: Path, *, force: bool = False) -> None:
    """Writes ``profile`` as indented UTF-8 JSON, creating missing folders.

    Without ``force`` an existing file is never replaced: it may hold edits.
    The JSON goes to a temporary file in the same folder first and replaces
    ``path`` with ``os.replace``, so a failed write (a full disk) leaves an
    existing profile as it was.
    """
    check_can_save(path, force=force)
    data = profile.model_dump_json(indent=2) + "\n"
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
        raise ProfileError(f"{path}: cannot write the file ({exc.strerror})") from None


def load_profile(path: Path) -> Profile:
    """The profile in ``path``. Errors name the path, the field and the
    problem, never the file's values."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise ProfileError(
            f"{path}: no profile yet; run job-match profile --cv FILE first"
        ) from None
    except OSError as exc:
        raise ProfileError(f"{path}: cannot read the file ({exc.strerror})") from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ProfileError(f"{path}: not UTF-8 text") from None
    try:
        return Profile.model_validate_json(text)
    except ValidationError as exc:
        raise ProfileError(f"{path}: {compact_errors(exc)}") from None
