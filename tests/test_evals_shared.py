"""What the experiments share: data files and the paced job board."""

from pathlib import Path

import pytest
from fakes import FakeBoard, FakeClock, SearchCall, board_error, search_result
from jobsuche_client import JobsucheError
from pydantic import BaseModel

from evals.files import DatasetError, load_file, replace_file, write_new
from evals.pace import PacedBoard


class _Note(BaseModel):
    city: str


def test_write_then_load(tmp_path: Path) -> None:
    path = tmp_path / "new" / "note.json"
    write_new(path, _Note(city="München"))
    assert path.read_text(encoding="utf-8") == '{\n  "city": "München"\n}\n'
    assert load_file(path, _Note) == _Note(city="München")


def test_write_never_replaces_a_file(tmp_path: Path) -> None:
    path = tmp_path / "note.json"
    path.write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_new(path, _Note(city="Kiel"))
    assert path.read_text(encoding="utf-8") == "mine"


def test_replace_file(tmp_path: Path) -> None:
    path = tmp_path / "new" / "note.json"
    replace_file(path, _Note(city="Kiel"))
    replace_file(path, _Note(city="Köln"))
    assert load_file(path, _Note) == _Note(city="Köln")
    assert [entry.name for entry in path.parent.iterdir()] == ["note.json"]


def test_load_errors_do_not_quote_the_file(tmp_path: Path) -> None:
    path = tmp_path / "note.json"
    path.write_text('{"city": ["SECRET"]}', encoding="utf-8")
    with pytest.raises(DatasetError, match="city: ") as error:
        load_file(path, _Note)
    assert "SECRET" not in str(error.value)


class _Pair(BaseModel):
    city: str
    year: int


def test_load_errors_one_per_line(tmp_path: Path) -> None:
    path = tmp_path / "pair.json"
    path.write_text('{"city": 1, "year": "x"}', encoding="utf-8")
    with pytest.raises(DatasetError) as error:
        load_file(path, _Pair)
    head, city, year = error.value.lines()
    assert head == f"{path}:"
    assert city == "  city: Input should be a valid string"
    assert year.startswith("  year: Input should be a valid integer")
    assert str(error.value) == f"{path}: " + "; ".join(error.value.problems)


def test_an_error_without_problems_is_one_line() -> None:
    assert DatasetError("x.json: not UTF-8 text").lines() == ["x.json: not UTF-8 text"]


@pytest.mark.anyio
async def test_one_call_per_second_also_after_a_failure() -> None:
    clock = FakeClock()
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock.advance(seconds)

    fake = FakeBoard(
        [search_result("A"), board_error()], clock=clock, seconds_per_call=0.25
    )
    board = PacedBoard(fake, clock=clock, sleep=sleep)
    result = await board.search("Python", "Kiel", radius_km=25, size=10)
    assert [job.reference_number for job in result.jobs] == ["A"]
    with pytest.raises(JobsucheError):
        await board.search("SQL")
    assert (await board.details("A")).reference_number == "A"
    clock.advance(5)  # the caller was slow: no further pause
    await board.details("B")

    assert slept == [1.0, 1.0]
    assert fake.searched[0] == SearchCall("Python", "Kiel", 25, 10)
    assert fake.fetched == ["A", "B"]
