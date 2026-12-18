import json
from datetime import date
from pathlib import Path

import pytest
from fakes import FakeBoard, ad, board_error, search_result
from jobsuche_client import JobDetails
from pydantic import JsonValue

from evals.files import DatasetError
from evals.language.collection import (
    Ad,
    EmployerLookup,
    HoldoutCollector,
    HoldoutRun,
    collect,
    collect_holdout,
    collection_json,
    has_personal_data,
    is_holdout,
    lookup_employers,
    plain,
    sentence_id,
)
from evals.language.labels import (
    Label,
    LabelFile,
    LabelLevel,
    describe,
    load_labels,
)
from evals.language.scoring import OUTCOMES, Outcome, measure, score, tally
from job_match_agent.language import LanguageName, Level, Requirement

# Fictional employers, picked by the hash so the test knows each one's file.
_EMPLOYERS = [f"Beispiel {n} GmbH" for n in range(100)]
DEV_EMPLOYER = next(name for name in _EMPLOYERS if not is_holdout(name))
HOLDOUT_EMPLOYER = next(name for name in _EMPLOYERS if is_holdout(name))


@pytest.mark.parametrize(
    "sentence",
    [
        "Fragen an jobs@beispiel.example",
        "Mehr unter HTTPS://beispiel.example",
        "Mehr unter www.beispiel.example",
        "Tel.: 0431 123456",
        "Telefon 0431",
        "Mobil: 0171",
        "Phone us",
        "Handy erwünscht",
        "Fax",
        "Ruf an: 0431 123456",
        "Ruf an: +49 431 123456",
        "Ruf an: (0431) 12 34 56",
        "Ruf an: 0431/123-456",
    ],
)
def test_personal_data(sentence: str) -> None:
    assert has_personal_data(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "Sehr gute Deutschkenntnisse in Wort und Schrift",
        "Mobiles Arbeiten und Englisch im Team",
        "Telefonie und Englisch",
        "Projekte 2020 - 2023 auf Englisch",
        "45.000 - 55.000 Euro, Englisch B2",
        "Arbeitszeit 08:00 bis 17:00",
        "PLZ 24103",
        "Deutsch 0 - 100 %",
    ],
)
def test_no_personal_data(sentence: str) -> None:
    assert not has_personal_data(sentence)


def test_sentence_id_is_stable() -> None:
    first = sentence_id("Sehr gute Deutschkenntnisse")
    assert first == sentence_id("Sehr gute Deutschkenntnisse")
    assert len(first) == 12
    assert first != sentence_id("Gute Deutschkenntnisse")


def test_holdout_by_employer() -> None:
    assert is_holdout(HOLDOUT_EMPLOYER)
    assert not is_holdout(DEV_EMPLOYER)
    assert is_holdout(f"  {HOLDOUT_EMPLOYER.upper()} ") is True
    share = sum(is_holdout(f"Firma {n}") for n in range(600)) / 600
    assert 0.25 < share < 0.42


def test_collect() -> None:
    dev_ad = Ad(
        "ref-1",
        DEV_EMPLOYER,
        "## Ihr Profil\n"
        "- Sehr gute Deutsch- und Englischkenntnisse\n"
        "- Teamgeist\n"
        "- Arbeitsort Deutschland\n"
        "- Fragen auf Englisch an jobs@beispiel.example\n",
    )
    holdout_ad = Ad(
        "ref-2",
        HOLDOUT_EMPLOYER,
        "Sehr gute Deutsch- und Englischkenntnisse\nFranzösisch von Vorteil",
    )
    collection = collect([dev_ad, holdout_ad])

    assert [entry.sentence for entry in collection.dev] == [
        "Sehr gute Deutsch- und Englischkenntnisse"
    ]
    entry = collection.dev[0]
    assert entry.id == sentence_id(entry.sentence)
    assert entry.ref == "ref-1"
    assert [label.language for label in entry.labels] == ["German", "English"]
    assert all(label.level is None for label in entry.labels)
    # The repeated sentence is kept once, where it came first.
    assert [entry.sentence for entry in collection.holdout] == [
        "Französisch von Vorteil"
    ]
    assert collection.holdout[0].ref == "ref-2"
    assert (
        collection.ads,
        collection.sentences,
        collection.matched,
        collection.personal,
        collection.repeats,
    ) == (2, 7, 4, 1, 1)


def test_collection_json() -> None:
    collection = collect([Ad("ref-1", DEV_EMPLOYER, "Französisch fließend")])
    text = collection_json(date(2026, 12, 17), ["Python"], collection.dev)
    assert text.startswith('{\n  "collected": "2026-12-17",\n')
    assert text.endswith("}\n")
    assert "Französisch" in text
    assert json.loads(text) == {
        "collected": "2026-12-17",
        "queries": ["Python"],
        "sentences": [
            {
                "id": sentence_id("Französisch fließend"),
                "ref": "ref-1",
                "sentence": "Französisch fließend",
                "labels": [{"language": "French", "level": None, "optional": None}],
            }
        ],
    }


def _label(
    language: str = "German", level: str = "C1", optional: bool = False
) -> dict[str, JsonValue]:
    return {"language": language, "level": level, "optional": optional}


def _entry(
    id_: str = "a1",
    sentence: str = "Sehr gute Deutschkenntnisse",
    labels: list[JsonValue] | None = None,
) -> dict[str, JsonValue]:
    return {
        "id": id_,
        "ref": "ref-1",
        "sentence": sentence,
        "labels": [_label()] if labels is None else labels,
    }


def _write(tmp_path: Path, sentences: list[JsonValue]) -> Path:
    path = tmp_path / "labels.json"
    data = {"collected": "2026-12-17", "queries": ["Python"], "sentences": sentences}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_labels(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [
            _entry(),
            _entry(
                "a2",
                "Englisch von Vorteil, Deutsch B2",
                [_label("English", "unclear", True), _label("German", "B2")],
            ),
            _entry("a3", "Projekte für die Deutsche Bahn", []),
        ],
    )
    labels = load_labels(path)
    assert labels.collected == date(2026, 12, 17)
    assert [entry.id for entry in labels.sentences] == ["a1", "a2", "a3"]
    assert labels.sentences[1].labels[0].level == "unclear"
    assert labels.sentences[1].labels[0].optional is True
    assert describe(labels) == [
        "3 sentences, 1 without a label",
        "3 labels, 1 optional",
        "levels: A1 0, A2 0, B1 0, B2 1, C1 1, C2 0, unclear 1",
        "languages: German 2, English 1",
    ]


def test_describe_without_labels(tmp_path: Path) -> None:
    labels = load_labels(_write(tmp_path, [_entry(labels=[])]))
    assert describe(labels)[-1] == "languages: none"


@pytest.mark.parametrize(
    ("label", "field"),
    [
        ({"language": "German", "level": None, "optional": False}, "level"),
        ({"language": "German", "level": "C1", "optional": None}, "optional"),
        ({"language": "German", "level": "C1", "optional": "true"}, "optional"),
        ({"language": "Klingon", "level": "C1", "optional": False}, "language"),
        ({"language": "German", "level": "D1", "optional": False}, "level"),
        ({"language": "German", "level": "c1", "optional": False}, "level"),
        (
            {"language": "German", "level": "C1", "optional": False, "optinal": True},
            "optinal",
        ),
    ],
)
def test_load_labels_rejects(
    tmp_path: Path, label: dict[str, JsonValue], field: str
) -> None:
    path = _write(tmp_path, [_entry(sentence="Geheimer Satz", labels=[label])])
    with pytest.raises(DatasetError) as error:
        load_labels(path)
    message = str(error.value)
    assert message.startswith(f"{path}: sentences.0.labels.0.{field}: ")
    assert "Geheimer Satz" not in message


def test_load_labels_rejects_the_unlabeled_collection(tmp_path: Path) -> None:
    collection = collect([Ad("ref-1", DEV_EMPLOYER, "Deutsch fließend")])
    path = tmp_path / "dev.json"
    path.write_text(
        collection_json(date(2026, 12, 17), ["Python"], collection.dev),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"labels\.0\.level: .*labels\.0\.optional"):
        load_labels(path)


def test_load_labels_rejects_repeated_ids(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry("a1"), _entry("a1", "Englisch fließend")])
    with pytest.raises(DatasetError, match="repeated ids: a1$"):
        load_labels(path)


def test_load_labels_rejects_a_missing_field(tmp_path: Path) -> None:
    entry = _entry()
    del entry["ref"]
    with pytest.raises(DatasetError, match=r"sentences\.0\.ref: Field required"):
        load_labels(_write(tmp_path, [entry]))


def test_load_labels_file_errors(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="cannot read the file"):
        load_labels(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff")
    with pytest.raises(DatasetError, match="not UTF-8 text"):
        load_labels(bad)
    broken = tmp_path / "broken.json"
    broken.write_text('{"collected": ', encoding="utf-8")
    with pytest.raises(DatasetError, match="Invalid JSON"):
        load_labels(broken)


def _lab(language: LanguageName, level: LabelLevel, optional: bool = False) -> Label:
    return Label(language=language, level=level, optional=optional)


def _found(
    language: LanguageName, level: Level | None, optional: bool = False
) -> Requirement:
    return Requirement(language, level, optional, "Satz")


@pytest.mark.parametrize(
    ("label", "found", "outcome"),
    [
        (_lab("German", "C1"), _found("German", "C1"), "correct"),
        (_lab("German", "unclear"), _found("German", None), "correct"),
        (_lab("German", "C1", True), _found("German", "C1", True), "correct"),
        (_lab("German", "C1"), _found("German", None), "unclear"),
        (_lab("German", "C1"), _found("German", None, True), "unclear"),
        (_lab("German", "C1"), _found("German", "B2"), "wrong"),
        (_lab("German", "C1"), _found("German", "C1", True), "wrong"),
        (_lab("German", "unclear"), _found("German", "C1"), "wrong"),
        (_lab("German", "unclear", True), _found("German", None), "wrong"),
    ],
)
def test_score_pair(label: Label, found: Requirement, outcome: Outcome) -> None:
    assert [s.outcome for s in score([label], [found])] == [outcome]


def test_score_left_over() -> None:
    scored = score(
        [_lab("English", "B2")],
        [_found("German", None), _found("French", "B1")],
    )
    assert [(s.language, s.outcome) for s in scored] == [
        ("English", "missed"),
        ("German", "unclear"),
        ("French", "wrong"),
    ]
    assert scored[0].found is None
    assert scored[1].label is None


def test_score_pairs_in_order() -> None:
    labels = [_lab("German", "B2"), _lab("German", "C1", True)]
    in_order = [_found("German", "B2"), _found("German", "C1", True)]
    swapped = in_order[::-1]
    assert [s.outcome for s in score(labels, in_order)] == ["correct", "correct"]
    assert [s.outcome for s in score(labels, swapped)] == ["wrong", "wrong"]


def test_measure_and_tally() -> None:
    labels = LabelFile.model_validate_json(
        json.dumps(
            {
                "collected": "2026-12-17",
                "queries": ["Python"],
                "sentences": [
                    {
                        "id": "a",
                        "ref": "r",
                        "sentence": "Sehr gute Deutschkenntnisse",
                        "labels": [
                            {"language": "German", "level": "C1", "optional": False}
                        ],
                    },
                    {
                        "id": "b",
                        "ref": "r",
                        "sentence": "Englischkenntnisse",
                        "labels": [
                            {"language": "English", "level": "B2", "optional": False}
                        ],
                    },
                    {
                        "id": "c",
                        "ref": "r",
                        "sentence": "Wir bieten Obst",
                        "labels": [],
                    },
                ],
            }
        )
    )
    measured = measure(labels)
    assert [entry.id for entry, _ in measured] == ["a", "b", "c"]
    assert [[s.outcome for s in scored] for _, scored in measured] == [
        ["correct"],
        ["unclear"],
        [],
    ]
    counts = tally(measured)
    assert [counts[outcome] for outcome in OUTCOMES] == [1, 1, 0, 0]


# A new holdout, from ads new to dev


DEV = LabelFile.model_validate_json(
    json.dumps(
        {
            "collected": "2026-12-18",
            "queries": ["Python"],
            "sentences": [
                {
                    "id": "a",
                    "ref": "dev-1",
                    "sentence": "Sehr gute Deutschkenntnisse",
                    "labels": [
                        {"language": "German", "level": "C1", "optional": False}
                    ],
                }
            ],
        }
    )
)
DEV_EMPLOYERS = frozenset({plain("Dev GmbH")})


def _employed(ref: str, employer: str) -> JobDetails:
    return ad(ref).model_copy(update={"employer": employer})


@pytest.mark.anyio
async def test_lookup_employers_once_per_ref() -> None:
    board = FakeBoard(
        ads={
            "A": _employed("A", "Dev  GmbH"),
            "B": board_error(404),
            "C": board_error(503),
            "D": _employed("D", "Zweite AG"),
        }
    )
    lookup = await lookup_employers(board, ["A", "B", "A", "C", "D"])
    assert board.fetched == ["A", "B", "C", "D"]
    assert lookup == EmployerLookup(
        employers=frozenset({"dev gmbh", "zweite ag"}), refs=4, gone=1, failed=1
    )


def test_the_collector_keeps_only_what_is_new_to_dev() -> None:
    collector = HoldoutCollector(DEV, DEV_EMPLOYERS, target=3)
    assert collector.is_dev_ref("dev-1")
    assert not collector.is_dev_ref("new-1")
    assert not collector.add(Ad("x", " DEV GMBH ", "Englisch von Vorteil"))
    assert collector.add(
        Ad(
            "new-1",
            "Neu AG",
            "Sehr  gute Deutschkenntnisse\n"  # in dev, after plain()
            "Teamgeist\n"  # names no language
            "Englisch von Vorteil\n"
            "Fragen auf Englisch an jobs@beispiel.example.\n"
            "ENGLISCH VON VORTEIL\n",  # a repeat, after plain()
        )
    )
    assert [entry.sentence for entry in collector.sentences] == ["Englisch von Vorteil"]
    entry = collector.sentences[0]
    assert (entry.id, entry.ref) == (sentence_id(entry.sentence), "new-1")
    assert [label.language for label in entry.labels] == ["English"]
    assert (
        collector.ads,
        collector.dev_employer,
        collector.matched,
        collector.personal,
        collector.in_dev,
        collector.repeats,
    ) == (1, 1, 4, 1, 1, 1)
    assert not collector.done


def test_the_collector_stops_at_its_target() -> None:
    collector = HoldoutCollector(DEV, DEV_EMPLOYERS, target=2)
    collector.add(
        Ad("new-1", "Neu AG", "Gute Englischkenntnisse\nPolnisch C1\nDeutsch B2")
    )
    assert [entry.sentence for entry in collector.sentences] == [
        "Gute Englischkenntnisse",
        "Polnisch C1",
    ]
    assert collector.done
    assert collector.matched == 2


def _language_ad(ref: str, sentence: str) -> JobDetails:
    return _employed(ref, "Neu AG").model_copy(update={"description": sentence})


@pytest.mark.anyio
async def test_collect_holdout_skips_dev_and_counts_failures() -> None:
    board = FakeBoard(
        [
            search_result("dev-1", "N1", "N2", "N3"),
            board_error(),
            search_result("N1", "N4"),
        ],
        ads={
            "N1": _language_ad("N1", "Gute Englischkenntnisse"),
            "N2": board_error(),
            "N3": _language_ad("N3", "  "),
            "N4": _language_ad("N4", "Polnisch C1"),
        },
    )
    collector = HoldoutCollector(DEV, DEV_EMPLOYERS, target=5)
    run = await collect_holdout(
        board,
        ["Q1", "Q2", "Q3"],
        collector,
        per_query=5,
        max_ads=10,
        search_size=25,
    )
    assert [call.what for call in board.searched] == ["Q1", "Q2", "Q3"]
    assert board.fetched == ["N1", "N2", "N3", "N4"]  # never dev-1, N1 once
    assert run == HoldoutRun(read=3, failed=2)
    assert [entry.ref for entry in collector.sentences] == ["N1", "N4"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("per_query", "max_ads", "target", "fetched", "searches"),
    [
        (1, 10, 5, ["N1", "N3"], 2),  # one used ad per query
        (5, 1, 5, ["N1"], 1),  # the ads limit
        (5, 10, 1, ["N1"], 1),  # the target
    ],
)
async def test_collect_holdout_limits(
    per_query: int, max_ads: int, target: int, fetched: list[str], searches: int
) -> None:
    board = FakeBoard(
        [search_result("N1", "N2"), search_result("N3")],
        ads={
            "N1": _language_ad("N1", "Gute Englischkenntnisse"),
            "N2": _language_ad("N2", "Polnisch C1"),
            "N3": _language_ad("N3", "Deutsch B2"),
        },
    )
    collector = HoldoutCollector(DEV, DEV_EMPLOYERS, target=target)
    await collect_holdout(
        board,
        ["Q1", "Q2"],
        collector,
        per_query=per_query,
        max_ads=max_ads,
        search_size=25,
    )
    assert board.fetched == fetched
    assert len(board.searched) == searches


@pytest.mark.anyio
async def test_a_dev_employer_does_not_use_up_a_query() -> None:
    board = FakeBoard(
        [search_result("D1", "N1")],
        ads={
            "D1": _employed("D1", "Dev GmbH").model_copy(
                update={"description": "Deutsch B2"}
            ),
            "N1": _language_ad("N1", "Gute Englischkenntnisse"),
        },
    )
    collector = HoldoutCollector(DEV, DEV_EMPLOYERS, target=5)
    await collect_holdout(
        board, ["Q1"], collector, per_query=1, max_ads=10, search_size=25
    )
    assert board.fetched == ["D1", "N1"]
    assert (collector.dev_employer, collector.ads) == (1, 1)
