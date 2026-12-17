"""The rating experiment's files, with fictional ads."""

import json
from datetime import date
from pathlib import Path

import pytest
from fakes import ad, sample_profile
from pydantic import JsonValue, ValidationError

from evals.files import DatasetError, write_new
from evals.rating.dataset import (
    SAMPLE_PROFILE,
    AdsFile,
    FrozenAd,
    LabeledAd,
    LabelsFile,
    check_same_ads,
    describe,
    load_ads,
    load_labels,
    template,
)
from job_match_agent.pipeline import FetchedAd, ad_text, prescore_ads, rating_prompt
from job_match_agent.profile import load_profile

TODAY = date(2026, 12, 17)


def _frozen(ref: str, title: str = "Koch (m/w/d)") -> FrozenAd:
    return FrozenAd(
        ref=ref,
        title=title,
        employer="Beispiel GmbH",
        city="Kiel",
        description="Wir suchen Verstärkung.",
    )


def _ads(*refs: str) -> AdsFile:
    return AdsFile(frozen=TODAY, queries=(), ads=tuple(_frozen(ref) for ref in refs))


def _labels(*refs: str) -> LabelsFile:
    return LabelsFile(
        ads=tuple(LabeledAd(ref=ref, title="Koch", label="weak") for ref in refs)
    )


@pytest.mark.parametrize("with_city", [True, False])
def test_a_frozen_ad_gives_the_same_rating_prompt(with_city: bool) -> None:
    details = ad("A", title="Python Developer", description="Python, SQL\n" * 400)
    if not with_city:
        details = details.model_copy(update={"locations": []})
    fetched = FetchedAd("A", details)
    frozen = FrozenAd.from_fetched(fetched)
    again = FrozenAd.model_validate_json(frozen.model_dump_json()).to_fetched()

    skills = sample_profile().skills
    [before] = prescore_ads([fetched], skills)
    [after] = prescore_ads([again], skills)
    assert (frozen.city is not None) is with_city
    assert rating_prompt(after) == rating_prompt(before)
    assert ad_text(after.ad) == ad_text(before.ad)
    assert after.prescore == before.prescore


def test_ads_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "ads.json"
    write_new(path, _ads("A", "B"))
    assert load_ads(path) == _ads("A", "B")


def test_repeated_refs_are_refused() -> None:
    with pytest.raises(ValidationError, match="repeated refs: A"):
        _ads("A", "B", "A")
    with pytest.raises(ValidationError, match="repeated refs: B"):
        _labels("B", "B")


def test_the_template_has_to_be_filled_in(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    write_new(path, template(_ads("A", "B")))
    data: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "ads": [
            {"ref": "A", "title": "Koch (m/w/d)", "label": ""},
            {"ref": "B", "title": "Koch (m/w/d)", "label": ""},
        ]
    }
    with pytest.raises(DatasetError, match=r"ads\.0\.label: .*ads\.1\.label: "):
        load_labels(path)

    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('""', '"strong"'), encoding="utf-8")
    assert describe(load_labels(path)) == "2 ads: strong 2, partial 0, weak 0"


def test_labels_and_ads_must_match() -> None:
    check_same_ads(_ads("A", "B"), _labels("B", "A"))
    with pytest.raises(DatasetError) as error:
        check_same_ads(_ads("A", "B", "C"), _labels("A", "D"))
    assert error.value.lines() == [
        "the labels do not match the ads:",
        "  ads without a label: B, C",
        "  labels without an ad: D",
    ]


def test_the_sample_profile_is_the_one_in_samples() -> None:
    assert load_profile(SAMPLE_PROFILE) == sample_profile()
