"""Freezing the ads of the rating experiment, with a fake job board."""

from collections import Counter
from datetime import date

import pytest
from fakes import FakeBoard, ad, board_error, sample_profile, search_result

from evals.rating.freeze import (
    CITIES,
    PICKED_ADS,
    FreezeError,
    Pool,
    fetch_pool,
    freeze,
    pick_even,
    queries,
)
from job_match_agent.pipeline import FetchedAd, Prescore, Prescored

TODAY = date(2026, 12, 17)


def _fetched(ref: str, description: str, employer: str) -> FetchedAd:
    details = ad(ref, description=description)
    return FetchedAd(ref, details.model_copy(update={"employer": employer}))


def _ranked(*employers: str) -> list[Prescored]:
    """One ad per employer name, refs "0", "1", ... by rank."""
    return [
        Prescored(_fetched(str(rank), "x", employer), Prescore(hits=(), total=0))
        for rank, employer in enumerate(employers)
    ]


def _refs(items: list[Prescored]) -> list[str]:
    return [item.ad.ref for item in items]


def test_every_term_is_searched_in_every_city() -> None:
    profile = sample_profile()
    searches = queries(profile)
    assert [(q.where, q.what) for q in searches] == [
        (city, term) for city in CITIES for term in profile.search_terms
    ]
    assert len(searches) == 20
    assert {(q.radius_km, q.size) for q in searches} == {(25, 25)}


@pytest.mark.anyio
async def test_pool_is_round_robin_without_empty_repeated_or_failed_ads() -> None:
    searches = queries(sample_profile())[:2]
    board = FakeBoard(
        [search_result("A", "B", "C", "H"), search_result("D", "A", "E", "F", "G")],
        {
            "A": ad("A", description="Python"),
            "D": ad("D", description="  "),
            "B": ad("B", description="PYTHON "),  # the text of A
            "C": board_error(),
            "E": ad("E", description="SQL"),
            "H": ad("H", description=None),
            "F": ad("F", description="Java"),
        },
    )
    pool = await fetch_pool(board, searches, size=3)
    assert [item.ref for item in pool.ads] == ["A", "E", "F"]
    assert (pool.found, pool.failed, pool.empty, pool.repeats) == (8, 1, 2, 1)
    assert board.fetched == ["A", "D", "B", "C", "E", "H", "F"]  # not G
    assert [(c.what, c.where, c.radius_km, c.size) for c in board.searched] == [
        (q.what, q.where, 25, 25) for q in searches
    ]


@pytest.mark.anyio
async def test_pool_may_stay_below_its_size() -> None:
    board = FakeBoard([search_result("A")], {"A": ad("A", description="Python")})
    pool = await fetch_pool(board, queries(sample_profile())[:1])
    assert [item.ref for item in pool.ads] == ["A"]


@pytest.mark.anyio
async def test_a_failed_search_stops_the_freeze() -> None:
    board = FakeBoard([search_result("A"), board_error()])
    with pytest.raises(FreezeError, match='"Python-Entwickler" in Kiel failed'):
        await fetch_pool(board, queries(sample_profile()))
    assert board.fetched == []


def test_picks_are_spread_evenly() -> None:
    ranked = _ranked(*(f"Firma {n}" for n in range(10)))
    assert _refs(pick_even(ranked, count=5)) == ["1", "3", "5", "7", "9"]
    assert _refs(pick_even(ranked, count=3)) == ["1", "5", "8"]
    assert len(pick_even(ranked, count=10)) == 10


def test_an_employer_over_its_share_gives_way_to_the_nearest_ad() -> None:
    # Targets 1, 3, 5, 7: rank 5 is the employer's second ad, 4 the nearest.
    ranked = _ranked("a", "Muster AG", "b", "c", "d", "MUSTER  AG", "e", "f")
    picked = pick_even(ranked, count=4, max_per_employer=1)
    assert _refs(picked) == ["1", "3", "4", "7"]


def test_too_few_ads_are_an_error() -> None:
    with pytest.raises(FreezeError, match="only 3 of 4 ads can be picked from 5"):
        pick_even(_ranked("a", "a", "a", "a", "a"), count=4)
    with pytest.raises(FreezeError, match="only 0 of 50 ads"):
        pick_even([])


def test_freeze_hides_the_ranking() -> None:
    skills = ("Python", "SQL")
    texts = ("Python und SQL", "Python", "Kochen")
    ads = [_fetched(f"R{n:03}", texts[n % 3], f"Firma {n}") for n in range(150)][::-1]
    pool = Pool(tuple(ads), found=160, failed=1, empty=2, repeats=3)
    searches = queries(sample_profile())
    file, summary = freeze(pool, searches, skills, TODAY)

    assert (file.frozen, file.queries) == (TODAY, tuple(searches))
    refs = [item.ref for item in file.ads]
    assert len(refs) == PICKED_ADS
    assert refs == sorted(refs)
    mix = Counter(item.description for item in file.ads)
    assert mix == {texts[0]: 17, texts[1]: 16, texts[2]: 17}
    assert "score" not in file.model_dump_json()
    assert summary == [
        "160 ads found, 150 in the pool (1 failed, 2 without a description, 3 repeats)",
        "pool, ads per pre-score: 0: 50, 1: 50, 2: 50",
        "picked 50, ads per pre-score: 0: 17, 1: 16, 2: 17",
    ]
