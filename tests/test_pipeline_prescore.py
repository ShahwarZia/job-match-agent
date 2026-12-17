"""The pre-score: profile skills named in an ad's title and description."""

from fakes import ad

from job_match_agent.pipeline import FetchedAd, Prescore, ad_text, prescore_ads, top

SKILLS = ("Python", "SQL", "Java", "project management", "C++")


def _ad(ref: str, title: str, description: str | None) -> FetchedAd:
    return FetchedAd(ref, ad(ref, title=title, description=description))


def test_ad_text_is_title_and_untrimmed_description() -> None:
    assert ad_text(_ad("A", "Koch", "x" * 5000)) == "Koch\n" + "x" * 5000
    assert ad_text(_ad("A", "Koch", None)) == "Koch\n"


def test_prescore_counts_skills_in_title_and_description() -> None:
    ads = [
        _ad("A", "Python Developer", "SQL, Projekt Management, JavaScript"),
        _ad("B", "Koch", "Project\nManagement and C++."),
        _ad("C", "Koch", None),
    ]
    scored = prescore_ads(ads, SKILLS)
    assert [s.ad.ref for s in scored] == ["A", "B", "C"]
    assert [s.prescore for s in scored] == [
        Prescore(hits=("Python", "SQL"), total=5),
        Prescore(hits=("project management", "C++"), total=5),
        Prescore(hits=(), total=5),
    ]
    assert [s.prescore.score for s in scored] == [2, 2, 0]


def test_a_skill_counts_once() -> None:
    [scored] = prescore_ads([_ad("A", "Python", "Python, Python")], SKILLS)
    assert scored.prescore.hits == ("Python",)


def test_without_profile_skills_every_score_is_zero() -> None:
    [scored] = prescore_ads([_ad("A", "Python", "SQL")], [])
    assert scored.prescore == Prescore(hits=(), total=0)


def test_top_takes_the_highest_scores_and_keeps_the_order_of_ties() -> None:
    ads = [
        _ad("A", "Koch", "SQL"),
        _ad("B", "Koch", "Python SQL Java"),
        _ad("C", "Koch", ""),
        _ad("D", "Koch", "Java"),
        _ad("E", "Koch", "Python SQL"),
    ]
    scored = prescore_ads(ads, SKILLS)
    assert [s.ad.ref for s in top(scored, 4)] == ["B", "E", "A", "D"]
    assert [s.ad.ref for s in top(scored, 10)] == ["B", "E", "A", "D", "C"]
    assert top([], 5) == []
