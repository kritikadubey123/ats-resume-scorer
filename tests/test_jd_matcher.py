import math

from backend.services import jd_matcher


def test_identical_text_has_similarity_near_one(fake_embedder):
    text = "python fastapi sql docker"
    assert jd_matcher.calculate_semantic_similarity(text, text, fake_embedder) > 0.99


def test_related_text_scores_higher_than_unrelated(fake_embedder):
    jd = "python fastapi sql backend"
    related = jd_matcher.calculate_semantic_similarity("python sql fastapi developer", jd, fake_embedder)
    unrelated = jd_matcher.calculate_semantic_similarity("watercolour painting gallery", jd, fake_embedder)
    assert related > unrelated


def test_zero_vectors_never_return_nan(zero_embedder):
    sim = jd_matcher.calculate_semantic_similarity("abc", "def", zero_embedder)
    assert not math.isnan(sim)
    assert sim == 0.0


def test_match_percentage_is_60_40_blend():
    # all 2 JD keywords matched (overlap 1.0) and similarity 0.5 -> (0.6*1 + 0.4*0.5)*100 = 80
    pct = jd_matcher.calculate_match_percentage(["python", "sql"], ["python", "sql"], 0.5)
    assert abs(pct - 80.0) < 1e-6


def test_match_percentage_empty_jd_is_zero():
    assert jd_matcher.calculate_match_percentage(["python"], [], 0.9) == 0.0


def test_match_percentage_is_clamped_to_0_100():
    assert 0.0 <= jd_matcher.calculate_match_percentage(["a"], ["b"], 0.0) <= 100.0
    assert jd_matcher.calculate_match_percentage(["a"], ["a"], 5.0) <= 100.0


def test_skills_gap_lists_jd_terms_missing_from_resume(fake_nlp):
    gap = jd_matcher.analyze_skills_gap(["python"], "python kubernetes terraform", fake_nlp)
    assert "kubernetes" in gap and "terraform" in gap
    assert "python" not in gap


def test_compare_resume_with_jd_returns_all_fields(fake_embedder, fake_nlp):
    out = jd_matcher.compare_resume_with_jd(
        resume_text="python fastapi sql",
        resume_keywords=["python", "fastapi"],
        resume_skills=["python", "fastapi"],
        jd_text="python fastapi kubernetes",
        jd_keywords=["python", "kubernetes"],
        embedder=fake_embedder,
        nlp=fake_nlp,
    )
    assert set(out) == {"match_percentage", "semantic_similarity", "matched_keywords", "missing_keywords", "skills_gap"}
    assert out["matched_keywords"] == ["python"]
    assert out["missing_keywords"] == ["kubernetes"]
    assert 0.0 <= out["match_percentage"] <= 100.0
