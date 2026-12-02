from backend.utils.matching import fuzzy_match_keywords, normalize_skill


def test_normalize_skill_maps_aliases_and_lowercases():
    assert normalize_skill("  ReactJS ") == "react"
    assert normalize_skill("sklearn") == "scikit-learn"
    assert normalize_skill("K8s") == "kubernetes"
    assert normalize_skill("Python") == "python"


def test_exact_match_ignores_case_and_aliases():
    out = fuzzy_match_keywords(["reactjs", "Postgres"], ["React", "PostgreSQL"])
    assert out["matched"] == ["PostgreSQL", "React"]
    assert out["missing"] == []


def test_fuzzy_match_catches_small_typos():
    out = fuzzy_match_keywords(["tensorflw"], ["tensorflow"])
    assert out["matched"] == ["tensorflow"]


def test_java_does_not_match_javascript():
    out = fuzzy_match_keywords(["javascript"], ["java"])
    assert out["missing"] == ["java"]


def test_unrelated_skill_is_reported_missing():
    out = fuzzy_match_keywords(["python", "sql"], ["kubernetes"])
    assert out["matched"] == []
    assert out["missing"] == ["kubernetes"]


def test_every_jd_keyword_lands_in_exactly_one_bucket():
    jd = ["python", "docker", "aws", "spark", "go"]
    out = fuzzy_match_keywords(["python", "docker"], jd)
    assert sorted(out["matched"] + out["missing"]) == sorted(jd)
    assert not set(out["matched"]) & set(out["missing"])


def test_empty_inputs_do_not_crash():
    assert fuzzy_match_keywords([], ["python"]) == {"matched": [], "missing": ["python"]}
    assert fuzzy_match_keywords(["python"], []) == {"matched": [], "missing": []}
