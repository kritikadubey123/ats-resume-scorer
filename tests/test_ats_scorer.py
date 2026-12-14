from backend.services import ats_scorer as s

NO_GRAMMAR = {"total_errors": 0, "critical_errors": [], "penalty_applied": 0.0}
NO_LOCATION = {"penalty_applied": 0.0, "privacy_risk": "none"}

BULLETS = "\n".join(f"- Built feature {i} using FastAPI and SQL, improved speed by {i + 10}%" for i in range(12))


def _score(parsed, text=BULLETS, jd_keywords=None, validation=None):
    validation = validation or s.validate_skills_with_projects(
        parsed["skills"], parsed["projects"], parsed["experience"], _Emb()
    )
    return s.calculate_overall_score(
        text=text,
        parsed_resume=parsed,
        skills=parsed["skills"],
        keywords=parsed["keywords"],
        action_verbs=parsed["action_verbs"],
        skill_validation_results=validation,
        grammar_results=NO_GRAMMAR,
        location_results=NO_LOCATION,
        jd_keywords=jd_keywords,
    )


class _Emb:
    """Embedder that never gets used because every skill appears literally in the text."""

    def encode(self, text, convert_to_tensor=False):
        import numpy as np

        return np.ones(4)


def test_tier_score_picks_highest_reached_threshold():
    tiers = [(15, 5.0), (10, 4.0), (5, 3.0)]
    assert s._tier_score(20, tiers) == 5.0
    assert s._tier_score(10, tiers) == 4.0
    assert s._tier_score(6, tiers) == 3.0
    assert s._tier_score(1, tiers) == 0.0


def test_component_scores_stay_inside_their_caps(parsed_resume):
    r = _score(parsed_resume)
    assert 0 <= r["formatting_score"] <= 20
    assert 0 <= r["keywords_score"] <= 25
    assert 0 <= r["content_score"] <= 25
    assert 0 <= r["skill_validation_score"] <= 15
    assert 0 <= r["ats_compatibility_score"] <= 15
    assert 0 <= r["overall_score"] <= 100


def test_complete_resume_beats_empty_resume(parsed_resume):
    empty = {k: ([] if isinstance(v, list) else "") for k, v in parsed_resume.items()}
    good = _score(parsed_resume)["overall_score"]
    bad = _score(empty, text="")["overall_score"]
    assert good > bad


def test_missing_most_jd_keywords_applies_a_penalty(parsed_resume):
    without_jd = _score(parsed_resume)["overall_score"]
    r = _score(parsed_resume, jd_keywords=["rust", "haskell", "kafka", "terraform", "erlang"])
    assert r["penalties"]["missing_jd_keywords"] == 15.0
    assert r["overall_score"] < without_jd


def test_matching_jd_keywords_has_no_missing_keyword_penalty(parsed_resume):
    r = _score(parsed_resume, jd_keywords=["python", "fastapi", "sql"])
    assert "missing_jd_keywords" not in r["penalties"]


def test_skill_validation_literal_match_found_in_project(parsed_resume):
    out = s.validate_skills_with_projects(
        ["FastAPI", "Kubernetes"], parsed_resume["projects"], [], _Emb(), threshold=2.0
    )
    validated = [v["skill"] for v in out["validated_skills"]]
    assert validated == ["FastAPI"]
    assert out["unvalidated_skills"] == ["Kubernetes"]


def test_skill_validation_with_no_skills_is_zero():
    out = s.validate_skills_with_projects([], [], [], _Emb())
    assert out["validation_score"] == 0.0 and out["validated_skills"] == []


def test_skill_validation_score_is_proportional():
    projects = [{"title": "P", "description": "uses python only"}]
    out = s.validate_skills_with_projects(["python", "rust"], projects, [], _Emb(), threshold=2.0)
    assert out["validation_percentage"] == 0.5
    assert out["validation_score"] == 7.5


def test_skill_validation_checks_project_technologies_and_aliases():
    projects = [{"title": "ATS", "description": "Built web app with Groq", "technologies": ["Tailwind", "SQLite"]}]
    out = s.validate_skills_with_projects(
        ["TailwindCSS", "SQLite", "LLM APIs (Groq, Gemini)"], projects, [], _Emb(), threshold=2.0
    )
    validated = [v["skill"] for v in out["validated_skills"]]
    assert validated == ["TailwindCSS", "SQLite", "LLM APIs (Groq, Gemini)"]


def test_skill_validation_checks_achievements():
    out = s.validate_skills_with_projects(
        ["C++"], [], [], _Emb(), threshold=2.0,
        achievements=["Solved 500+ LeetCode and Codeforces problems in C++"],
    )
    assert [v["skill"] for v in out["validated_skills"]] == ["C++"]
    assert out["validated_skills"][0]["projects"] == ["Achievements / Coding Profiles"]


def test_skill_validation_bidirectional_aliases_boundaries_and_soft_skills():
    projects = [{"title": "Web", "description": "Built REST API using Postgres, HTML, and JavaScript"}]
    out = s.validate_skills_with_projects(
        ["PostgreSQL", "HTML5", "REST APIs", "Java", "Leadership", "Communication"],
        projects, [], _Emb(), threshold=2.0,
    )
    assert [v["skill"] for v in out["validated_skills"]] == ["PostgreSQL", "HTML5", "REST APIs"]
    # 'Java' must not match 'JavaScript'; soft skills must not pollute unvalidated_skills
    assert out["unvalidated_skills"] == ["Java"]


def test_location_detection_flags_zip_codes(fake_nlp):
    res = s.detect_location_info("Lives at 12345 area", fake_nlp)
    assert res["privacy_risk"] == "high" and res["penalty_applied"] == 4.0


def test_score_interpretation_bands():
    assert s._generate_score_interpretation(95).startswith("Excellent")
    assert s._generate_score_interpretation(75).startswith("Good")
    assert s._generate_score_interpretation(10).startswith("Poor")
