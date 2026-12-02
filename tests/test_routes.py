"""API tests. The heavy pieces (file parsing, LLM pipeline, Supabase) are replaced with fakes."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.auth import get_current_user
from backend.api.routes import router

PIPELINE_RESULT = {
    "ats_score": 72.5,
    "ATS_score": 72.5,
    "component_scores": {
        "formatting": 15.0, "keywords": 18.0, "content": 17.0,
        "skill_validation": 10.0, "ats_compatibility": 12.0,
    },
    "issues_summary": ["Add more quantified results"],
    "detailed_feedback": [],
    "jd_comparison": {
        "match_percentage": 64.2, "semantic_similarity": 0.512,
        "matched_keywords": ["python"], "missing_keywords": ["kafka"], "skills_gap": ["kafka"],
    },
    "skills": ["python", "sql"],
    "matched_keywords": ["python"],
    "missing_keywords": ["kafka"],
    "interpretation": "Good!",
    "skill_validation_details": {
        "validated": [{"skill": "python", "projects": ["P"]}],
        "unvalidated": ["sql"], "total": 2, "validated_count": 1, "validation_pct": 50.0,
    },
}


@pytest.fixture
def client(monkeypatch, fake_embedder, fake_nlp):
    app = FastAPI()
    app.include_router(router)
    app.state.nlp = fake_nlp
    app.state.embedder = fake_embedder
    app.dependency_overrides[get_current_user] = lambda: "user-1"

    import backend.services.resume_analyzer as analyzer
    import backend.services.resume_parser as parser
    import backend.database.supabase_db as db

    monkeypatch.setattr(parser, "parse_resume_file", lambda data, name: ("resume text", {}))
    monkeypatch.setattr(analyzer, "analyze_full_resume", lambda **kw: dict(PIPELINE_RESULT))

    async def fake_save(user_id, filename, result):
        return "analysis-1"

    monkeypatch.setattr(db, "save_analysis", fake_save)
    return TestClient(app)


def upload(client, name="cv.pdf", jd=""):
    return client.post(
        "/api/v1/analyze-resume",
        files={"resume": (name, b"%PDF-fake", "application/pdf")},
        data={"job_description": jd},
    )


def test_health_reports_models_loaded(client):
    body = client.get("/api/v1/health").json()
    assert body == {"status": "healthy", "nlp_loaded": True, "embedder_loaded": True}


def test_analyze_returns_scores_and_jd_match(client):
    r = upload(client, jd="python kafka")
    assert r.status_code == 200
    body = r.json()
    assert body["ATS_score"] == 72.5
    assert body["component_scores"]["keywords"] == 18.0
    assert body["jd_match_analysis"]["match_percentage"] == 64.2
    assert body["keyword_match"] == 64.2


def test_analyze_without_jd_still_works(client, monkeypatch):
    import backend.services.resume_analyzer as analyzer

    no_jd = {**PIPELINE_RESULT, "jd_comparison": None}
    monkeypatch.setattr(analyzer, "analyze_full_resume", lambda **kw: dict(no_jd))
    r = upload(client)
    assert r.status_code == 200
    assert r.json()["jd_match_analysis"] is None
    assert r.json()["keyword_match"] == 0.0


def test_unreadable_file_returns_422(client, monkeypatch):
    import backend.services.resume_parser as parser

    def boom(data, name):
        raise ValueError("corrupt pdf")

    monkeypatch.setattr(parser, "parse_resume_file", boom)
    r = upload(client)
    assert r.status_code == 422
    assert "corrupt pdf" in r.json()["detail"]


def test_pipeline_failure_returns_500(client, monkeypatch):
    import backend.services.resume_analyzer as analyzer

    def boom(**kw):
        raise RuntimeError("llm down")

    monkeypatch.setattr(analyzer, "analyze_full_resume", boom)
    assert upload(client).status_code == 500


def test_database_failure_does_not_break_the_response(client, monkeypatch):
    import backend.database.supabase_db as db

    async def fail(user_id, filename, result):
        raise RuntimeError("supabase down")

    monkeypatch.setattr(db, "save_analysis", fail)
    assert upload(client).status_code == 200


def test_missing_file_is_rejected_by_validation(client):
    assert client.post("/api/v1/analyze-resume", data={"job_description": "x"}).status_code == 422


def test_protected_routes_require_a_token(fake_embedder, fake_nlp):
    app = FastAPI()
    app.include_router(router)
    app.state.nlp, app.state.embedder = fake_nlp, fake_embedder
    c = TestClient(app)  # no dependency override: real auth runs
    assert c.get("/api/v1/history").status_code == 401
    assert c.post("/api/v1/analyze-resume", files={"resume": ("a.pdf", b"x")}).status_code == 401
    assert c.delete("/api/v1/history/abc").status_code == 401


def test_delete_unknown_history_entry_is_404(client, monkeypatch):
    import backend.database.supabase_db as db

    async def none(analysis_id, user_id):
        return False

    monkeypatch.setattr(db, "delete_analysis", none)
    assert client.delete("/api/v1/history/missing").status_code == 404
