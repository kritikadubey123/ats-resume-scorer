"""The Groq call is always replaced with a fake, so no network or API key is needed."""
import json

import pytest

from backend.services import groq_parser as gp

GOOD = {"name": "A", "skills": ["python"], "experience": [], "projects": []}


class FakeLLM:
    """Replaces gp._call_groq and records how many times it was called."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, client, system_prompt, user_prompt):
        self.calls += 1
        return self.replies[min(self.calls - 1, len(self.replies) - 1)]


@pytest.fixture(autouse=True)
def no_real_client(monkeypatch):
    monkeypatch.setattr(gp, "_get_client", lambda: object())


def use(monkeypatch, *replies):
    fake = FakeLLM(*replies)
    monkeypatch.setattr(gp, "_call_groq", fake)
    return fake


# ---------- _try_parse_json ----------
def test_parse_plain_json():
    assert gp._try_parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_inside_code_fence():
    assert gp._try_parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_with_text_around_it():
    assert gp._try_parse_json('Sure! Here it is:\n{"a": 1}\nHope that helps.') == {"a": 1}


def test_parse_rejects_garbage_and_non_objects():
    assert gp._try_parse_json("not json at all") is None
    assert gp._try_parse_json("[1, 2, 3]") is None


# ---------- parse_resume ----------
def test_valid_first_response_makes_exactly_one_llm_call(monkeypatch):
    fake = use(monkeypatch, json.dumps(GOOD))
    out = gp.parse_resume("resume text")
    assert fake.calls == 1
    assert out["skills"] == ["python"]


def test_invalid_then_valid_retries_once_and_succeeds(monkeypatch):
    fake = use(monkeypatch, "oops not json", json.dumps(GOOD))
    out = gp.parse_resume("resume text")
    assert fake.calls == 2
    assert out["name"] == "A"


def test_invalid_twice_raises_value_error(monkeypatch):
    fake = use(monkeypatch, "bad", "still bad")
    with pytest.raises(ValueError):
        gp.parse_resume("resume text")
    assert fake.calls == 2


def test_missing_fields_are_filled_with_defaults(monkeypatch):
    use(monkeypatch, json.dumps({"name": "A"}))
    out = gp.parse_resume("x")
    for key in ("skills", "experience", "education", "projects", "keywords", "action_verbs"):
        assert out[key] == []
    assert out["professional_summary"] == ""


def test_bad_types_are_repaired(monkeypatch):
    payload = {
        "skills": "python, sql",  # should be a list
        "experience": [{"job_title": "Dev", "duration_months": "6 months"}],
        "projects": [{"title": "P"}],
    }
    use(monkeypatch, json.dumps(payload))
    out = gp.parse_resume("x")
    assert out["skills"] == []
    assert out["experience"][0]["duration_months"] == 0
    assert out["projects"][0]["technologies"] == []


def test_very_long_resume_text_is_truncated_in_the_prompt(monkeypatch):
    seen = {}

    def fake(client, system_prompt, user_prompt):
        seen["prompt"] = user_prompt
        return json.dumps(GOOD)

    monkeypatch.setattr(gp, "_call_groq", fake)
    gp.parse_resume("x" * 200_000)
    assert len(seen["prompt"]) < 60_000


# ---------- parse_job_description ----------
def test_jd_valid_response_single_call(monkeypatch):
    fake = use(monkeypatch, json.dumps({"job_title": "SDE", "keywords": ["python"]}))
    out = gp.parse_job_description("jd text")
    assert fake.calls == 1
    assert out["required_skills"] == [] and out["keywords"] == ["python"]


def test_jd_invalid_twice_raises(monkeypatch):
    use(monkeypatch, "bad", "bad")
    with pytest.raises(ValueError):
        gp.parse_job_description("jd text")


# ---------- client / model ----------
def test_client_requires_api_key(monkeypatch):
    monkeypatch.undo()  # drop the autouse stub of _get_client
    monkeypatch.setattr(gp, "_client", None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError):
        gp._get_client()


def test_model_name_is_the_one_documented():
    assert gp.GROQ_MODEL == "openai/gpt-oss-120b"
