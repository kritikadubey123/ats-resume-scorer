from backend.core import config


def test_fallback_spacy_model_name_is_valid():
    # a stray quote here would make the fallback load fail with an OSError
    assert config.SPACY_MODEL_SECONDARY == "en_core_web_sm"


def test_cors_origins_have_no_trailing_slash():
    # browsers send Origin without a trailing slash, so "https://x.app/" never matches
    assert all(not o.endswith("/") for o in config.ALLOWED_ORIGINS)


def test_jd_weights_sum_to_one():
    assert abs(config.JD_KEYWORD_WEIGHT + config.JD_SEMANTIC_WEIGHT - 1.0) < 1e-9


def test_score_weights_sum_to_100():
    assert sum(config.SCORE_WEIGHTS.values()) == 100


def test_frontend_url_added_to_cors_without_trailing_slash(monkeypatch):
    import importlib
    monkeypatch.setenv("FRONTEND_URL", "https://example.streamlit.app/")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://a.example.com/, https://b.example.com")
    reloaded = importlib.reload(config)
    try:
        assert "https://example.streamlit.app" in reloaded.ALLOWED_ORIGINS
        assert "https://a.example.com" in reloaded.ALLOWED_ORIGINS
        assert "https://b.example.com" in reloaded.ALLOWED_ORIGINS
        assert all(not o.endswith("/") for o in reloaded.ALLOWED_ORIGINS)
    finally:
        monkeypatch.delenv("FRONTEND_URL", raising=False)
        monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
        importlib.reload(config)
