"""Shared test fixtures.

No test here downloads a model or calls the Groq API: the embedder, the spaCy
pipeline and the LLM call are all replaced with small deterministic fakes, so
the suite runs in seconds and works offline.
"""
import re
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# `sentence_transformers` is only needed for type hints in the services, so if it is
# not installed (e.g. on CI) a stub is enough. Locally the real package is used.
try:  # pragma: no cover
    import sentence_transformers  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("sentence_transformers")

    class SentenceTransformer:  # noqa: D401
        def __init__(self, *a, **k):
            raise RuntimeError("stub: use the fake_embedder fixture")

    stub.SentenceTransformer = SentenceTransformer
    sys.modules["sentence_transformers"] = stub


class FakeEmbedder:
    """Deterministic bag-of-words 'embedding': same words -> similar vectors."""

    DIM = 64

    def encode(self, text, convert_to_tensor=False):
        vec = np.zeros(self.DIM, dtype=float)
        for tok in re.findall(r"[a-z0-9+#.]+", (text or "").lower()):
            vec[zlib.crc32(tok.encode()) % self.DIM] += 1.0
        return vec


class ZeroEmbedder:
    """Returns an all-zero vector, which makes cosine similarity 0/0."""

    def encode(self, text, convert_to_tensor=False):
        return np.zeros(8, dtype=float)


class _Chunk:
    def __init__(self, text):
        self.text = text


class _Doc:
    def __init__(self, text):
        self.ents = []
        self.noun_chunks = [
            _Chunk(w) for w in re.findall(r"[A-Za-z][A-Za-z+#.]+", text)
        ]


class FakeNLP:
    def __call__(self, text):
        return _Doc(text)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def zero_embedder():
    return ZeroEmbedder()


@pytest.fixture
def fake_nlp():
    return FakeNLP()


@pytest.fixture
def parsed_resume():
    """A realistic structured resume, shaped like groq_parser's output."""
    return {
        "name": "Test User",
        "email": "t@example.com",
        "phone": "123",
        "linkedin": None,
        "github": None,
        "professional_summary": "Backend developer focused on FastAPI services and NLP.",
        "skills": ["Python", "FastAPI", "SQL", "Docker", "scikit-learn"],
        "experience": [
            {
                "job_title": "Backend Intern",
                "company": "Acme",
                "start_date": "Jun 2025",
                "end_date": "Aug 2025",
                "duration_months": 2,
                "description": "Built FastAPI endpoints backed by SQL and containerised with Docker.",
            }
        ],
        "education": [{"degree": "B.Tech", "institution": "IIT Patna", "year": "2028"}],
        "certifications": [],
        "projects": [
            {
                "title": "Order API",
                "description": "REST API using FastAPI and SQL with pytest tests.",
                "technologies": ["FastAPI", "SQL"],
            }
        ],
        "action_verbs": ["built", "designed", "implemented"],
        "keywords": ["fastapi", "sql", "docker", "rest api", "pytest"],
    }
