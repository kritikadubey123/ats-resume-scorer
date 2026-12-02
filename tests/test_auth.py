import time

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from backend.api import auth

SECRET = "test-secret-with-enough-length-for-hs256-1234"


def creds(token):
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def make_token(secret=SECRET, **claims):
    payload = {"sub": "user-1", "aud": "authenticated", "exp": int(time.time()) + 600}
    payload.update(claims)
    return jwt.encode({k: v for k, v in payload.items() if v is not None}, secret, algorithm="HS256")


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setattr(auth, "SUPABASE_JWT_SECRET", SECRET)
    monkeypatch.setattr(auth, "SUPABASE_URL", "")


def test_missing_header_is_401():
    with pytest.raises(HTTPException) as e:
        auth.get_current_user(None)
    assert e.value.status_code == 401


def test_valid_token_returns_user_id():
    assert auth.get_current_user(creds(make_token())) == "user-1"


def test_expired_token_is_401():
    with pytest.raises(HTTPException) as e:
        auth.get_current_user(creds(make_token(exp=int(time.time()) - 10)))
    assert e.value.status_code == 401 and "expired" in e.value.detail.lower()


def test_wrong_signature_is_401():
    with pytest.raises(HTTPException) as e:
        auth.get_current_user(creds(make_token(secret="x" * 40)))
    assert e.value.status_code == 401


def test_wrong_audience_is_401():
    with pytest.raises(HTTPException) as e:
        auth.get_current_user(creds(make_token(aud="someone-else")))
    assert e.value.status_code == 401


def test_token_without_subject_is_401():
    with pytest.raises(HTTPException) as e:
        auth.get_current_user(creds(make_token(sub=None)))
    assert e.value.status_code == 401


def test_garbage_token_is_401():
    with pytest.raises(HTTPException) as e:
        auth.get_current_user(creds("not.a.jwt"))
    assert e.value.status_code == 401


def test_server_without_auth_config_returns_500(monkeypatch):
    monkeypatch.setattr(auth, "SUPABASE_JWT_SECRET", "")
    with pytest.raises(HTTPException) as e:
        auth.get_current_user(creds(make_token()))
    assert e.value.status_code == 500
