import os
from typing import Any, Dict, List

import requests
import streamlit as st


DEFAULT_BACKEND_URL = "http://localhost:8000"


def get_backend_url() -> str:
    """Resolve backend URL from BACKEND_URL env var, st.secrets, or localhost default."""
    env_url = os.getenv("BACKEND_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    try:
        secret_url = str(st.secrets["backend"]["url"]).strip()
        if secret_url:
            return secret_url.rstrip("/")
    except Exception:
        pass
    return DEFAULT_BACKEND_URL


def _backend_url() -> str:
    return get_backend_url()


def format_backend_error(exc: Exception) -> str:
    """Turn a `requests` error into a clean user-facing message (hides raw 502 HTML)."""
    if isinstance(exc, requests.ConnectionError):
        return (
            f"Could not reach the backend at `{get_backend_url()}`. "
            "Check that the backend service is running and `BACKEND_URL` is configured."
        )
    if isinstance(exc, requests.Timeout):
        return "The backend took too long to respond (it may still be waking up). Please try again in a moment."
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status = exc.response.status_code
        if status in (502, 503, 504):
            return (
                f"The backend server is temporarily unavailable or waking up (HTTP {status}). "
                "Wait 30–60 seconds and try again."
            )
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            body = (exc.response.text or "").strip()
            detail = "Server returned an unexpected HTML error page." if body.lower().startswith(("<!doctype", "<html")) else body
        return f"Backend returned {status}: {detail}"
    return f"Unexpected error: {exc}"


def _auth_headers(access_token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {access_token}"}


def health_check() -> Dict[str, Any]:
    response = requests.get(f"{_backend_url()}/api/v1/health", timeout=10)
    response.raise_for_status()
    return response.json()


def analyze_resume(
    resume_file,
    access_token: str,
    job_description: str = "",
) -> Dict[str, Any]:
    files = {
        "resume": (resume_file.name, resume_file.getvalue(), resume_file.type),
    }
    data = {"job_description": job_description}
    response = requests.post(
        f"{_backend_url()}/api/v1/analyze-resume",
        files=files,
        data=data,
        headers=_auth_headers(access_token),
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


def get_history(access_token: str) -> List[Dict[str, Any]]:
    response = requests.get(
        f"{_backend_url()}/api/v1/history",
        headers=_auth_headers(access_token),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def delete_history_entry(analysis_id: str, access_token: str) -> None:
    response = requests.delete(
        f"{_backend_url()}/api/v1/history/{analysis_id}",
        headers=_auth_headers(access_token),
        timeout=30,
    )
    response.raise_for_status()


def generate_pdf(analysis_data: Dict[str, Any], access_token: str) -> bytes:
    response = requests.post(
        f"{_backend_url()}/api/v1/generate-pdf",
        json=analysis_data,
        headers=_auth_headers(access_token),
        timeout=60,
    )
    response.raise_for_status()
    return response.content


def get_history_pdf(analysis_id: str, access_token: str) -> bytes:
    response = requests.get(
        f"{_backend_url()}/api/v1/history/{analysis_id}/pdf",
        headers=_auth_headers(access_token),
        timeout=60,
    )
    response.raise_for_status()
    return response.content