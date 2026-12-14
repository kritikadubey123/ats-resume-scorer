from typing import Any, Dict

import streamlit as st

from frontend.components._helpers import get_score_color, get_score_emoji


# Component max scores match backend/core/config.py SCORE_WEIGHTS.
# (Backend returns each component's score on its own scale, not 0–100.)
COMPONENTS = [
    ("Formatting",        "formatting",        20),
    ("Keywords & Skills", "keywords",          25),
    ("Content Quality",   "content",           25),
    ("Skill Validation",  "skill_validation",  15),
    ("ATS Compatibility", "ats_compatibility", 15),
]


def display_overall_score(analysis: Dict[str, Any]) -> None:
    """Clean executive score card with a short interpretation line."""
    score = float(analysis.get("ATS_score", analysis.get("ats_score", 0)))
    interpretation = analysis.get("interpretation", "")
    text_color, bg_color = get_score_color(score)
    band = get_score_emoji(score)

    st.markdown("## Analysis Results")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown(
            f"""
            <div style="text-align:center; padding:1.75rem 2rem; background-color:{bg_color};
                        border:1px solid {text_color}33; border-radius:12px;">
                <span style="display:inline-block; font-size:0.75rem; font-weight:700;
                             letter-spacing:0.06em; color:{text_color};
                             background:#ffffff; padding:0.2rem 0.65rem; border-radius:999px;
                             border:1px solid {text_color}44; margin-bottom:0.5rem;">
                    {band}
                </span>
                <h1 style="color:{text_color}; font-size:4rem; margin:0.25rem 0 0; font-weight:700;">
                    {score:.0f}<span style="font-size:1.5rem; color:#64748b; font-weight:500;"> / 100</span>
                </h1>
                <h3 style="color:#0f172a; margin:0.4rem 0 0.25rem; font-size:1.1rem;">Overall ATS Score</h3>
                <p style="color:#475569; margin:0; font-size:0.95rem;">{interpretation}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def display_score_breakdown(analysis: Dict[str, Any]) -> None:
    """Five progress bars, one per scoring component."""
    component_scores = analysis.get("component_scores") or {}
    st.markdown("### Score Breakdown")

    left, right = st.columns(2)
    for i, (label, key, max_score) in enumerate(COMPONENTS):
        value = float(component_scores.get(key, 0))
        percentage = value / max_score if max_score else 0
        bar_color = "#16a34a" if percentage >= 0.8 else "#d97706" if percentage >= 0.6 else "#dc2626"

        with left if i % 2 == 0 else right:
            st.markdown(f"**{label}**")
            st.markdown(
                f"""
                <div style="background-color:#e2e8f0; border-radius:999px; height:10px; margin-bottom:6px;">
                    <div style="background-color:{bar_color}; width:{percentage * 100}%;
                                height:100%; border-radius:999px; transition:width 0.5s;"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"{value:.0f} / {max_score}")