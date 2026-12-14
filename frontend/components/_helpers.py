from typing import Tuple


def get_score_color(score: float) -> Tuple[str, str]:
    """Return (text_color, background_color) for a 0–100 score."""
    if score >= 80:
        return "#15803d", "#f0fdf4"  # green
    if score >= 60:
        return "#b45309", "#fffbeb"  # amber
    return "#b91c1c", "#fef2f2"      # red


def get_score_emoji(score: float) -> str:
    """Return a clean band label for the overall score card."""
    if score >= 90:
        return "EXCELLENT"
    if score >= 80:
        return "STRONG"
    if score >= 70:
        return "GOOD"
    if score >= 60:
        return "FAIR"
    return "NEEDS WORK"


def get_severity_style(severity: str) -> Tuple[str, str, str]:
    """
    Return (badge_label, text_color, background_color) for an IssueDetail severity.
    Matches the values the backend emits in `detailed_feedback[].severity_level`.
    """
    level = (severity or "").lower()
    if level in ("critical", "high"):
        return level.upper(), "#b91c1c", "#fef2f2"
    if level == "medium":
        return "MEDIUM", "#b45309", "#fffbeb"
    return "LOW", "#15803d", "#f0fdf4"