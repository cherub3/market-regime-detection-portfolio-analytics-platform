"""
Severity badge component (Risk & Governance Center).

Renders a small colored pill for a risk severity level, using the color
conventions defined in utils.constants.
"""

import streamlit as st

from utils.constants import SEVERITY_COLORS

_SEVERITY_CSS_CLASS = {
    "High": "severity-high",
    "Medium-High": "severity-medium-high",
    "Medium": "severity-medium",
    "Low-Medium": "severity-low-medium",
    "Low": "severity-low",
}


def render_severity_badge(severity: str, render: bool = True) -> str:
    """
    Render (or return) an HTML badge for the given severity level.

    Parameters
    ----------
    severity : "High" | "Medium-High" | "Medium" | "Low-Medium" | "Low"
               (any other value falls back to a gray badge with the raw label)
    render   : if True, render via st.markdown; if False, only return the
               HTML string (useful for embedding inside tables).

    Returns
    -------
    The HTML string for the badge.
    """
    css_class = _SEVERITY_CSS_CLASS.get(severity, "severity-medium")
    color = SEVERITY_COLORS.get(severity, "#7f7f7f")
    label = severity if severity is not None else "N/A"

    html = (
        f'<span class="severity-badge {css_class}" style="background-color:{color};">'
        f"{label}</span>"
    )

    if render:
        st.markdown(html, unsafe_allow_html=True)

    return html
