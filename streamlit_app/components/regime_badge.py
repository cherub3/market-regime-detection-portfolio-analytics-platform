"""
Regime badge component.

Renders a small colored pill for a regime label (Bull / Bear / Neutral),
using the color/icon conventions defined in utils.constants.
"""

import streamlit as st

from utils.constants import REGIME_COLORS, REGIME_ICONS

_REGIME_CSS_CLASS = {
    "Bull": "regime-badge-bull",
    "Bear": "regime-badge-bear",
    "Neutral": "regime-badge-neutral",
}


def render_regime_badge(regime: str, render: bool = True) -> str:
    """
    Render (or return) an HTML badge for the given regime.

    Parameters
    ----------
    regime : "Bull" | "Bear" | "Neutral" (any other value falls back to a
             gray badge with the raw label)
    render : if True, render via st.markdown; if False, only return the
             HTML string (useful for embedding inside tables).

    Returns
    -------
    The HTML string for the badge.
    """
    icon = REGIME_ICONS.get(regime, "")
    css_class = _REGIME_CSS_CLASS.get(regime, "regime-badge-neutral")
    color = REGIME_COLORS.get(regime, "#7f7f7f")
    label = regime if regime is not None else "N/A"

    html = (
        f'<span class="regime-badge {css_class}" style="background-color:{color};">'
        f"{icon} {label}</span>"
    )

    if render:
        st.markdown(html, unsafe_allow_html=True)

    return html
