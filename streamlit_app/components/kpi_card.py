"""
KPI card component.

Reusable wrapper around st.metric() inside a bordered container for a
consistent "card" look across pages.
"""

import streamlit as st


def render_kpi_card(label: str, value, delta=None, help_text: str = None, status: str = None) -> None:
    """
    Render a single KPI card.

    Parameters
    ----------
    label     : metric label (e.g. "Current Regime")
    value     : metric value, already formatted as a string (or number)
    delta     : optional delta value/string shown under the metric
    help_text : optional tooltip text
    status    : optional status flag — "good" | "warning" | "bad" | None.
                Used only to pick the delta_color for st.metric.
    """
    delta_color = "normal"
    if status == "good":
        delta_color = "normal"
    elif status == "warning":
        delta_color = "off"
    elif status == "bad":
        delta_color = "inverse"

    with st.container(border=True):
        st.metric(label=label, value=value, delta=delta, delta_color=delta_color, help=help_text)


def render_kpi_row(cards: list) -> None:
    """
    Render a row of KPI cards.

    Parameters
    ----------
    cards : list of dicts, each with keys matching render_kpi_card's
            parameters: label, value, delta, help_text, status.
    """
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            render_kpi_card(
                label=card.get("label"),
                value=card.get("value"),
                delta=card.get("delta"),
                help_text=card.get("help_text"),
                status=card.get("status"),
            )
