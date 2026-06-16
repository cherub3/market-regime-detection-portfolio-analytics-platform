"""
Layout helper components.

Reusable page-structure primitives: headers, dividers, source captions,
and footer. No business logic, no data access.
"""

import streamlit as st


def page_header(title: str, subtitle: str = None) -> None:
    """Render a page title and optional subtitle."""
    st.title(title)
    if subtitle:
        st.markdown(f'<p class="page-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def section_divider() -> None:
    """Render a thin horizontal divider between page sections."""
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


def source_caption(notebook_number: int, filename: str) -> None:
    """Render a small italic caption indicating the data source of a chart/table."""
    st.markdown(
        f'<p class="source-caption">Source: Notebook {notebook_number:02d} '
        f"&mdash; outputs/{filename}</p>",
        unsafe_allow_html=True,
    )


def footer() -> None:
    """Render a consistent page footer."""
    section_divider()
    st.caption(
        "Market Regime Detection & Portfolio Analytics Platform "
        "&mdash; built on Notebooks 01-07."
    )
