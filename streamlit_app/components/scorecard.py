"""
Scorecard component.

Renders a DataFrame as a professional scorecard table, converting any
column named "Rating" (numeric 0-5 or 0-1) into filled/empty circle
indicators for a quick-scan executive view.
"""

import pandas as pd
import streamlit as st


def _rating_to_dots(value, max_dots: int = 5) -> str:
    """Convert a numeric rating into a filled/empty-circle string."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)

    if v <= 1:
        filled = round(v * max_dots)
    else:
        filled = round(v)

    filled = max(0, min(max_dots, filled))
    empty = max_dots - filled
    return "●" * filled + "○" * empty


def render_scorecard(df: pd.DataFrame, title: str = None, rating_column: str = "Rating") -> None:
    """
    Render a DataFrame as a scorecard.

    Parameters
    ----------
    df            : the scorecard data
    title         : optional section title rendered above the table
    rating_column : name of a column to render as dot-ratings, if present
    """
    if title:
        st.subheader(title)

    if df is None or df.empty:
        st.info("No scorecard data available.")
        return

    display_df = df.copy()
    if rating_column in display_df.columns:
        display_df[rating_column] = display_df[rating_column].apply(_rating_to_dots)

    st.dataframe(display_df, width="stretch", hide_index=False)
