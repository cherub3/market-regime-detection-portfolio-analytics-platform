"""
Data loading layer for the Market Regime Detection & Portfolio Analytics Platform.

Loads CSV/text outputs produced by Notebooks 01-07 from the project-level
`outputs/` directory, validates them, and caches results. No business logic —
pages consume the structured result of load_all_data() via session_state.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.constants import CACHE_TTL_SECONDS, FILES
from utils.validation import validate_schema

# ---------------------------------------------------------------------------
# PATH DETECTION
# ---------------------------------------------------------------------------
# This file lives at streamlit_app/utils/data_loader.py -> project root is two
# levels up. outputs/ is a sibling of streamlit_app/ at the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    """
    Load and schema-validate a single CSV output by its FILES registry name.

    Raises FileNotFoundError if the file is missing, and ValueError if the
    schema does not match EXPECTED_COLUMNS.
    """
    filename, index_col, parse_dates, file_type = FILES[name]
    if file_type != "csv":
        raise ValueError(f"'{name}' is registered as file_type='{file_type}', not 'csv'.")

    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"'{filename}' not found in {OUTPUTS_DIR}. "
            f"Re-run the notebook that produces this output."
        )

    if index_col is not None:
        df = pd.read_csv(path, index_col=index_col)
        if parse_dates:
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
    else:
        df = pd.read_csv(path)

    validate_schema(df, name)
    return df


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_text(name: str) -> str:
    """
    Load a text output (briefing/summary) by its FILES registry name.

    Raises FileNotFoundError if the file is missing, and ValueError if empty.
    """
    filename, _, _, file_type = FILES[name]
    if file_type != "text":
        raise ValueError(f"'{name}' is registered as file_type='{file_type}', not 'text'.")

    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"'{filename}' not found in {OUTPUTS_DIR}. "
            f"Re-run the notebook that produces this output (Notebook 07)."
        )

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"'{filename}' exists but is empty. Re-run Notebook 07.")

    return text


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner="Loading platform data...")
def load_all_data() -> dict:
    """
    Load every registered output file.

    Returns
    -------
    dict with keys:
        "data"   : dict of name -> DataFrame or str (successful loads only)
        "errors" : dict of name -> error message string (failed loads only)
    """
    data = {}
    errors = {}

    for name, (_, _, _, file_type) in FILES.items():
        try:
            if file_type == "csv":
                data[name] = load_csv(name)
            elif file_type == "text":
                data[name] = load_text(name)
            else:
                errors[name] = f"Unknown file_type '{file_type}' for '{name}'."
        except Exception as exc:
            errors[name] = str(exc)

    return {"data": data, "errors": errors}


def clear_data_cache() -> None:
    """Clear all cached data loaders (used by the sidebar refresh button)."""
    load_csv.clear()
    load_text.clear()
    load_all_data.clear()
