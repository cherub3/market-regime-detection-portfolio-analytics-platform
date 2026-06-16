"""
Validation layer for the Market Regime Detection & Portfolio Analytics Platform.

Mirrors the validation philosophy established in Notebooks 05-07:
fail clearly, name the missing/invalid file, and tell the user what to do
about it (re-run a specific notebook). No silent fallbacks.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from utils.constants import EXPECTED_COLUMNS, FILES, FILE_TIERS, HEALTH_STATUS_OK, HEALTH_STATUS_MISSING, HEALTH_STATUS_INVALID


def file_exists(path: Path) -> bool:
    """Return True if the given path exists and is a file."""
    return path.exists() and path.is_file()


def validate_schema(df: pd.DataFrame, name: str, expected_cols: Optional[list] = None) -> None:
    """
    Validate that a DataFrame has the expected columns and is non-empty.

    Raises ValueError with an actionable message on failure.
    """
    if expected_cols is None:
        expected_cols = EXPECTED_COLUMNS.get(name, [])

    if df is None:
        raise ValueError(f"'{name}' could not be loaded (received None).")

    if df.empty:
        raise ValueError(
            f"'{name}' loaded but contains 0 rows. "
            f"Re-run the source notebook to regenerate this file."
        )

    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"'{name}' is missing expected column(s) {missing}. "
            f"The notebook that produces this file may have changed — "
            f"re-run it to regenerate '{FILES[name][0]}'."
        )


def safe_dataframe_check(df: Optional[pd.DataFrame], name: str) -> bool:
    """
    Lightweight, non-raising check used by pages before rendering a chart/table.

    Returns True if df is a non-empty DataFrame, False otherwise.
    """
    return isinstance(df, pd.DataFrame) and not df.empty


def validate_all(data: dict, errors: dict) -> dict:
    """
    Build a per-file health status map for every entry in FILES.

    Parameters
    ----------
    data   : dict of name -> loaded object (DataFrame or str), as returned by load_all_data()
    errors : dict of name -> error message string for files that failed to load

    Returns
    -------
    dict of name -> "ok" | "missing" | "invalid"
    """
    status = {}
    for name in FILES:
        if name in errors:
            err_msg = errors[name].lower()
            if "not found" in err_msg or "no such file" in err_msg:
                status[name] = HEALTH_STATUS_MISSING
            else:
                status[name] = HEALTH_STATUS_INVALID
        elif name in data:
            status[name] = HEALTH_STATUS_OK
        else:
            status[name] = HEALTH_STATUS_MISSING
    return status


def summarize_health(status: dict) -> dict:
    """
    Summarize a health-status map into counts and an overall flag.

    Returns
    -------
    dict with keys: total, ok, missing, invalid, tier1_failed (bool),
    overall ("ok" | "degraded" | "critical")
    """
    total = len(status)
    ok = sum(1 for v in status.values() if v == HEALTH_STATUS_OK)
    missing = sum(1 for v in status.values() if v == HEALTH_STATUS_MISSING)
    invalid = sum(1 for v in status.values() if v == HEALTH_STATUS_INVALID)

    tier1_failed = any(
        status.get(name) != HEALTH_STATUS_OK
        for name, tier in FILE_TIERS.items()
        if tier == 1
    )

    if tier1_failed:
        overall = "critical"
    elif missing or invalid:
        overall = "degraded"
    else:
        overall = "ok"

    return {
        "total": total,
        "ok": ok,
        "missing": missing,
        "invalid": invalid,
        "tier1_failed": tier1_failed,
        "overall": overall,
    }
