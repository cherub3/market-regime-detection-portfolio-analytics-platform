"""
Data Acquisition & Validation Layer
Market Regime Detection & Portfolio Analytics Platform

Downloads market, sector and macroeconomic data, validates it,
and writes clean CSVs to data/raw/ for use by downstream notebooks.

Run from anywhere:
    python scripts/data_collection.py
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------------------
# PROJECT PATHS (reproducible regardless of working directory)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
START_DATE = "2015-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

MARKET_TICKERS = ["SPY", "QQQ", "IWM", "GLD", "TLT", "^VIX"]
SECTOR_TICKERS = ["XLK", "XLF", "XLE", "XLV", "XLP", "XLY"]

# FRED series downloaded via public CSV endpoint (no API key required)
MACRO_SERIES = {
    "FEDFUNDS": "Effective Federal Funds Rate (%)",
    "DGS10": "10-Year Treasury Constant Maturity Rate (%)",
    "DGS2": "2-Year Treasury Constant Maturity Rate (%)",
    "UNRATE": "Civilian Unemployment Rate (%)",
    "CPIAUCSL": "Consumer Price Index for All Urban Consumers (Index 1982-84=100)",
}

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

# Yahoo Finance fallback tickers used if a FRED series is unreachable
# (FRED's CDN intermittently returns 504 for some daily Treasury series).
# ^TNX is the CBOE 10-Year Treasury Note yield index, quoted directly in percent.
YAHOO_FALLBACK_TICKERS = {
    "DGS10": "^TNX",
}

# U.S. Treasury daily par yield curve CSV (official government source, no API key).
# Used as a fallback for DGS2 when FRED's fredgraph.csv endpoint is unavailable.
TREASURY_PAR_YIELD_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
TREASURY_FALLBACK_COLUMNS = {
    "DGS2": "2 Yr",
}

MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------
log_file = LOG_DIR / f"data_collection_{datetime.today().strftime('%Y%m%d_%H%M%S')}.log"

logger = logging.getLogger("data_collection")
logger.setLevel(logging.INFO)
logger.handlers.clear()

_formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(_formatter)
logger.addHandler(_console_handler)

_file_handler = logging.FileHandler(log_file, encoding="utf-8")
_file_handler.setFormatter(_formatter)
logger.addHandler(_file_handler)


class PipelineError(Exception):
    """Raised when the pipeline cannot continue due to a fatal data issue."""


# ---------------------------------------------------------------------------
# DOWNLOAD HELPERS
# ---------------------------------------------------------------------------
def _retry(func, *args, label: str, **kwargs):
    """Call func with retries; raise PipelineError if all attempts fail."""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - we want to catch & retry any download error
            last_err = exc
            logger.warning(
                "[WARN] Attempt %d/%d failed for %s: %s", attempt, MAX_RETRIES, label, exc
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
    raise PipelineError(f"Failed to fetch {label} after {MAX_RETRIES} attempts: {last_err}")


def download_price_data(tickers: list[str], label: str) -> pd.DataFrame:
    """Download adjusted close prices for a list of tickers from Yahoo Finance.

    Returns a wide DataFrame indexed by Date with one column per ticker.
    """

    def _fetch():
        raw = yf.download(
            tickers,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
        )
        if raw.empty:
            raise PipelineError(f"{label}: Yahoo Finance returned an empty dataset.")

        # yf.download returns a MultiIndex column DataFrame when multiple tickers
        # are requested; normalize to a simple wide frame of Close prices.
        if isinstance(raw.columns, pd.MultiIndex):
            close_cols = {}
            for ticker in tickers:
                if (ticker, "Close") in raw.columns:
                    close_cols[ticker] = raw[(ticker, "Close")]
                else:
                    logger.warning("[WARN] %s: 'Close' column missing for %s", label, ticker)
            wide = pd.DataFrame(close_cols)
        else:
            # single ticker requested
            wide = raw[["Close"]].rename(columns={"Close": tickers[0]})

        wide.index.name = "Date"
        return wide

    return _retry(_fetch, label=label)


def download_treasury_par_yield(series_id: str) -> pd.Series:
    """Download a Treasury par-yield column from the official Treasury.gov CSV endpoint.

    Covers START_DATE..END_DATE by requesting one CSV per calendar year and
    concatenating them. Used as a fallback when FRED is unavailable.
    """
    column_name = TREASURY_FALLBACK_COLUMNS[series_id]
    start_year = pd.Timestamp(START_DATE).year
    end_year = pd.Timestamp(END_DATE).year

    frames = []
    for year in range(start_year, end_year + 1):
        def _fetch():
            url = TREASURY_PAR_YIELD_URL.format(year=year)
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            from io import StringIO

            df = pd.read_csv(StringIO(resp.text))
            if column_name not in df.columns:
                raise PipelineError(f"Treasury CSV for {year} missing column '{column_name}'")
            df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
            df[series_id] = pd.to_numeric(df[column_name], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
            return df[series_id]

        frames.append(_retry(_fetch, label=f"Treasury:{series_id}:{year}"))

    series = pd.concat(frames).sort_index()
    return series[~series.index.duplicated(keep="last")]


def download_fred_series(series_id: str) -> pd.Series:
    """Download a single macro series from the public FRED CSV endpoint (no API key)."""

    def _fetch():
        url = FRED_CSV_URL.format(series_id=series_id)
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()

        from io import StringIO

        df = pd.read_csv(StringIO(resp.text))
        if df.empty or df.shape[1] < 2:
            raise PipelineError(f"FRED series {series_id} returned no data.")

        df.columns = ["Date", series_id]
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date")
        return df[series_id]

    return _retry(_fetch, label=f"FRED:{series_id}")


# ---------------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------------
def validate_dataset(
    df: pd.DataFrame,
    name: str,
    expected_columns: list[str],
    expected_start: str = START_DATE,
) -> dict:
    """Run the standard validation suite on a dataset and return a report dict."""

    report: dict = {"name": name}

    # 1. Empty-data validation
    if df is None or df.empty:
        raise PipelineError(f"{name}: dataset is empty after download.")

    # 2. Shape validation
    report["shape"] = df.shape
    if df.shape[0] < 100:
        logger.warning("[WARN] %s: unusually low row count (%d)", name, df.shape[0])

    # 3. Column validation
    missing_cols = [c for c in expected_columns if c not in df.columns]
    report["missing_columns"] = missing_cols
    if missing_cols:
        logger.warning("[WARN] %s: missing expected columns: %s", name, missing_cols)

    # 4. Date-range validation
    report["date_min"] = df.index.min()
    report["date_max"] = df.index.max()
    expected_start_ts = pd.Timestamp(expected_start)
    if df.index.min() > expected_start_ts + pd.Timedelta(days=10):
        logger.warning(
            "[WARN] %s: data starts later than expected (%s vs requested %s)",
            name,
            df.index.min().date(),
            expected_start,
        )

    # 5. Missing-value validation
    missing_counts = df.isna().sum()
    report["missing_values"] = missing_counts.to_dict()
    total_missing = int(missing_counts.sum())
    if total_missing > 0:
        logger.info(
            "[INFO] %s: %d missing values found (will be forward-filled where appropriate)",
            name,
            total_missing,
        )

    # 6. Duplicate validation
    duplicate_count = int(df.index.duplicated().sum())
    report["duplicate_dates"] = duplicate_count
    if duplicate_count > 0:
        logger.warning("[WARN] %s: %d duplicate dates found and will be dropped", name, duplicate_count)

    # 7. Ticker / series coverage validation
    covered = [c for c in expected_columns if c in df.columns and df[c].notna().sum() > 0]
    report["covered_columns"] = covered
    not_covered = [c for c in expected_columns if c not in covered]
    if not_covered:
        logger.warning("[WARN] %s: no data retrieved for: %s", name, not_covered)

    return report


# ---------------------------------------------------------------------------
# CLEANING
# ---------------------------------------------------------------------------
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate dates, sort index, forward-fill gaps."""
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()
    df = df.ffill()
    return df


# ---------------------------------------------------------------------------
# DATA QUALITY REPORT
# ---------------------------------------------------------------------------
def print_quality_report(df: pd.DataFrame, name: str, expected_columns: list[str]) -> None:
    print(f"\n{'=' * 60}")
    print(f"DATA QUALITY REPORT: {name}")
    print(f"{'=' * 60}")
    print(f"Date range       : {df.index.min().date()} -> {df.index.max().date()}")
    print(f"Rows             : {df.shape[0]}")
    print(f"Columns          : {df.shape[1]} -> {list(df.columns)}")
    print(f"Missing values   :\n{df.isna().sum().to_string()}")
    print(f"Duplicate dates  : {int(df.index.duplicated().sum())}")
    print(f"Latest date      : {df.index.max().date()}")
    covered = [c for c in expected_columns if c in df.columns]
    print(f"Coverage         : {len(covered)}/{len(expected_columns)} expected series present")


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def main() -> None:
    logger.info("[INFO] Download started")
    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Date range: %s to %s", START_DATE, END_DATE)

    # --- Market data -----------------------------------------------------
    try:
        market_df = download_price_data(MARKET_TICKERS, label="Market data")
        market_df = clean_dataset(market_df)
        logger.info("[INFO] Market data downloaded")
    except PipelineError as exc:
        logger.error("[ERROR] %s", exc)
        logger.error("[ERROR] Check your internet connection and Yahoo Finance availability.")
        sys.exit(1)

    # --- Sector data -------------------------------------------------------
    try:
        sector_df = download_price_data(SECTOR_TICKERS, label="Sector data")
        sector_df = clean_dataset(sector_df)
        logger.info("[INFO] Sector data downloaded")
    except PipelineError as exc:
        logger.error("[ERROR] %s", exc)
        logger.error("[ERROR] Check your internet connection and Yahoo Finance availability.")
        sys.exit(1)

    # --- Macro data ----------------------------------------------------------
    macro_series_list = []
    failed_series = []
    for series_id in MACRO_SERIES:
        try:
            s = download_fred_series(series_id)
            macro_series_list.append(s)
            logger.info("[INFO] FRED series downloaded: %s", series_id)
        except PipelineError as exc:
            logger.error("[ERROR] %s", exc)
            fallback_ticker = YAHOO_FALLBACK_TICKERS.get(series_id)
            if fallback_ticker:
                try:
                    logger.info(
                        "[INFO] Falling back to Yahoo Finance ticker %s for %s",
                        fallback_ticker,
                        series_id,
                    )
                    yahoo_df = download_price_data([fallback_ticker], label=f"Fallback {series_id}")
                    s = yahoo_df[fallback_ticker].rename(series_id)
                    macro_series_list.append(s)
                    logger.info("[INFO] %s sourced from Yahoo Finance fallback (%s)", series_id, fallback_ticker)
                    continue
                except PipelineError as fallback_exc:
                    logger.error("[ERROR] Yahoo fallback for %s also failed: %s", series_id, fallback_exc)

            if series_id in TREASURY_FALLBACK_COLUMNS:
                try:
                    logger.info("[INFO] Falling back to Treasury.gov par-yield CSV for %s", series_id)
                    s = download_treasury_par_yield(series_id)
                    macro_series_list.append(s)
                    logger.info("[INFO] %s sourced from Treasury.gov fallback", series_id)
                    continue
                except PipelineError as fallback_exc:
                    logger.error("[ERROR] Treasury.gov fallback for %s also failed: %s", series_id, fallback_exc)

            failed_series.append(series_id)

    if not macro_series_list:
        logger.error("[ERROR] No macro series could be downloaded from FRED.")
        logger.error("[ERROR] Check your internet connection or FRED availability.")
        sys.exit(1)

    macro_df = pd.concat(macro_series_list, axis=1, sort=True)
    macro_df.index.name = "Date"
    macro_df = clean_dataset(macro_df)
    macro_df = macro_df[macro_df.index >= pd.Timestamp(START_DATE)]
    for series_id in failed_series:
        macro_df[series_id] = np.nan
    macro_df = macro_df[list(MACRO_SERIES.keys())]
    if failed_series:
        logger.warning("[WARN] The following macro series failed to download: %s", failed_series)
    logger.info("[INFO] Macro data downloaded")

    # --- Validation ----------------------------------------------------------
    validate_dataset(market_df, "Market data", MARKET_TICKERS)
    validate_dataset(sector_df, "Sector data", SECTOR_TICKERS)
    validate_dataset(macro_df, "Macro data", list(MACRO_SERIES.keys()))
    logger.info("[INFO] Validation completed")

    # --- Save ----------------------------------------------------------------
    market_path = DATA_RAW_DIR / "market_data.csv"
    sector_path = DATA_RAW_DIR / "sector_data.csv"
    macro_path = DATA_RAW_DIR / "macro_data.csv"

    market_df.to_csv(market_path)
    sector_df.to_csv(sector_path)
    macro_df.to_csv(macro_path)
    logger.info("[INFO] Files saved")
    logger.info("  - %s", market_path)
    logger.info("  - %s", sector_path)
    logger.info("  - %s", macro_path)

    # --- Quality reports -----------------------------------------------------
    print_quality_report(market_df, "Market Data", MARKET_TICKERS)
    print_quality_report(sector_df, "Sector Data", SECTOR_TICKERS)
    print_quality_report(macro_df, "Macro Data", list(MACRO_SERIES.keys()))

    logger.info("[SUCCESS] Pipeline completed")


if __name__ == "__main__":
    main()
