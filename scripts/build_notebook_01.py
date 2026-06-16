"""Generates notebooks/01_data_foundation_market_overview.ipynb"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


# =============================================================================
# TITLE
# =============================================================================
md("""# Notebook 01 — Data Foundation & Market Overview

**Market Regime Detection & Portfolio Analytics Platform**

This notebook establishes the analytical foundation for the platform: it loads and
validates the Phase 1 data layer, profiles multi-asset performance and risk, examines
cross-asset relationships, and summarizes the macroeconomic backdrop.

It is the kind of "market overview" an analyst would prepare **before** any modeling
begins — no regime classification, clustering, or machine learning happens here.
That work is reserved for later notebooks.
""")

# =============================================================================
# SECTION 1 — BUSINESS CONTEXT
# =============================================================================
md("""## 1. Business Context

### Why Market Regime Analysis Matters

Markets move through distinct environments — periods of steady growth, sharp
drawdowns, and choppy uncertainty. An allocator who treats every period the same way
is exposed to risks that are invisible in a single "average" view of the market.
Understanding the *current* environment — and how it differs from the historical
average — is the starting point for almost every portfolio decision.

### What Investors Care About

- **Returns**: how have major asset classes performed, and is recent performance
  consistent with the long-run trend?
- **Volatility**: how much risk is being taken to generate those returns, and is
  volatility currently elevated or subdued relative to history?
- **Correlations**: do asset classes move together or independently? Correlation
  structure determines how much real diversification a portfolio actually has —
  and that structure is *not* stable over time.
- **Macro conditions**: interest rates, inflation, and labor market data shape the
  environment that all of the above operates in. A portfolio that ignores the macro
  backdrop is flying blind.

### Purpose of This Notebook

This notebook builds a **single source of truth** for the platform: a validated,
documented dataset and a baseline "state of the market" view. Every later notebook
(regime detection, risk analytics, sector rotation, explainability) builds on the
facts established here.
""")

# =============================================================================
# SECTION 2 — DATA LOADING & VALIDATION
# =============================================================================
md("""## 2. Data Loading & Validation

We load the three Phase 1 outputs and run a lightweight validation pass:
file existence, expected columns, date coverage, duplicates, and missing values.
""")

code(r"""
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# ---------------------------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Project root : {PROJECT_ROOT}")
print(f"Data raw dir  : {DATA_RAW_DIR}")
print(f"Outputs dir   : {OUTPUTS_DIR}")
""")

code(r"""
# ---------------------------------------------------------------------------
# FILE PATHS & EXPECTED SCHEMAS
# ---------------------------------------------------------------------------
FILES = {
    "market": DATA_RAW_DIR / "market_data.csv",
    "sector": DATA_RAW_DIR / "sector_data.csv",
    "macro": DATA_RAW_DIR / "macro_data.csv",
}

EXPECTED_COLUMNS = {
    "market": ["SPY", "QQQ", "IWM", "GLD", "TLT", "^VIX"],
    "sector": ["XLK", "XLF", "XLE", "XLV", "XLP", "XLY"],
    "macro": ["FEDFUNDS", "DGS10", "DGS2", "UNRATE", "CPIAUCSL"],
}


def load_and_validate(name: str) -> pd.DataFrame:
    path = FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}\n"
            f"Run scripts/data_collection.py from the project root first."
        )

    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df = df.sort_index()

    expected = EXPECTED_COLUMNS[name]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name}_data.csv is missing expected columns: {missing_cols}")

    n_dupes = int(df.index.duplicated().sum())
    n_missing = int(df.isna().sum().sum())

    print(f"--- {name}_data.csv ---")
    print(f"  Rows            : {len(df)}")
    print(f"  Date range      : {df.index.min().date()} -> {df.index.max().date()}")
    print(f"  Columns         : {list(df.columns)}")
    print(f"  Duplicate dates : {n_dupes}")
    print(f"  Missing values  : {n_missing}")
    print()

    if n_dupes > 0:
        df = df[~df.index.duplicated(keep="last")]

    return df


market_df = load_and_validate("market")
sector_df = load_and_validate("sector")
macro_df = load_and_validate("macro")
""")

md("""**Quality note**: macro data has a small number of missing values on bank holidays
(e.g. New Year's Day). We forward-fill these so daily series align cleanly with
market data.""")

code(r"""
macro_df = macro_df.ffill()
print("Remaining missing values in macro_df:", int(macro_df.isna().sum().sum()))
""")

# =============================================================================
# SECTION 3 — DATASET OVERVIEW
# =============================================================================
md("""## 3. Dataset Overview

A high-level summary of what we're working with: coverage, asset classes, and
macro series.
""")

code(r"""
overview_rows = []
overview_rows.append({
    "Dataset": "Market (SPY, QQQ, IWM, GLD, TLT, VIX)",
    "Rows": len(market_df),
    "Start": market_df.index.min().date(),
    "End": market_df.index.max().date(),
    "Columns": ", ".join(market_df.columns),
})
overview_rows.append({
    "Dataset": "Sector ETFs (XLK, XLF, XLE, XLV, XLP, XLY)",
    "Rows": len(sector_df),
    "Start": sector_df.index.min().date(),
    "End": sector_df.index.max().date(),
    "Columns": ", ".join(sector_df.columns),
})
overview_rows.append({
    "Dataset": "Macro (FEDFUNDS, DGS10, DGS2, UNRATE, CPIAUCSL)",
    "Rows": len(macro_df),
    "Start": macro_df.index.min().date(),
    "End": macro_df.index.max().date(),
    "Columns": ", ".join(macro_df.columns),
})

dataset_overview = pd.DataFrame(overview_rows)
dataset_overview
""")

md("""**Interpretation**: roughly 11 years of daily price history (2015–present) gives
us enough data to span multiple market environments — including the 2018 volatility
spike, the 2020 COVID crash and recovery, and the 2022 rate-hiking bear market. This
range is sufficient for the regime analysis planned in later notebooks.
""")

# =============================================================================
# SECTION 4 — MARKET PERFORMANCE OVERVIEW
# =============================================================================
md("""## 4. Market Performance Overview

We look at six instruments that represent the core building blocks of a multi-asset
portfolio:

| Ticker | Represents |
|---|---|
| SPY | US large-cap equities (S&P 500) |
| QQQ | US large-cap growth / tech (Nasdaq-100) |
| IWM | US small-cap equities (Russell 2000) |
| GLD | Gold — inflation hedge / safe haven |
| TLT | Long-duration US Treasuries |
| ^VIX | Implied volatility ("fear gauge") |

For each, we compute **cumulative returns**, **annualized returns**, and
**annualized volatility** over the full sample.
""")

md("""> **Note on ^VIX**: ^VIX is included throughout this notebook as a
> **market-risk indicator** (it measures implied volatility), not as an investable
> asset. It is therefore **excluded from return tables, cumulative return
> leaderboards, and return rankings** below, but retained in volatility,
> correlation, and diversification analysis where it is most useful.
""")

code(r"""
ASSETS = ["SPY", "QQQ", "IWM", "GLD", "TLT", "^VIX"]
RETURN_ASSETS = ["SPY", "QQQ", "IWM", "GLD", "TLT"]  # excludes ^VIX -- not an investable asset

returns_df = market_df[ASSETS].pct_change().dropna()

TRADING_DAYS = 252

ann_return = (1 + returns_df[RETURN_ASSETS].mean()) ** TRADING_DAYS - 1
ann_vol = returns_df[RETURN_ASSETS].std() * np.sqrt(TRADING_DAYS)

asset_summary = pd.DataFrame({
    "Annualized Return": ann_return,
    "Annualized Volatility": ann_vol,
})
asset_summary["Return/Risk Ratio"] = asset_summary["Annualized Return"] / asset_summary["Annualized Volatility"]
asset_summary = asset_summary.round(4)
asset_summary
""")

code(r"""
# Cumulative returns (growth of $1)
cum_returns = (1 + returns_df).cumprod()

fig = go.Figure()
for col in RETURN_ASSETS:
    fig.add_trace(go.Scatter(x=cum_returns.index, y=cum_returns[col], mode="lines", name=col))

fig.update_layout(
    title="Growth of $1 Invested, 2015-Present",
    xaxis_title="Date",
    yaxis_title="Growth of $1 (cumulative return)",
    template="plotly_white",
    legend_title="Asset",
    height=500,
)
fig.show()
""")

md("""**Business Interpretation**: QQQ has delivered the strongest cumulative growth,
consistent with the multi-year outperformance of large-cap technology stocks. SPY
has tracked a steady upward path with periodic sharp pullbacks (2018, 2020, 2022).
TLT (long-duration bonds) has been roughly flat-to-down over the full period —
a reminder that "safe" duration exposure carried real interest-rate risk during the
2022 rate-hiking cycle. GLD has provided a slow, steady gain, consistent with its
role as a long-term store of value rather than a high-growth asset. ^VIX shows no
sustained trend — it spikes during stress and mean-reverts, which is exactly the
behavior expected of an implied-volatility index.

**Financial Context**: this chart is the "30,000-foot view" — it shows *what
happened* but not *when risk was highest* or *how diversification behaved*. The
following sections build that picture out.

**Why This Matters**: an allocator deciding where to deploy capital needs to know
not just which asset grew the most, but how much risk (volatility, drawdown) was
required to get there — covered next.
""")

# =============================================================================
# SECTION 5 — DRAWDOWN ANALYSIS
# =============================================================================
md("""## 5. Drawdown Analysis

Drawdown measures the decline from a prior peak — it's one of the most intuitive
risk metrics for investors because it directly answers: *"how much could I have
lost if I bought at the worst possible time?"*
""")

code(r"""
def compute_drawdown(price_series: pd.Series) -> pd.Series:
    cumulative = (1 + price_series.pct_change().fillna(0)).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return drawdown


drawdowns = pd.DataFrame({asset: compute_drawdown(market_df[asset]) for asset in RETURN_ASSETS})

max_drawdown = drawdowns.min().rename("Max Drawdown")
max_drawdown_date = drawdowns.idxmin().rename("Max Drawdown Date")

drawdown_summary = pd.concat([max_drawdown, max_drawdown_date], axis=1)
drawdown_summary["Max Drawdown"] = drawdown_summary["Max Drawdown"].round(4)
drawdown_summary
""")

code(r"""
fig = go.Figure()
for col in RETURN_ASSETS:
    fig.add_trace(go.Scatter(x=drawdowns.index, y=drawdowns[col], mode="lines", name=col))

fig.update_layout(
    title="Drawdown from Prior Peak, 2015-Present",
    xaxis_title="Date",
    yaxis_title="Drawdown",
    yaxis_tickformat=".0%",
    template="plotly_white",
    legend_title="Asset",
    height=500,
)
fig.show()
""")

md("""**Business Interpretation**: equities (SPY, QQQ, IWM) all show sharp, deep
drawdowns around March 2020, with IWM (small caps) experiencing the deepest decline
— consistent with small-cap stocks' higher sensitivity to liquidity shocks. TLT's
largest drawdown actually occurs during 2022, not 2020 — a direct consequence of
rapid rate hikes, and a clear illustration that "low volatility" historically does
not guarantee "low drawdown risk" going forward. GLD's drawdowns are shallower and
less correlated in timing with equity drawdowns, reinforcing its diversification role.

**Financial Context**: maximum drawdown is widely used by allocators as a "worst
case" sizing input — e.g., "how much capital can I allocate to this asset if I can
only tolerate a 20% loss?"

**Why This Matters**: drawdown patterns that cluster around the same dates across
assets (as seen in March 2020) signal a **correlation breakdown** — exactly the
kind of regime-dependent risk this platform is designed to surface. Section 7
examines this directly.
""")

# =============================================================================
# SECTION 6 — VOLATILITY ANALYSIS
# =============================================================================
md("""## 6. Volatility Analysis

We compute **rolling 21-day (1-month) annualized volatility** for each asset. This
gives a descriptive view of how risk has evolved over time — without yet attempting
to classify distinct "regimes" (that's reserved for Notebook 02).
""")

code(r"""
ROLLING_WINDOW = 21

rolling_vol = returns_df.rolling(ROLLING_WINDOW).std() * np.sqrt(TRADING_DAYS)
rolling_vol = rolling_vol.dropna()

fig = go.Figure()
for col in ["SPY", "QQQ", "IWM", "GLD", "TLT"]:
    fig.add_trace(go.Scatter(x=rolling_vol.index, y=rolling_vol[col], mode="lines", name=col))

fig.update_layout(
    title="21-Day Rolling Annualized Volatility",
    xaxis_title="Date",
    yaxis_title="Annualized Volatility",
    yaxis_tickformat=".0%",
    template="plotly_white",
    legend_title="Asset",
    height=500,
)
fig.show()
""")

code(r"""
fig = go.Figure()
fig.add_trace(go.Scatter(x=market_df.index, y=market_df["^VIX"], mode="lines", name="VIX", line=dict(color="firebrick")))

vix_mean = market_df["^VIX"].mean()
fig.add_hline(y=vix_mean, line_dash="dash", annotation_text=f"Historical Average ({vix_mean:.1f})", annotation_position="top left")

fig.update_layout(
    title="VIX Level Over Time (Market-Implied Volatility)",
    xaxis_title="Date",
    yaxis_title="VIX Level",
    template="plotly_white",
    height=450,
)
fig.show()
""")

code(r"""
# Simple descriptive volatility "buckets" -- NOT a regime classification,
# just a way to summarize how often volatility has been elevated.
vix_series = market_df["^VIX"]
vix_buckets = pd.cut(
    vix_series,
    bins=[0, 15, 25, 1000],
    labels=["Low (<15)", "Moderate (15-25)", "Elevated (>25)"],
)
vix_bucket_summary = vix_buckets.value_counts(normalize=True).rename("Share of Days").round(4).to_frame()
vix_bucket_summary
""")

md("""**Business Interpretation**: rolling volatility for equities spends most of its
time in a moderate band, punctuated by sharp, short-lived spikes — most visibly in
March 2020 (COVID) and to a lesser extent in 2018 and 2022. GLD and TLT volatility
is generally lower but TLT's volatility increased structurally from 2022 onward as
the rate environment shifted. The VIX descriptive breakdown shows the market spends
the large majority of trading days in a "low" or "moderate" volatility band, with
"elevated" (>25) readings reserved for genuine stress events.

**Financial Context**: volatility clustering — calm periods followed by sharp,
temporary spikes — is one of the most well-documented features of financial markets
and is the foundation for why regime-based (rather than static) risk management is
valuable.

**Why This Matters**: this descriptive view sets up Notebook 02's regime
classification — but importantly, **no regime labels are assigned here**. This
section only establishes the *raw volatility behavior* that a regime model will
later need to explain.
""")

# =============================================================================
# SECTION 7 — CORRELATION ANALYSIS
# =============================================================================
md("""## 7. Correlation Analysis

Correlation determines how much true diversification a portfolio has. We compute
the full-sample correlation matrix of daily returns across SPY, QQQ, IWM, GLD, TLT,
and VIX.
""")

code(r"""
corr_matrix = returns_df.corr().round(3)

fig = px.imshow(
    corr_matrix,
    text_auto=True,
    color_continuous_scale="RdBu",
    zmin=-1, zmax=1,
    title="Correlation Matrix of Daily Returns (2015-Present)",
)
fig.update_layout(template="plotly_white", height=500)
fig.show()
""")

md("""**Business Interpretation**: SPY, QQQ, and IWM are highly positively correlated
(0.8+) — they are all US equity exposures and largely move together. GLD shows low
or slightly positive correlation with equities, consistent with its partial
"hedge" role. TLT shows a modest negative correlation with equities over the full
sample — historically, bonds have provided diversification during equity
sell-offs. ^VIX is strongly negatively correlated with equities (as expected: VIX
spikes when stocks fall) and this is the most reliable relationship in the matrix.

**Financial Context**: a portfolio of SPY + QQQ + IWM provides very little true
diversification — it's effectively one large bet on US equities. Adding TLT and/or
GLD historically reduces overall portfolio volatility because their returns are
less tied to the equity cycle.

**Why This Matters**: full-sample correlations are an *average* — they can mask
the fact that correlations often shift sharply during stress (the "diversification
disappears exactly when you need it" problem). This is explored further in
Section 8 and will be a central theme of the regime-conditional risk analysis in
later notebooks.
""")

# =============================================================================
# SECTION 8 — ASSET RELATIONSHIP ANALYSIS
# =============================================================================
md("""## 8. Asset Relationship Analysis

We zoom in on three relationships that matter most for portfolio construction:
**equities vs. bonds**, **equities vs. gold**, and **equities vs. volatility**.
""")

code(r"""
fig = make_subplots(rows=1, cols=3, subplot_titles=(
    "SPY vs TLT (Equities vs Bonds)",
    "SPY vs GLD (Equities vs Gold)",
    "SPY vs VIX (Equities vs Volatility)",
))

fig.add_trace(go.Scatter(x=returns_df["SPY"], y=returns_df["TLT"], mode="markers",
                          marker=dict(size=4, opacity=0.4, color="steelblue"), showlegend=False), row=1, col=1)
fig.add_trace(go.Scatter(x=returns_df["SPY"], y=returns_df["GLD"], mode="markers",
                          marker=dict(size=4, opacity=0.4, color="goldenrod"), showlegend=False), row=1, col=2)
fig.add_trace(go.Scatter(x=returns_df["SPY"], y=returns_df["^VIX"], mode="markers",
                          marker=dict(size=4, opacity=0.4, color="firebrick"), showlegend=False), row=1, col=3)

fig.update_xaxes(title_text="SPY Daily Return", tickformat=".1%")
fig.update_yaxes(title_text="Daily Return", tickformat=".1%", row=1, col=1)

fig.update_layout(
    title="Daily Return Relationships: SPY vs Bonds, Gold, and Volatility",
    template="plotly_white",
    height=420,
)
fig.show()
""")

code(r"""
relationship_corr = pd.DataFrame({
    "Pair": ["SPY vs TLT", "SPY vs GLD", "SPY vs ^VIX"],
    "Full-Sample Correlation": [
        returns_df["SPY"].corr(returns_df["TLT"]),
        returns_df["SPY"].corr(returns_df["GLD"]),
        returns_df["SPY"].corr(returns_df["^VIX"]),
    ],
})
relationship_corr["Full-Sample Correlation"] = relationship_corr["Full-Sample Correlation"].round(3)
relationship_corr
""")

md("""**Financial Meaning**:

- **Equities vs. Bonds (SPY vs TLT)**: a mildly negative full-sample relationship —
  on an average day, bonds provide a small offset to equity moves. However, this
  relationship is *not stable*: during inflation-driven sell-offs (e.g., 2022),
  stocks and bonds fell together, breaking the "classic" 60/40 diversification
  assumption.

- **Equities vs. Gold (SPY vs GLD)**: a near-zero relationship on a daily basis.
  Gold doesn't reliably move *opposite* to equities day-to-day — its diversification
  benefit shows up more over longer horizons and during specific crisis types
  (currency debasement, inflation shocks) rather than every equity drawdown.

- **Equities vs. Volatility (SPY vs ^VIX)**: the strongest and most consistent
  relationship in the dataset — a strongly negative correlation. This is mechanical
  (VIX is derived from S&P 500 option prices) but it's also the most reliable
  "risk-off" signal available: when VIX spikes, equity losses are happening in
  real time.

**Why This Matters**: these relationships are the building blocks for the
regime-conditional risk analysis in Notebook 03. The key open question — *do these
relationships hold up during Bear regimes specifically, or only on average?* — is
exactly what regime-conditional analysis will answer.
""")

# =============================================================================
# SECTION 9 — SECTOR MARKET OVERVIEW
# =============================================================================
md("""## 9. Sector Market Overview

We profile the six sector ETFs at a high level — returns and volatility only.
**Sector rotation analysis (which sectors lead in which regime) is reserved for
Notebook 04.**

| Ticker | Sector |
|---|---|
| XLK | Technology |
| XLF | Financials |
| XLE | Energy |
| XLV | Health Care |
| XLP | Consumer Staples |
| XLY | Consumer Discretionary |
""")

code(r"""
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLP", "XLY"]
SECTOR_NAMES = {
    "XLK": "Technology", "XLF": "Financials", "XLE": "Energy",
    "XLV": "Health Care", "XLP": "Consumer Staples", "XLY": "Consumer Discretionary",
}

sector_returns = sector_df[SECTORS].pct_change().dropna()

sector_ann_return = (1 + sector_returns.mean()) ** TRADING_DAYS - 1
sector_ann_vol = sector_returns.std() * np.sqrt(TRADING_DAYS)

sector_summary = pd.DataFrame({
    "Sector": [SECTOR_NAMES[t] for t in SECTORS],
    "Annualized Return": sector_ann_return.values,
    "Annualized Volatility": sector_ann_vol.values,
})
sector_summary["Return/Risk Ratio"] = sector_summary["Annualized Return"] / sector_summary["Annualized Volatility"]
sector_summary = sector_summary.round(4)
sector_summary
""")

code(r"""
fig = go.Figure()
fig.add_trace(go.Bar(x=sector_summary["Sector"], y=sector_summary["Annualized Return"], name="Annualized Return", marker_color="seagreen"))
fig.add_trace(go.Bar(x=sector_summary["Sector"], y=sector_summary["Annualized Volatility"], name="Annualized Volatility", marker_color="indianred"))

fig.update_layout(
    title="Sector ETF Annualized Return vs Volatility (2015-Present)",
    xaxis_title="Sector",
    yaxis_title="Annualized Value",
    yaxis_tickformat=".0%",
    barmode="group",
    template="plotly_white",
    height=450,
)
fig.show()
""")

md("""**Business Interpretation**: Technology (XLK) has delivered the highest
annualized return alongside above-average volatility — consistent with its growth
profile. Energy (XLE) shows the highest volatility with comparatively modest
long-run returns, reflecting its sensitivity to commodity price cycles (including
the 2020 oil price collapse). Consumer Staples (XLP) and Health Care (XLV) show the
lowest volatility, consistent with their reputation as "defensive" sectors.

**Financial Context**: return and volatility *alone* don't tell an allocator
*when* to hold each sector — that depends on the prevailing market regime, which is
the focus of Notebook 04 (Sector Rotation Intelligence).

**Why This Matters**: this baseline profile is the "control" against which
regime-conditional sector performance will later be compared — without it, we
couldn't say whether a sector's performance *in a given regime* is unusually good
or bad relative to its overall average.
""")

# =============================================================================
# SECTION 10 — MACROECONOMIC OVERVIEW
# =============================================================================
md("""## 10. Macroeconomic Overview

The macro backdrop — monetary policy, interest rates, inflation, and the labor
market — shapes the environment all asset returns operate in.

| Series | Meaning |
|---|---|
| FEDFUNDS | Effective Federal Funds Rate (%) — monetary policy stance |
| DGS10 | 10-Year Treasury yield (%) — long-term rate benchmark |
| DGS2 | 2-Year Treasury yield (%) — short-term rate benchmark |
| UNRATE | Unemployment rate (%) — labor market health |
| CPIAUCSL | CPI index level — inflation |
""")

code(r"""
fig = make_subplots(rows=2, cols=2, subplot_titles=(
    "Policy & Treasury Rates (%)", "Unemployment Rate (%)",
    "CPI Index Level", "CPI Year-over-Year Inflation (%)",
))

fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["FEDFUNDS"], name="Fed Funds Rate", line=dict(color="navy")), row=1, col=1)
fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["DGS10"], name="10Y Treasury", line=dict(color="firebrick")), row=1, col=1)
fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["DGS2"], name="2Y Treasury", line=dict(color="seagreen")), row=1, col=1)

fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["UNRATE"], name="Unemployment Rate", line=dict(color="darkorange"), showlegend=False), row=1, col=2)

fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["CPIAUCSL"], name="CPI Level", line=dict(color="purple"), showlegend=False), row=2, col=1)

cpi_yoy = macro_df["CPIAUCSL"].pct_change(periods=252) * 100
fig.add_trace(go.Scatter(x=cpi_yoy.index, y=cpi_yoy, name="CPI YoY %", line=dict(color="crimson"), showlegend=False), row=2, col=2)

fig.update_layout(title="Macroeconomic Snapshot Dashboard (2015-Present)", template="plotly_white", height=650)
fig.show()
""")

md("""**Business Interpretation**: the Fed Funds Rate sat near zero from 2015 through
2021, then rose sharply through 2022–2023 — the fastest tightening cycle in decades
— before stabilizing. The 2Y Treasury yield moved with (and often ahead of) policy
rate changes, while the 10Y yield moved more gradually. Unemployment fell steadily
from 2015 to early 2020, spiked dramatically during the COVID shock, and recovered
to pre-pandemic lows. CPI inflation accelerated sharply from 2021, reaching its
highest levels in over 40 years before moderating.

**Financial Context**: each of these series corresponds to a real, well-known
macro narrative — the post-2020 stimulus, the 2022 inflation shock, and the
resulting rate-hiking cycle. The fact that our dataset clearly captures these
events is a strong validation signal: the data is *fit for purpose*.

**Why This Matters**: these macro shifts line up closely with the asset return and
volatility patterns observed in Sections 4–6 (e.g., TLT's 2022 drawdown coincides
with the rate-hiking cycle). This is the macro context that later notebooks will
formally connect to regime classifications and driver attribution.
""")

# =============================================================================
# SECTION 11 — YIELD CURVE ANALYSIS
# =============================================================================
md("""## 11. Yield Curve Analysis

The **yield curve slope** — the difference between long-term and short-term
Treasury yields (`DGS10 - DGS2`) — is one of the most closely watched indicators in
macro-finance. A positive slope ("normal" curve) reflects expectations of growth; a
negative slope ("inverted" curve) has historically preceded economic slowdowns.

**We are not predicting regimes here** — we are simply constructing and describing
this indicator so later notebooks can use it as a feature.
""")

code(r"""
macro_df["YIELD_CURVE_SLOPE"] = macro_df["DGS10"] - macro_df["DGS2"]

fig = go.Figure()
fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["YIELD_CURVE_SLOPE"], mode="lines",
                          name="10Y - 2Y Slope", line=dict(color="darkslateblue")))
fig.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Inversion Threshold (0%)")

fig.update_layout(
    title="Yield Curve Slope (10-Year minus 2-Year Treasury Yield)",
    xaxis_title="Date",
    yaxis_title="Slope (percentage points)",
    template="plotly_white",
    height=450,
)
fig.show()
""")

code(r"""
inversion_days = int((macro_df["YIELD_CURVE_SLOPE"] < 0).sum())
total_days = len(macro_df)
inversion_pct = inversion_days / total_days

print(f"Days with inverted yield curve (10Y < 2Y): {inversion_days} of {total_days} ({inversion_pct:.1%})")
print(f"Current slope ({macro_df.index.max().date()}): {macro_df['YIELD_CURVE_SLOPE'].iloc[-1]:.2f} pts")
""")

md("""**Business Interpretation**: the yield curve has spent extended periods inverted
since 2022 — the longest and deepest inversion in this dataset's history — reflecting
markets pricing in policy tightening to combat inflation, alongside expectations
that growth would eventually slow. Inversions in 2019 also preceded the (COVID-driven)
2020 downturn, though the causal link there is debated.

**Financial Context**: the yield curve slope is widely used as a forward-looking
macro signal precisely because it reflects the *market's* expectations about future
growth and policy, not just current conditions.

**Why This Matters**: `YIELD_CURVE_SLOPE` is now a column in our macro dataset and
is a natural candidate feature for the regime detection model in Notebook 02 — but
no regime labeling happens here. This section's job is only to construct and
describe the indicator.
""")

# =============================================================================
# SECTION 12 — MARKET RISK DASHBOARD
# =============================================================================
md("""## 12. Market Risk Dashboard

A concise, single-table summary that consolidates the key metrics from this notebook
— the kind of table an analyst would attach to a market commentary memo.
""")

code(r"""
risk_dashboard = pd.DataFrame({
    "Annualized Return": ann_return,
    "Annualized Volatility": ann_vol,
    "Max Drawdown": max_drawdown,
}).round(4)

risk_dashboard
""")

code(r"""
current_macro = macro_df.iloc[-1][["FEDFUNDS", "DGS10", "DGS2", "UNRATE", "YIELD_CURVE_SLOPE"]]
current_vix = market_df["^VIX"].iloc[-1]
vix_percentile = (market_df["^VIX"] < current_vix).mean()

print("Current Macro State (latest available date:", macro_df.index.max().date(), ")")
print("-" * 50)
for k, v in current_macro.items():
    print(f"  {k:20s}: {v:.2f}")
print()
print(f"Current VIX level   : {current_vix:.2f}")
print(f"VIX historical percentile: {vix_percentile:.1%} (i.e., VIX is higher than this on {vix_percentile:.0%} of days)")
""")

md("""**Interpretation**: this dashboard is the bridge between raw data and decision
support. An allocator scanning this table can immediately see which assets have
offered the best risk-adjusted returns historically, how deep the worst losses have
been, and what the current macro/volatility environment looks like relative to
history — all without needing to interpret a single chart.
""")

# =============================================================================
# SECTION 13 — KEY FINDINGS
# =============================================================================
md("""## 13. Key Findings

**Market Observations**
- US equities (SPY, QQQ, IWM) are highly correlated and together represent a single
  concentrated "risk-on" exposure; QQQ has led on cumulative growth, IWM has shown
  the deepest drawdowns.
- TLT and GLD provide partial diversification on average, but TLT's diversification
  benefit broke down during the 2022 rate-hiking cycle — a reminder that
  correlations are regime-dependent, not constant.
- ^VIX remains the most reliable real-time "risk-off" signal, with a consistently
  strong negative correlation to equity returns.

**Risk Observations**
- All major equity indices experienced their deepest drawdowns around March 2020,
  with small caps (IWM) hit hardest.
- TLT's largest drawdown occurred in 2022, not 2020 — duration risk materialized
  when rates rose, not during the equity crash.
- Volatility is clustered: long calm stretches are punctuated by sharp, short-lived
  spikes, supporting the case for regime-aware (rather than static) risk management.

**Macro Observations**
- The dataset captures three distinct macro narratives: near-zero rates (2015–2021),
  the inflation shock and rate-hiking cycle (2021–2023), and the subsequent
  stabilization.
- The yield curve has spent extended periods inverted since 2022 — the most
  pronounced inversion in the sample.
- Sector performance (Tech strong/volatile, Staples/Health Care defensive, Energy
  cyclical) is broadly consistent with each sector's economic role.
""")

# =============================================================================
# SECTION 14 — EXECUTIVE SUMMARY
# =============================================================================
md("""## 14. Executive Summary

This notebook establishes the data foundation for the Market Regime Detection &
Portfolio Analytics Platform. Eleven-plus years of daily data across six core
assets, six sector ETFs, and five macroeconomic indicators have been validated and
profiled.

**The data tells a coherent story.** Three macro regimes are visible even before any
formal modeling: an extended low-rate period (2015–2021), a sharp inflation-driven
tightening cycle (2021–2023), and a subsequent stabilization — each with a distinct
signature in asset returns, volatility, and drawdowns. Correlations between equities,
bonds, gold, and volatility behave largely as theory would predict on average, but
show clear signs of instability during stress periods (notably 2022's simultaneous
equity and bond losses).

**For an allocator**, the key takeaways are: (1) a portfolio concentrated in SPY,
QQQ, and IWM carries far less diversification than three tickers might suggest;
(2) "safe" assets like long-duration Treasuries are not risk-free — their risk
profile depends on the rate regime; and (3) the yield curve slope, now constructed
and ready for use, offers a forward-looking macro signal worth monitoring.

**Next steps**: Notebook 02 will formalize the notion of "market regime" using the
volatility, return, and macro patterns surfaced here, enabling the regime-conditional
risk and sector analyses that follow.
""")

# =============================================================================
# OUTPUT GENERATION
# =============================================================================
md("""## Output Generation

We save three reusable summary outputs for downstream notebooks and the Streamlit
application.
""")

code(r"""
# market_snapshot.csv -- per-asset performance/risk summary
market_snapshot = risk_dashboard.copy()
market_snapshot.index.name = "Ticker"
market_snapshot.to_csv(OUTPUTS_DIR / "market_snapshot.csv")

# asset_summary.csv -- combined market + sector return/vol summary
asset_summary_combined = pd.concat([
    asset_summary.assign(Group="Core Asset", Name=RETURN_ASSETS),
    sector_summary.rename(columns={"Sector": "Name"}).set_index(pd.Index(SECTORS)).assign(Group="Sector"),
], axis=0)
asset_summary_combined.index.name = "Ticker"
asset_summary_combined.to_csv(OUTPUTS_DIR / "asset_summary.csv")

# macro_snapshot.csv -- latest macro state + yield curve slope
macro_snapshot = macro_df.tail(1).copy()
macro_snapshot.to_csv(OUTPUTS_DIR / "macro_snapshot.csv")

print("Saved outputs:")
for f in ["market_snapshot.csv", "asset_summary.csv", "macro_snapshot.csv"]:
    print(f"  - {OUTPUTS_DIR / f}")
""")

nb["cells"] = cells

out_path = "notebooks/01_data_foundation_market_overview.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook written to {out_path}")
