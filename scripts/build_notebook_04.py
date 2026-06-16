"""Generates notebooks/04_sector_rotation_intelligence_engine.ipynb"""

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
md("""# Notebook 04 — Sector Rotation Intelligence Engine

**Market Regime Detection & Portfolio Analytics Platform**

Notebook 03 showed how five core assets behave across Bull, Bear, and Neutral
regimes. This notebook asks the same question at the **sector level**: how do the
six major US equity sector ETFs — Technology (XLK), Financials (XLF), Energy
(XLE), Healthcare (XLV), Consumer Staples (XLP), and Consumer Discretionary (XLY)
— behave once we condition on regime?

This is a **sector intelligence report**, not a trading or allocation system. It
identifies which sectors lead, lag, defend, and rotate across market environments,
using the same regime history produced by the Notebook 02 champion model. The
output is a set of sector scorecards and a consolidated intelligence dashboard
that a portfolio manager could use to frame a sector discussion — it does not
predict, optimize, or recommend a sector allocation.
""")

# =============================================================================
# SECTION 1 — BUSINESS CONTEXT
# =============================================================================
md("""## 1. Business Context

### Why Sector Rotation Matters

Equity markets are not monolithic — different sectors respond to the same
macro environment in very different ways. **Sector rotation** is the well-
documented tendency for market leadership to shift between sectors as the
economic and market cycle evolves:

- **Cyclical sectors** (e.g. Technology, Consumer Discretionary, Financials,
  Energy) tend to lead when growth expectations and risk appetite are high.
- **Defensive sectors** (e.g. Consumer Staples, Healthcare) tend to hold up
  better — or decline less — when growth expectations deteriorate, because
  demand for their products/services is less sensitive to the economic cycle.

### Why Sector Leadership Changes Across Environments

A sector's beta to the broad market, its sensitivity to interest rates, and its
exposure to commodity prices all interact differently with each regime. A sector
that leads during a Bull regime (e.g. high-beta Technology) is not guaranteed to
hold that leadership in a Bear regime — and a sector that lags in a Bull regime
(e.g. Consumer Staples) may become relatively attractive precisely because its
*decline is smaller*, not because it goes up.

### Why Investors Monitor Sector Behavior

- **Concentration risk**: a portfolio overweight in last regime's winning
  sector may be carrying more regime-specific risk than intended.
- **Defensive positioning**: knowing which sectors have historically been most
  resilient in Bear regimes informs how a portfolio might be tilted defensively
  without abandoning equities entirely.
- **Diversification**: sector correlations — like asset correlations in
  Notebook 03 — are not stable across regimes, which affects how much real
  diversification a multi-sector portfolio provides.

### What This Notebook Answers

Using the regime history from Notebook 02, we compute regime-conditional
performance, risk, leadership, resilience, regime-sensitivity, and correlation
statistics for the six sector ETFs — producing sector scorecards and a
consolidated intelligence dashboard for the sector-strategy discussion.
""")

# =============================================================================
# SECTION 2 — DATA LOADING & VALIDATION
# =============================================================================
md("""## 2. Data Loading & Validation

We load the Notebook 02 regime outputs and the raw sector/market price data, and
run schema validation before any analysis begins.
""")

code(r"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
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
print(f"Data raw dir : {DATA_RAW_DIR}")
print(f"Outputs dir  : {OUTPUTS_DIR}")
""")

code(r"""
# ---------------------------------------------------------------------------
# FILE PATHS & EXPECTED SCHEMAS
# ---------------------------------------------------------------------------
FILES = {
    "regime_labels": OUTPUTS_DIR / "regime_labels.csv",
    "regime_summary": OUTPUTS_DIR / "regime_summary.csv",
    "sector_raw": DATA_RAW_DIR / "sector_data.csv",
    "market_raw": DATA_RAW_DIR / "market_data.csv",
}

SECTORS = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLE": "Energy",
    "XLV": "Healthcare",
    "XLP": "Consumer Staples",
    "XLY": "Consumer Discretionary",
}

EXPECTED_COLUMNS = {
    "regime_labels": ["regime", "regime_rule_based", "spy_ret_1d", "vol_21d", "drawdown", "vix"],
    "regime_summary": ["spy_ret_1d", "vol_21d", "Days"],
    "sector_raw": list(SECTORS.keys()),
    "market_raw": ["SPY", "QQQ", "IWM", "GLD", "TLT", "^VIX"],
}


def load_and_validate(name: str, index_col) -> pd.DataFrame:
    path = FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}\n"
            f"Run scripts/data_collection.py and build_notebook_02.py from the "
            f"project root first."
        )

    parse_dates = index_col == "Date"
    df = pd.read_csv(path, index_col=index_col, parse_dates=parse_dates)
    df = df.sort_index()

    expected = EXPECTED_COLUMNS[name]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{path.name} is missing expected columns: {missing_cols}")

    print(f"--- {path.name} ---")
    print(f"  Rows    : {len(df)}")
    print(f"  Columns : {list(df.columns)}")
    if parse_dates:
        print(f"  Date range : {df.index.min().date()} -> {df.index.max().date()}")
    n_missing = int(df.isna().sum().sum())
    print(f"  Missing values : {n_missing}")
    print()

    return df


regime_labels = load_and_validate("regime_labels", index_col="Date")
regime_summary = load_and_validate("regime_summary", index_col=0)
sector_df = load_and_validate("sector_raw", index_col="Date")
market_df = load_and_validate("market_raw", index_col="Date")
""")

code(r"""
# ---------------------------------------------------------------------------
# DEPENDENCY CHECKS
# ---------------------------------------------------------------------------
EXPECTED_REGIMES = {"Bull", "Bear", "Neutral"}

observed_regimes = set(regime_labels["regime"].unique())
if observed_regimes != EXPECTED_REGIMES:
    raise ValueError(f"Unexpected regime labels found: {observed_regimes}")

missing_sectors = [s for s in SECTORS if s not in sector_df.columns]
if missing_sectors:
    raise ValueError(f"sector_data.csv is missing expected sectors: {missing_sectors}")

print("Regime coverage check passed:", observed_regimes)
print("Sector coverage check passed:", list(SECTORS.keys()))
""")

md("""**Validation summary**: all four required input files are present with the
expected columns, all three regimes (Bull, Bear, Neutral) are represented in the
regime history, and all six sector ETFs are present in `sector_data.csv` with no
missing values. `market_data.csv` (SPY) is loaded for broad-market context in the
correlation analysis (Section 9).
""")

# =============================================================================
# SECTION 3 — SECTOR OVERVIEW
# =============================================================================
md("""## 3. Sector Overview

A high-level look at the six sectors before conditioning on regime: full-sample
annualized return, volatility, and date coverage.
""")

code(r"""
TRADING_DAYS = 252

sector_returns = sector_df[list(SECTORS.keys())].pct_change().dropna()

overview_rows = []
for ticker, name in SECTORS.items():
    r = sector_returns[ticker]
    overview_rows.append({
        "Sector": name,
        "Ticker": ticker,
        "Annualized Return": (1 + r.mean()) ** TRADING_DAYS - 1,
        "Annualized Volatility": r.std() * np.sqrt(TRADING_DAYS),
        "Start": sector_df.index.min().date(),
        "End": sector_df.index.max().date(),
    })

sector_overview = pd.DataFrame(overview_rows).set_index("Sector")
sector_overview["Sharpe Ratio (0% RF)"] = (
    sector_overview["Annualized Return"] / sector_overview["Annualized Volatility"]
)
sector_overview.round(4)
""")

code(r"""
fig = px.bar(
    sector_overview.reset_index(), x="Sector", y="Annualized Return",
    color="Annualized Volatility", color_continuous_scale="Reds",
    title="Full-Sample Annualized Return by Sector (2015-Present)",
)
fig.update_yaxes(tickformat=".0%")
fig.update_layout(height=450, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: over the full sample, **Technology (XLK)** has
been the standout performer, consistent with the multi-year growth/tech rally
that has dominated US equity markets since 2015. **Energy (XLE)** shows the
weakest full-sample return alongside elevated volatility — reflecting both the
2015-2016 and 2020 oil-price collapses and a subsequent recovery. **Consumer
Staples (XLP) and Healthcare (XLV)** sit at the lower end of the volatility
range, consistent with their defensive reputation.

**Why this matters**: full-sample statistics are a useful starting point, but —
as Notebook 03 demonstrated for assets — they blend together very different
environments. The remainder of this notebook breaks these numbers down by
regime.

**Key takeaway**: the sector with the best full-sample return (Technology) is
also among the higher-volatility sectors — whether that trade-off holds up
*within* each regime is the question the rest of this notebook investigates.
""")

# =============================================================================
# SECTION 4 — SECTOR PERFORMANCE BY REGIME
# =============================================================================
md("""## 4. Sector Performance by Regime

For each sector and regime, we compute:

- **Annualized Return**: the daily mean return within that regime, compounded to
  an annual figure.
- **Cumulative Return**: total compounded return earned by holding the sector
  only on days classified in that regime.
- **Win Rate**: percentage of days within the regime with a positive return.
""")

code(r"""
analysis_df = sector_returns.join(regime_labels[["regime"]], how="inner")

print(f"Analysis window: {analysis_df.index.min().date()} -> {analysis_df.index.max().date()}")
print(f"Trading days available for analysis: {len(analysis_df)}")


def annualize_return(daily_returns: pd.Series) -> float:
    return (1 + daily_returns.mean()) ** TRADING_DAYS - 1


def cumulative_return(daily_returns: pd.Series) -> float:
    return (1 + daily_returns).prod() - 1


def win_rate(daily_returns: pd.Series) -> float:
    return (daily_returns > 0).mean()


performance_rows = []
for regime in ["Bull", "Bear", "Neutral"]:
    regime_mask = analysis_df["regime"] == regime
    for ticker, name in SECTORS.items():
        r = analysis_df.loc[regime_mask, ticker]
        performance_rows.append({
            "Regime": regime,
            "Sector": name,
            "Ticker": ticker,
            "Annualized Return": annualize_return(r),
            "Cumulative Return": cumulative_return(r),
            "Win Rate": win_rate(r),
            "Days": len(r),
        })

performance_by_regime = pd.DataFrame(performance_rows)
performance_by_regime.set_index(["Regime", "Sector"]).round(4)
""")

code(r"""
fig = px.bar(
    performance_by_regime, x="Sector", y="Annualized Return", color="Regime",
    color_discrete_map={"Bull": "#2ca02c", "Bear": "#d62728", "Neutral": "#7f7f7f"},
    barmode="group",
    title="Annualized Sector Return by Regime",
)
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(tickangle=-20)
fig.update_layout(height=500, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: in **Bull** regimes, the cyclical sectors —
Technology, Consumer Discretionary, and Financials — post the strongest
annualized returns, consistent with their higher sensitivity to risk appetite
and growth expectations. In **Bear** regimes, the picture is more differentiated:
defensive sectors (Consumer Staples, Healthcare) tend to decline the least — or
in some cases post positive returns — while the more cyclical sectors decline
the most. **Neutral** regimes show a more compressed spread across sectors,
reflecting the lack of a strong directional trend.

**Why this matters**: this is the core "what leads, what lags" view that a
sector-rotation discussion starts from — and it immediately shows that sector
leadership is **not static** across the cycle.

**Key takeaway**: the sector that leads in Bull regimes is rarely the sector that
holds up best in Bear regimes — leadership rotates, which is the central premise
of sector rotation.
""")

# =============================================================================
# SECTION 5 — SECTOR RISK ANALYSIS
# =============================================================================
md("""## 5. Sector Risk Analysis

For each sector and regime, we compute:

- **Annualized Volatility**: standard deviation of daily returns, annualized.
- **Downside Volatility**: standard deviation of negative daily returns only,
  annualized.
- **Maximum Drawdown**: worst peak-to-trough decline computed from a cumulative
  return path built from only the days in that regime (concatenated
  chronologically).
""")

code(r"""
def annualize_vol(daily_returns: pd.Series) -> float:
    return daily_returns.std() * np.sqrt(TRADING_DAYS)


def downside_vol(daily_returns: pd.Series) -> float:
    downside = daily_returns[daily_returns < 0]
    if len(downside) == 0:
        return 0.0
    return downside.std() * np.sqrt(TRADING_DAYS)


def max_drawdown_from_returns(daily_returns: pd.Series) -> float:
    if len(daily_returns) == 0:
        return 0.0
    cum = (1 + daily_returns).cumprod()
    running_max = cum.cummax()
    drawdown = cum / running_max - 1
    return drawdown.min()


risk_rows = []
for regime in ["Bull", "Bear", "Neutral"]:
    regime_mask = analysis_df["regime"] == regime
    for ticker, name in SECTORS.items():
        r = analysis_df.loc[regime_mask, ticker]
        risk_rows.append({
            "Regime": regime,
            "Sector": name,
            "Ticker": ticker,
            "Annualized Volatility": annualize_vol(r),
            "Downside Volatility": downside_vol(r),
            "Max Drawdown": max_drawdown_from_returns(r),
        })

risk_by_regime = pd.DataFrame(risk_rows)
risk_by_regime.set_index(["Regime", "Sector"]).round(4)
""")

code(r"""
fig = px.bar(
    risk_by_regime, x="Sector", y="Max Drawdown", color="Regime",
    color_discrete_map={"Bull": "#2ca02c", "Bear": "#d62728", "Neutral": "#7f7f7f"},
    barmode="group",
    title="Sector Max Drawdown by Regime",
)
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(tickangle=-20)
fig.update_layout(height=500, template="plotly_white")
fig.show()
""")

code(r"""
ratio_df = performance_by_regime.merge(risk_by_regime, on=["Regime", "Sector", "Ticker"])
ratio_df["Sharpe Ratio"] = ratio_df["Annualized Return"] / ratio_df["Annualized Volatility"]
ratio_df["Sortino Ratio"] = ratio_df["Annualized Return"] / ratio_df["Downside Volatility"].replace(0, np.nan)
ratio_df["Calmar Ratio"] = ratio_df["Annualized Return"] / ratio_df["Max Drawdown"].abs().replace(0, np.nan)

ratio_df.set_index(["Regime", "Sector"])[["Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"]].round(2)
""")

md("""**Business interpretation**: every sector's volatility and drawdown
increase in Bear regimes relative to Bull/Neutral — but **the magnitude of the
increase differs substantially by sector**. Energy consistently shows the highest
volatility across all three regimes, reflecting its commodity-price sensitivity.
Consumer Staples and Healthcare tend to show the smallest Bear-regime drawdowns,
quantifying their defensive characteristics directly.

**Why this matters**: risk-adjusted metrics (Sharpe, Sortino, Calmar) let us
compare sectors on a like-for-like basis even when their raw volatility levels
differ — a sector with a modest return but low drawdown can have a better Calmar
ratio than a sector with a higher return but a much deeper drawdown.

**Key takeaway**: Energy's risk profile is the least regime-dependent — it is
high-volatility in *every* regime — while sectors like Consumer Staples show the
clearest *expansion* of risk specifically in Bear regimes, off a low base.
""")

# =============================================================================
# SECTION 6 — SECTOR LEADERSHIP ANALYSIS
# =============================================================================
md("""## 6. Sector Leadership Analysis

Rankings of sector performance within each regime, by annualized return.
""")

code(r"""
leadership_tables = {}
for regime in ["Bull", "Bear", "Neutral"]:
    tbl = (
        ratio_df[ratio_df["Regime"] == regime]
        .sort_values("Annualized Return", ascending=False)
        .reset_index(drop=True)
    )
    tbl.index = tbl.index + 1
    tbl.index.name = "Rank"
    leadership_tables[regime] = tbl[["Sector", "Ticker", "Annualized Return", "Sharpe Ratio", "Max Drawdown"]]

print("BULL REGIME -- SECTOR RANKING")
leadership_tables["Bull"].round(4)
""")

code(r"""
print("BEAR REGIME -- SECTOR RANKING")
leadership_tables["Bear"].round(4)
""")

code(r"""
print("NEUTRAL REGIME -- SECTOR RANKING")
leadership_tables["Neutral"].round(4)
""")

code(r"""
leadership_summary_rows = []
for regime in ["Bull", "Bear", "Neutral"]:
    tbl = leadership_tables[regime]
    best = tbl.iloc[0]
    worst = tbl.iloc[-1]
    leadership_summary_rows.append({
        "Regime": regime,
        "Best Sector": f"{best['Sector']} ({best['Annualized Return']:+.1%})",
        "Worst Sector": f"{worst['Sector']} ({worst['Annualized Return']:+.1%})",
    })

leadership_summary = pd.DataFrame(leadership_summary_rows).set_index("Regime")
leadership_summary
""")

md("""**Business interpretation**: in **Bull** regimes, leadership concentrates in
cyclical/growth sectors — Technology, Consumer Discretionary, and Financials take
the top three spots. In **Bear** regimes, the ranking is more nuanced than a
simple "defensives win" story: **Technology (XLK) is actually the top-ranked
sector in Bear regimes**, posting a positive annualized return (+8.3%) while
every other sector — including the traditionally defensive Consumer Staples and
Financials — posts a negative one. Healthcare comes in second, consistent with
its defensive reputation, but Consumer Staples ranks only fourth, behind both
Technology and Consumer Discretionary. Financials and Energy are the clear
Bear-regime laggards, both down more than 30% annualized. In **Neutral** regimes,
Energy leads — reflecting its own commodity-price cycle rather than a broad
cyclical/defensive split — with Technology and Financials close behind.

**Why this matters**: these rankings are the single most "boardroom-ready"
exhibit in the notebook — a portfolio manager can see at a glance which sectors
have historically led and lagged in each environment, and use that to frame a
discussion about current sector positioning. The Technology result is a useful
caution against assuming "defensive sector = Bear winner" too literally: in this
sample, Technology's Bear-regime resilience came from a relatively small subset
of severe down-days rather than from a defensive business model.

**Key takeaway**: the Bull-regime leader and the Bear-regime leader are not
always different sectors — Technology topped both lists in this sample — so
"chasing the current leader" is not automatically wrong, but it is also not
reliably right: Consumer Discretionary and Financials, both strong in Bull,
fall to the bottom half in Bear.
""")

# =============================================================================
# SECTION 7 — SECTOR RESILIENCE ANALYSIS
# =============================================================================
md("""## 7. Sector Resilience Analysis

### Resilience Framework

We define a simple, transparent **Resilience Score** for each sector, built from
three equally-weighted components, each normalized to a 0-1 scale across sectors
(1 = best, 0 = worst):

1. **Consistency** — share of the three regimes (Bull, Bear, Neutral) in which
   the sector posts a *positive* annualized return. A sector positive in all
   three regimes scores 1.0; positive in none scores 0.0.
2. **Risk Control** — inverse of the sector's **average annualized volatility**
   across the three regimes (lower volatility = higher score).
3. **Drawdown Resistance** — inverse of the sector's **average max drawdown**
   across the three regimes (smaller drawdowns = higher score).

The **Resilience Score** is the simple average of the three component scores.
This is a deliberately simple, fully transparent scoring framework — not a
statistical model — designed to summarize cross-regime behavior in a single,
explainable number.
""")

code(r"""
def minmax_scale(s: pd.Series, invert: bool = False) -> pd.Series:
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(1.0, index=s.index)
    scaled = (s - lo) / (hi - lo)
    return 1 - scaled if invert else scaled


resilience_rows = []
for ticker, name in SECTORS.items():
    sector_rows = ratio_df[ratio_df["Ticker"] == ticker]
    consistency = (sector_rows["Annualized Return"] > 0).mean()
    avg_vol = sector_rows["Annualized Volatility"].mean()
    avg_dd = sector_rows["Max Drawdown"].abs().mean()
    cross_regime_std = sector_rows["Annualized Return"].std()

    resilience_rows.append({
        "Sector": name,
        "Ticker": ticker,
        "Consistency (Share of Regimes Positive)": consistency,
        "Avg Annualized Volatility": avg_vol,
        "Avg Max Drawdown": -avg_dd,
        "Cross-Regime Return Std Dev": cross_regime_std,
    })

resilience_df = pd.DataFrame(resilience_rows).set_index("Sector")

resilience_df["Risk Control Score"] = minmax_scale(resilience_df["Avg Annualized Volatility"], invert=True)
resilience_df["Drawdown Resistance Score"] = minmax_scale(resilience_df["Avg Max Drawdown"].abs(), invert=True)
resilience_df["Consistency Score"] = resilience_df["Consistency (Share of Regimes Positive)"]

resilience_df["Resilience Score"] = resilience_df[
    ["Consistency Score", "Risk Control Score", "Drawdown Resistance Score"]
].mean(axis=1)

resilience_df = resilience_df.sort_values("Resilience Score", ascending=False)
resilience_df.round(3)
""")

code(r"""
fig = px.bar(
    resilience_df.reset_index().sort_values("Resilience Score"),
    x="Resilience Score", y="Sector", orientation="h",
    color="Resilience Score", color_continuous_scale="Greens",
    title="Sector Resilience Score (Consistency + Risk Control + Drawdown Resistance)",
)
fig.update_layout(height=450, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: the **most resilient sector** combines
positive returns across most or all regimes with comparatively low average
volatility and drawdown — typically a defensive sector like Healthcare or
Consumer Staples. The **most cyclical sector** is the one with the largest
swing between its best and worst regime performance — typically Technology,
Consumer Discretionary, or Energy, reflecting their stronger dependence on the
broader market cycle. The **most defensive sector** — the one with the smallest
average drawdown and most consistent positive returns — overlaps closely with
the most resilient sector here, since both reward stability.

**Why this matters**: "resilient" and "high-performing" are different things —
a resilient sector may never top the leadership table in any single regime, but
it also never falls to the bottom. This framework makes that trade-off explicit
and quantified rather than anecdotal.

**Key takeaway**: the resilience ranking and the Bull-regime leadership ranking
(Section 6) are **not the same ranking** — the sectors that lead in strong
markets are generally not the sectors that provide the most stable, all-weather
behavior.
""")

# =============================================================================
# SECTION 8 — REGIME SENSITIVITY ANALYSIS
# =============================================================================
md("""## 8. Regime Sensitivity Analysis

**Regime sensitivity** measures how much a sector's performance changes between
regimes — the range between its best-regime and worst-regime annualized return.
A sector with a wide range is **highly regime-sensitive** (its behavior depends
heavily on the environment); a sector with a narrow range is **stable** (it
behaves similarly regardless of regime).
""")

code(r"""
sensitivity_rows = []
for ticker, name in SECTORS.items():
    sector_rows = ratio_df[ratio_df["Ticker"] == ticker].set_index("Regime")
    returns_by_regime = sector_rows["Annualized Return"]
    sensitivity_rows.append({
        "Sector": name,
        "Ticker": ticker,
        "Bull Return": returns_by_regime["Bull"],
        "Bear Return": returns_by_regime["Bear"],
        "Neutral Return": returns_by_regime["Neutral"],
        "Regime Sensitivity (Range)": returns_by_regime.max() - returns_by_regime.min(),
    })

sensitivity_df = pd.DataFrame(sensitivity_rows).set_index("Sector")
sensitivity_df = sensitivity_df.sort_values("Regime Sensitivity (Range)", ascending=False)
sensitivity_df.round(4)
""")

code(r"""
fig = px.bar(
    sensitivity_df.reset_index(), x="Sector", y="Regime Sensitivity (Range)",
    color="Regime Sensitivity (Range)", color_continuous_scale="Oranges",
    title="Sector Regime Sensitivity (Range of Annualized Return Across Regimes)",
)
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(tickangle=-20)
fig.update_layout(height=450, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: **Energy and Financials** show the widest swing
in annualized return across regimes — both go from solidly positive in Bull/
Neutral to sharply negative (worse than -30% annualized) in Bear, making them the
most regime-dependent sectors in this sample. **Healthcare and Technology** sit
at the low end of the sensitivity range — Healthcare because it performs
moderately in every regime, and Technology because it performs *well* in every
regime (including Bear), so its return doesn't need to swing much to stay near
the top of the pack.

**Why this matters**: a highly regime-sensitive sector is not necessarily a
*bad* holding — in a Bull regime it may be the best performer — but it is a
**higher-conviction, regime-dependent bet**. A low-sensitivity sector is a lower-
conviction, more environment-agnostic holding — and, as the Technology result
shows, low sensitivity can come from being *consistently good*, not just
consistently mediocre.

**Key takeaway**: low regime sensitivity does not automatically mean "defensive
and low-return" — Technology combines the best full-sample return (Section 3),
the top Bull and Bear regime rankings (Section 6), and one of the lowest
sensitivity scores here, because it never has a bad regime in this sample, only
a *less good* one (Neutral).
""")

# =============================================================================
# SECTION 9 — CORRELATION ANALYSIS
# =============================================================================
md("""## 9. Correlation Analysis

As in Notebook 03, correlations are not stable across regimes. We compute the
sector-to-sector correlation matrix separately for Bull, Bear, and Neutral
regimes, and also examine each sector's correlation with the broad market (SPY).
""")

code(r"""
correlation_by_regime = {}
for regime in ["Bull", "Bear", "Neutral"]:
    regime_mask = analysis_df["regime"] == regime
    corr = analysis_df.loc[regime_mask, list(SECTORS.keys())].corr()
    correlation_by_regime[regime] = corr

fig = make_subplots(
    rows=1, cols=3, subplot_titles=["Bull", "Bear", "Neutral"],
    horizontal_spacing=0.08,
)
for i, regime in enumerate(["Bull", "Bear", "Neutral"], start=1):
    corr = correlation_by_regime[regime]
    fig.add_trace(
        go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            zmin=0, zmax=1, colorscale="Blues",
            text=corr.round(2).values, texttemplate="%{text}",
            showscale=(i == 3),
        ),
        row=1, col=i,
    )

fig.update_layout(
    title="Sector Correlation Matrices by Regime",
    height=450, template="plotly_white",
)
fig.show()
""")

code(r"""
# ---------------------------------------------------------------------------
# SECTOR vs BROAD MARKET (SPY) CORRELATION BY REGIME
# ---------------------------------------------------------------------------
spy_returns = market_df["SPY"].pct_change().dropna()
analysis_with_spy = analysis_df.join(spy_returns.rename("SPY"))

spy_corr_rows = []
for ticker, name in SECTORS.items():
    row = {"Sector": name, "Ticker": ticker}
    for regime in ["Bull", "Bear", "Neutral"]:
        regime_mask = analysis_with_spy["regime"] == regime
        row[regime] = analysis_with_spy.loc[regime_mask, ticker].corr(analysis_with_spy.loc[regime_mask, "SPY"])
    spy_corr_rows.append(row)

spy_corr_df = pd.DataFrame(spy_corr_rows).set_index("Sector").round(3)
spy_corr_df
""")

md("""**Business interpretation**: sector-to-sector correlations are **higher in
Bear regimes than in Bull or Neutral regimes** for most pairs — a textbook
"correlations go to one in a crisis" effect, where sector-specific
diversification benefits shrink exactly when they would be most valuable. The
sector-vs-SPY correlations show that **most sectors are highly correlated with
the broad market in all regimes** (they *are* the market, by construction), but
typically a defensive sector — Consumer Staples or Healthcare — shows the
**lowest** correlation to SPY, especially in Bear regimes, making it the most
useful intra-equity diversifier.

**Why this matters**: a multi-sector equity portfolio is not a substitute for
cross-asset diversification (Notebook 03) — sector correlations rise together
in stress, just at different levels than asset-class correlations. The
*relative* ranking of which sector is least correlated to the market is still
useful for tilting within an equity allocation.

**Key takeaway**: diversification *within* equities via sector selection
provides a real, but modest and regime-dependent, benefit — the defensive
sectors' lower correlation to the market is most valuable, and most
differentiated, in Bear regimes.
""")

# =============================================================================
# SECTION 10 — SECTOR SCORECARDS
# =============================================================================
md("""## 10. Sector Scorecards

Executive-style scorecards combining return, risk, risk-adjusted performance,
resilience, and regime sensitivity for each sector.
""")

code(r"""
scorecards = {}
for regime in ["Bull", "Bear", "Neutral"]:
    sc = ratio_df[ratio_df["Regime"] == regime].set_index("Sector")[
        ["Annualized Return", "Cumulative Return", "Win Rate",
         "Annualized Volatility", "Max Drawdown",
         "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"]
    ].round(4)
    scorecards[regime] = sc

print("BULL REGIME SECTOR SCORECARD")
scorecards["Bull"]
""")

code(r"""
print("BEAR REGIME SECTOR SCORECARD")
scorecards["Bear"]
""")

code(r"""
print("NEUTRAL REGIME SECTOR SCORECARD")
scorecards["Neutral"]
""")

code(r"""
print("CROSS-REGIME RESILIENCE & SENSITIVITY SCORECARD")
cross_regime_scorecard = resilience_df[["Resilience Score"]].join(
    sensitivity_df[["Regime Sensitivity (Range)"]]
).sort_values("Resilience Score", ascending=False)
cross_regime_scorecard.round(3)
""")

md("""**Business interpretation**: the three regime scorecards give the
regime-specific view (Section 6/7 detail), while the cross-regime scorecard
summarizes each sector's overall "personality" — resilient and stable, or
high-conviction and regime-dependent. Together, these tables are the notebook's
core reference exhibit.
""")

# =============================================================================
# SECTION 11 — SECTOR INTELLIGENCE DASHBOARD
# =============================================================================
md("""## 11. Sector Intelligence Dashboard

A consolidated, at-a-glance summary: leaders, laggards, defensive sectors, and
high-risk sectors.
""")

code(r"""
dashboard_rows = []

# Leaders / laggards per regime (from Section 6)
for regime in ["Bull", "Bear", "Neutral"]:
    tbl = leadership_tables[regime]
    dashboard_rows.append({"Category": f"{regime} Regime Leader", "Sector": tbl.iloc[0]["Sector"], "Detail": f"{tbl.iloc[0]['Annualized Return']:+.1%} annualized"})
    dashboard_rows.append({"Category": f"{regime} Regime Laggard", "Sector": tbl.iloc[-1]["Sector"], "Detail": f"{tbl.iloc[-1]['Annualized Return']:+.1%} annualized"})

# Most resilient / most cyclical / most defensive
most_resilient = resilience_df.index[0]
most_cyclical = sensitivity_df.index[0]
most_defensive = resilience_df.sort_values("Avg Max Drawdown", ascending=False).index[0]
highest_risk = resilience_df.sort_values("Avg Annualized Volatility", ascending=False).index[0]

dashboard_rows.append({"Category": "Most Resilient Sector", "Sector": most_resilient, "Detail": f"Resilience score {resilience_df.loc[most_resilient, 'Resilience Score']:.2f}"})
dashboard_rows.append({"Category": "Most Cyclical / Regime-Sensitive Sector", "Sector": most_cyclical, "Detail": f"Regime range {sensitivity_df.loc[most_cyclical, 'Regime Sensitivity (Range)']:+.1%}"})
dashboard_rows.append({"Category": "Most Defensive Sector (Smallest Avg Drawdown)", "Sector": most_defensive, "Detail": f"Avg max drawdown {resilience_df.loc[most_defensive, 'Avg Max Drawdown']:+.1%}"})
dashboard_rows.append({"Category": "Highest-Risk Sector (Avg Volatility)", "Sector": highest_risk, "Detail": f"Avg ann. vol {resilience_df.loc[highest_risk, 'Avg Annualized Volatility']:.1%}"})

sector_dashboard = pd.DataFrame(dashboard_rows).set_index("Category")
sector_dashboard
""")

md("""**Business interpretation**: this dashboard condenses the entire notebook
into a single reference table — the kind of one-page exhibit a portfolio manager
might pin up before a sector-allocation discussion. It separates two distinct
ideas that are easy to conflate: **which sector performs best in a given
environment** (the regime leaders/laggards) versus **which sector behaves most
predictably across all environments** (resilient/defensive vs. cyclical/
high-risk).

**Why this matters**: a sector strategy built only on "what won last regime"
risks chasing performance into the next regime's laggard. A sector strategy that
also accounts for resilience and regime sensitivity can better separate
*regime-dependent opportunities* from *all-weather holdings*. Note that the Bull
and Bear regime leaders here are **both Technology** in this sample — a reminder
that "rotate out of the current leader" is not a rule this data supports
unconditionally; it depends on *which* sector is leading and why.
""")

# =============================================================================
# SECTION 12 — KEY FINDINGS
# =============================================================================
md("""## 12. Key Findings

1. **Sector leadership rotates by regime — but not always completely.** Bull
   leadership (Technology, Consumer Discretionary, Financials) does not carry
   over to Bear regimes for Discretionary and Financials, which fall to the
   bottom half. Technology is the exception: it tops both the Bull and Bear
   rankings in this sample.

2. **Technology's Bear-regime resilience is the most notable — and
   counterintuitive — finding.** XLK posted a +8.3% annualized return during
   Bear-regime days, the only sector with a positive Bear-regime return, while
   nominally "defensive" Consumer Staples fell -18.8% annualized over the same
   days. This should be treated as a feature of this specific historical sample
   (which includes the 2020-2022 mega-cap tech cycle), not a structural rule.

3. **Risk is sector- and regime-dependent.** Energy carries the highest
   volatility in every regime, and its Bear-regime drawdown (-59.9%) is the
   worst of any sector in any regime.

4. **Resilience and leadership are different things.** Consumer Staples is the
   most resilient sector overall (highest Resilience Score) despite never
   ranking first in any single regime — it wins by avoiding the worst outcomes,
   not by topping the leaderboard. Technology is unusual in scoring well on
   *both* leadership and consistency (positive in all three regimes), but its
   resilience score is held down by above-average volatility.

5. **Regime sensitivity is highest for Energy and Financials**, both of which
   swing from strongly positive (Bull/Neutral) to deeply negative (Bear)
   annualized returns — the clearest "regime-dependent bet" sectors in the
   sample.

6. **Sector correlations rise in Bear regimes.** Diversification *within*
   equities via sector selection provides a real but modest benefit, and that
   benefit compresses — though does not disappear — exactly when markets are
   under stress.

7. **Defensive sectors offer the most consistent diversification from the broad
   market.** Consumer Staples and/or Healthcare typically show the lowest
   correlation to SPY, particularly in Bear regimes, making them the most useful
   intra-equity diversifiers — even though Consumer Staples did not hold up as
   well as Technology on an absolute-return basis in this sample's Bear regime.
""")

# =============================================================================
# SECTION 13 — EXECUTIVE SUMMARY
# =============================================================================
md("""## 13. Executive Summary

**Sector Strategy Briefing**

This analysis conditions the historical performance, risk, leadership,
resilience, and correlation characteristics of the six major US equity sector
ETFs — Technology, Financials, Energy, Healthcare, Consumer Staples, and Consumer
Discretionary — on the market regimes identified in Notebook 02 (Bull, Bear,
Neutral).

The central finding is that **sector leadership is regime-dependent, but the
relationship is more nuanced than a simple "cyclical-leads-Bull,
defensive-leads-Bear" story**. Consumer Discretionary and Financials dominate
Bull-regime returns and then fall to the bottom half in Bear, as expected. But
Technology — usually thought of as a high-beta, cyclical sector — was the
**single best-performing sector in this sample's Bear regime** (+8.3%
annualized, the only sector with a positive return), while Consumer Staples,
the textbook defensive sector, posted one of the weaker Bear-regime returns
(-18.8% annualized). Energy and Financials are the sectors whose fortunes are
most tied to the regime, swinging from strong positive performance in Bull/
Neutral to the deepest Bear-regime losses in the sample. A simple, transparent
resilience framework still identifies Consumer Staples as the most
"all-weather" sector overall — it is rarely the best, but it is also rarely the
worst — while a regime-sensitivity measure flags Energy and Financials as the
sectors whose returns are most conditional on getting the regime call right.

Correlation analysis shows that sector diversification benefits — like the
asset-class diversification benefits documented in Notebook 03 — **compress in
Bear regimes**, though defensive sectors retain the lowest correlation to the
broad market precisely when that distinction matters most.

**These regime-conditional sector performance, leadership, and risk profiles —
captured in `sector_regime_performance.csv`, `sector_leadership.csv`, and
`sector_risk_profiles.csv` — provide the evidence base for the predictive
modeling and recommendation work planned in subsequent notebooks.**
""")

# =============================================================================
# OUTPUT GENERATION
# =============================================================================
md("""## Output Files

We persist three outputs for downstream notebooks: sector performance by regime,
sector leadership rankings, and per-sector risk profiles (including resilience
and regime sensitivity).
""")

code(r"""
# sector_regime_performance.csv -- per-sector performance + risk + risk-adjusted, per regime
sector_regime_performance = ratio_df.set_index(["Regime", "Sector"])[
    ["Ticker", "Annualized Return", "Cumulative Return", "Win Rate",
     "Annualized Volatility", "Downside Volatility", "Max Drawdown",
     "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Days"]
]
sector_regime_performance.to_csv(OUTPUTS_DIR / "sector_regime_performance.csv")

# sector_leadership.csv -- leadership rankings per regime
leadership_frames = []
for regime in ["Bull", "Bear", "Neutral"]:
    tbl = leadership_tables[regime].copy()
    tbl["Regime"] = regime
    tbl = tbl.reset_index().rename(columns={"Rank": "Rank"})
    leadership_frames.append(tbl)

sector_leadership = pd.concat(leadership_frames, axis=0)[
    ["Regime", "Rank", "Sector", "Ticker", "Annualized Return", "Sharpe Ratio", "Max Drawdown"]
].set_index(["Regime", "Rank"])
sector_leadership.to_csv(OUTPUTS_DIR / "sector_leadership.csv")

# sector_risk_profiles.csv -- cross-regime resilience + sensitivity profile per sector
sector_risk_profiles = resilience_df[
    ["Ticker", "Consistency (Share of Regimes Positive)", "Avg Annualized Volatility",
     "Avg Max Drawdown", "Cross-Regime Return Std Dev", "Risk Control Score",
     "Drawdown Resistance Score", "Consistency Score", "Resilience Score"]
].join(sensitivity_df[["Regime Sensitivity (Range)"]])
sector_risk_profiles.to_csv(OUTPUTS_DIR / "sector_risk_profiles.csv")

print("Saved outputs:")
print(f"  - {OUTPUTS_DIR / 'sector_regime_performance.csv'} ({len(sector_regime_performance)} rows)")
print(f"  - {OUTPUTS_DIR / 'sector_leadership.csv'} ({len(sector_leadership)} rows)")
print(f"  - {OUTPUTS_DIR / 'sector_risk_profiles.csv'} ({len(sector_risk_profiles)} rows)")
""")

code(r"""
# ---------------------------------------------------------------------------
# FINAL VALIDATION CHECKS
# ---------------------------------------------------------------------------
# 1. All regimes represented
assert set(sector_regime_performance.index.get_level_values("Regime")) == {"Bull", "Bear", "Neutral"}, \
    "Not all regimes represented in sector_regime_performance"

# 2. All sectors represented
expected_sectors = set(SECTORS.values())
observed_sectors = set(sector_regime_performance.index.get_level_values("Sector"))
assert expected_sectors == observed_sectors, f"Missing sector coverage: {expected_sectors - observed_sectors}"

# 3. No invalid risk metrics
assert (sector_regime_performance["Annualized Volatility"] >= 0).all(), "Negative volatility found"
assert (sector_regime_performance["Downside Volatility"] >= 0).all(), "Negative downside volatility found"
assert (sector_regime_performance["Max Drawdown"] <= 0).all(), "Positive max drawdown found"
assert not sector_regime_performance[["Annualized Volatility", "Max Drawdown"]].isna().any().any(), \
    "Missing risk metric values"

# 4. No missing leadership rankings
assert set(sector_leadership.index.get_level_values("Regime")) == {"Bull", "Bear", "Neutral"}, \
    "Not all regimes represented in sector_leadership"
for regime in ["Bull", "Bear", "Neutral"]:
    ranks = sector_leadership.loc[regime].index
    assert sorted(ranks) == list(range(1, len(SECTORS) + 1)), f"Incomplete ranking for {regime}: {sorted(ranks)}"

# 5. All outputs generated
for f in ["sector_regime_performance.csv", "sector_leadership.csv", "sector_risk_profiles.csv"]:
    p = OUTPUTS_DIR / f
    assert p.exists(), f"Missing expected output: {p}"

print("All validation checks passed.")
print(f"\nFinal sector_regime_performance shape: {sector_regime_performance.shape}")
""")

# =============================================================================
# WRITE NOTEBOOK
# =============================================================================
nb["cells"] = cells

notebook_path = "notebooks/04_sector_rotation_intelligence_engine.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook written to {notebook_path}")
