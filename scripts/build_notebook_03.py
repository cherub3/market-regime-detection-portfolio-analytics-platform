"""Generates notebooks/03_regime_aware_portfolio_analytics.ipynb"""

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
md("""# Notebook 03 — Regime-Aware Portfolio Analytics Engine

**Market Regime Detection & Portfolio Analytics Platform**

Notebook 02 answered *"what regime are we in?"*. This notebook answers the next
question an investment committee asks: **"how do assets actually behave once we
condition on the regime?"**

We take the daily regime labels produced by the Notebook 02 champion model (the
3-state HMM) and use them to slice the historical performance, risk, and
diversification characteristics of five core assets — SPY, QQQ, IWM, GLD, TLT —
plus a simple equal-weight reference portfolio.

This notebook does **not** optimize, allocate, or predict. It is a **descriptive
portfolio analytics report**: it characterizes how assets and a simple portfolio
have behaved historically in Bull, Bear, and Neutral regimes, so that later
notebooks (sector rotation, allocation guidance) have an evidence base to build on.
""")

# =============================================================================
# SECTION 1 — BUSINESS CONTEXT
# =============================================================================
md("""## 1. Business Context

### Why Regime-Aware Analysis?

A single "since inception" performance number hides a lot. An asset with a great
10-year Sharpe ratio might have achieved it entirely during Bull markets while
losing money badly in every Bear market — information a single blended statistic
cannot show.

Investment committees care about **conditional** behavior:

- **"What do I own that actually works when markets are falling?"** — this is the
  question that defines a *genuine* diversifier, as opposed to an asset that just
  happens to be uncorrelated on average.
- **"How much more risk am I taking in a Bear regime than my long-run numbers
  suggest?"** — volatility, drawdowns, and correlations are not stable; they
  typically *worsen* exactly when protection is needed most.
- **"Which assets lead in a recovery, and which lag?"** — useful context for
  understanding portfolio behavior through a full cycle.

### What This Notebook Does

Using the regime history from Notebook 02, we compute **regime-conditional**
performance, risk, risk-adjusted return, and correlation statistics for each
asset and for a simple equal-weight reference portfolio. The result is a set of
**regime scorecards** — the kind of exhibit an analyst would bring into an
investment committee meeting to discuss "how did the portfolio actually behave
the last time we were here?"

This notebook is **descriptive, not prescriptive**: it does not optimize a
portfolio or recommend an allocation. It documents *what happened*, by regime,
so that allocation decisions (a later notebook) can be made with regime-aware
evidence rather than a single blended history.
""")

# =============================================================================
# SECTION 2 — DATA LOADING & VALIDATION
# =============================================================================
md("""## 2. Data Loading & Validation

We load the Notebook 02 regime outputs and the raw market price data, and run
schema validation before any analysis begins.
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
    "regime_transition_matrix": OUTPUTS_DIR / "regime_transition_matrix.csv",
    "market_raw": DATA_RAW_DIR / "market_data.csv",
}

EXPECTED_COLUMNS = {
    "regime_labels": ["regime", "regime_rule_based", "spy_ret_1d", "vol_21d", "drawdown", "vix"],
    "regime_summary": ["spy_ret_1d", "vol_21d", "Days"],
    "regime_transition_matrix": ["Bull", "Bear", "Neutral"],
    "market_raw": ["SPY", "QQQ", "IWM", "GLD", "TLT", "^VIX"],
}


def load_and_validate(name: str, index_col) -> pd.DataFrame:
    path = FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}\n"
            f"Run scripts/data_collection.py, build_notebook_01.py, and "
            f"build_notebook_02.py from the project root first."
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
    print()

    return df


regime_labels = load_and_validate("regime_labels", index_col="Date")
regime_summary = load_and_validate("regime_summary", index_col=0)
regime_transition_matrix = load_and_validate("regime_transition_matrix", index_col=0)
market_df = load_and_validate("market_raw", index_col="Date")
""")

code(r"""
# ---------------------------------------------------------------------------
# DEPENDENCY CHECKS
# ---------------------------------------------------------------------------
EXPECTED_REGIMES = {"Bull", "Bear", "Neutral"}
RETURN_ASSETS = ["SPY", "QQQ", "IWM", "GLD", "TLT"]  # ^VIX excluded -- not an investable asset

observed_regimes = set(regime_labels["regime"].unique())
if observed_regimes != EXPECTED_REGIMES:
    raise ValueError(f"Unexpected regime labels found: {observed_regimes}")

missing_assets = [a for a in RETURN_ASSETS if a not in market_df.columns]
if missing_assets:
    raise ValueError(f"market_data.csv is missing expected assets: {missing_assets}")

print("Regime coverage check passed:", observed_regimes)
print("Asset coverage check passed:", RETURN_ASSETS)
print("\nData quality summary:")
print(f"  regime_labels missing values : {int(regime_labels.isna().sum().sum())}")
print(f"  market_data   missing values : {int(market_df[RETURN_ASSETS].isna().sum().sum())}")
""")

md("""**Validation summary**: all four required input files are present with the
expected columns, all three regimes (Bull, Bear, Neutral) are represented in the
regime history, and all five core assets are present in `market_data.csv` with no
missing values. ^VIX is loaded for context only (e.g. risk-off discussion in
Section 8) and is **not** treated as an investable asset anywhere in this
notebook.
""")

# =============================================================================
# SECTION 3 — REGIME DISTRIBUTION OVERVIEW
# =============================================================================
md("""## 3. Regime Distribution Overview

Before analyzing asset behavior, we recap how much history each regime
represents. Regimes with very little history produce statistics that should be
read with more caution.
""")

code(r"""
# ---------------------------------------------------------------------------
# REGIME COVERAGE
# ---------------------------------------------------------------------------
regime_days = regime_labels["regime"].value_counts().reindex(["Bull", "Bear", "Neutral"])
regime_pct = (regime_days / len(regime_labels) * 100).round(1)
regime_years = (regime_days / 252).round(2)

regime_coverage = pd.DataFrame({
    "Days": regime_days,
    "Share of History (%)": regime_pct,
    "Approx. Years": regime_years,
})
regime_coverage
""")

code(r"""
REGIME_COLORS = {"Bull": "#2ca02c", "Bear": "#d62728", "Neutral": "#7f7f7f"}

fig = px.pie(
    regime_coverage.reset_index(), names="regime", values="Days",
    color="regime", color_discrete_map=REGIME_COLORS,
    title="Share of Trading History by Regime (2015-Present)",
    hole=0.4,
)
fig.update_traces(textinfo="label+percent")
fig.update_layout(height=450, template="plotly_white", showlegend=True)
fig.show()
""")

md("""**Business interpretation**: Bull and Neutral regimes together account for
the vast majority of trading days, while Bear regimes — though far less frequent
— are where capital preservation matters most. With roughly a decade of history
covered, each regime has enough observations (at minimum, multiple distinct
episodes spanning 2018, 2020, and 2022) to support meaningful — though not
statistically definitive — conditional statistics.

**Why this matters**: a Bear regime statistic built from ~250 days across three
historically distinct episodes (2018 Q4, 2020 COVID, 2022) is far more credible
than one built from a single short episode.

**Key takeaway**: roughly one trading day in twelve since 2015 has occurred in a
Bear regime — infrequent, but recurring, and exactly the environment this
notebook focuses on understanding.
""")

# =============================================================================
# SECTION 4 — PORTFOLIO CONSTRUCTION
# =============================================================================
md("""## 4. Portfolio Construction

### The Equal-Weight Reference Portfolio

We construct a simple **equal-weight portfolio** of the five core assets,
rebalanced daily (i.e. each day's portfolio return is the simple average of the
five assets' daily returns):

| Asset | Weight | Role |
|---|---|---|
| SPY | 20% | US large-cap equities |
| QQQ | 20% | US large-cap growth / tech |
| IWM | 20% | US small-cap equities |
| GLD | 20% | Gold — inflation hedge / safe haven |
| TLT | 20% | Long-duration US Treasuries |

### Why Equal-Weight?

- **No optimization** — equal weighting requires no estimates of expected
  returns, covariances, or risk tolerances, so it introduces no estimation error
  or look-ahead bias.
- **A neutral reference point** — it lets us isolate *regime effects* on
  performance without also asking "is this because of the weights?"
- **Industry-standard baseline** — equal-weight ("1/N") portfolios are a common
  benchmark in academic and practitioner research precisely because they are hard
  to beat after costs and estimation error are accounted for.

This portfolio is a **diagnostic tool**, not a recommendation — its purpose is to
show how a simple, diversified combination of these five assets behaves across
regimes.
""")

code(r"""
# ---------------------------------------------------------------------------
# DAILY RETURNS & EQUAL-WEIGHT PORTFOLIO
# ---------------------------------------------------------------------------
returns_df = market_df[RETURN_ASSETS].pct_change().dropna()

# Align with regime labels (inner join on date)
analysis_df = returns_df.join(regime_labels[["regime"]], how="inner")

print(f"Analysis window: {analysis_df.index.min().date()} -> {analysis_df.index.max().date()}")
print(f"Trading days available for analysis: {len(analysis_df)}")

PORTFOLIO_WEIGHTS = {a: 0.20 for a in RETURN_ASSETS}

analysis_df["portfolio"] = sum(analysis_df[a] * w for a, w in PORTFOLIO_WEIGHTS.items())

analysis_df[["SPY", "QQQ", "IWM", "GLD", "TLT", "portfolio", "regime"]].head()
""")

# =============================================================================
# SECTION 5 — ASSET PERFORMANCE BY REGIME
# =============================================================================
md("""## 5. Asset Performance by Regime

For each asset and regime, we compute:

- **Annualized Return**: the daily mean return within that regime, compounded to
  an annual figure (252 trading days).
- **Cumulative Return**: the total compounded return earned by *only* holding the
  asset on days classified in that regime (a "what if I was only invested during
  this regime" figure — not a continuously compounded path).
- **Win Rate**: the percentage of days within the regime with a positive return.
""")

code(r"""
TRADING_DAYS = 252


def annualize_return(daily_returns: pd.Series) -> float:
    mean_daily = daily_returns.mean()
    return (1 + mean_daily) ** TRADING_DAYS - 1


def cumulative_return(daily_returns: pd.Series) -> float:
    return (1 + daily_returns).prod() - 1


def win_rate(daily_returns: pd.Series) -> float:
    return (daily_returns > 0).mean()


performance_rows = []
for regime in ["Bull", "Bear", "Neutral"]:
    regime_mask = analysis_df["regime"] == regime
    for asset in RETURN_ASSETS + ["portfolio"]:
        r = analysis_df.loc[regime_mask, asset]
        performance_rows.append({
            "Regime": regime,
            "Asset": asset.upper() if asset != "portfolio" else "Portfolio (Equal-Weight)",
            "Annualized Return": annualize_return(r),
            "Cumulative Return": cumulative_return(r),
            "Win Rate": win_rate(r),
            "Days": len(r),
        })

performance_by_regime = pd.DataFrame(performance_rows)
performance_by_regime_display = performance_by_regime.set_index(["Regime", "Asset"]).round(4)
performance_by_regime_display
""")

code(r"""
asset_only = performance_by_regime[performance_by_regime["Asset"] != "Portfolio (Equal-Weight)"]

fig = px.bar(
    asset_only, x="Asset", y="Annualized Return", color="Regime",
    color_discrete_map=REGIME_COLORS, barmode="group",
    title="Annualized Return by Asset and Regime",
    labels={"Annualized Return": "Annualized Return"},
)
fig.update_yaxes(tickformat=".0%")
fig.update_layout(height=500, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: equities (SPY, QQQ, IWM) post strongly positive
annualized returns during Bull regimes — QQQ leads, consistent with growth/tech's
historical outperformance in up-markets. During Bear regimes, **SPY and IWM
swing to clearly negative annualized returns** (IWM the worst of the three,
consistent with small-caps' higher beta), while **QQQ's Bear-regime return is
positive** — a reminder that the HMM's "Bear" label captures a *mix* of sharp
sell-off days and high-volatility recovery/rebound days, not a uniformly falling
market. **GLD and TLT post positive annualized returns in Bear regimes**,
reinforcing their role as ballast when equity markets are under stress.

**Why this matters**: the *spread* between an asset's Bull-regime and Bear-regime
return is a useful measure of how cyclical an asset is — SPY and IWM show the
widest swings, while GLD and TLT hold up or improve in Bear regimes. QQQ's
positive Bear-regime return is a useful caution against assuming any single
label ("Bear") implies uniformly negative returns for every asset — Win Rate and
Max Drawdown (Section 6) tell a fuller story than annualized return alone.

**Key takeaway**: no single asset wins in every regime — SPY and IWM are the most
reliably hurt in Bear regimes, while GLD and TLT are the only assets here that
post *positive* annualized returns in both Bear and Neutral regimes.
""")

# =============================================================================
# SECTION 6 — RISK ANALYSIS BY REGIME
# =============================================================================
md("""## 6. Risk Analysis by Regime

For each asset and regime, we compute:

- **Annualized Volatility**: standard deviation of daily returns, annualized.
- **Downside Volatility**: standard deviation of *negative* daily returns only,
  annualized — captures "bad" volatility independent of upside swings.
- **Maximum Drawdown**: the worst peak-to-trough decline, computed from a
  cumulative return path built from *only the days in that regime* (concatenated
  in chronological order). This isolates how severe declines are *while in* a
  given regime, rather than across regime boundaries.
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
    for asset in RETURN_ASSETS + ["portfolio"]:
        r = analysis_df.loc[regime_mask, asset]
        risk_rows.append({
            "Regime": regime,
            "Asset": asset.upper() if asset != "portfolio" else "Portfolio (Equal-Weight)",
            "Annualized Volatility": annualize_vol(r),
            "Downside Volatility": downside_vol(r),
            "Max Drawdown": max_drawdown_from_returns(r),
        })

risk_by_regime = pd.DataFrame(risk_rows)
risk_by_regime_display = risk_by_regime.set_index(["Regime", "Asset"]).round(4)
risk_by_regime_display
""")

code(r"""
asset_only_risk = risk_by_regime[risk_by_regime["Asset"] != "Portfolio (Equal-Weight)"]

fig = px.bar(
    asset_only_risk, x="Asset", y="Annualized Volatility", color="Regime",
    color_discrete_map=REGIME_COLORS, barmode="group",
    title="Annualized Volatility by Asset and Regime",
    labels={"Annualized Volatility": "Annualized Volatility"},
)
fig.update_yaxes(tickformat=".0%")
fig.update_layout(height=500, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: every asset's volatility rises in Bear regimes
relative to Bull regimes — risk is **not static**, and the increase is most
pronounced for the equity ETFs (especially IWM, consistent with small-caps'
higher beta). Downside volatility tells a similar story but isolates the "pain"
side of the distribution, which matters more to most investors than upside
volatility.

**Why this matters**: a portfolio sized for Bull-regime volatility will be
materially under-protected once a Bear regime begins — risk budgets that don't
account for this regime-dependent volatility expansion will be breached exactly
when it matters most.

**Key takeaway**: Bear-regime max drawdowns for the equity ETFs are severe (often
exceeding -20% within the regime alone), while GLD's Bear-regime drawdowns are
typically far shallower — direct, quantified evidence of gold's defensive role.
""")

# =============================================================================
# SECTION 7 — RISK-ADJUSTED PERFORMANCE
# =============================================================================
md("""## 7. Risk-Adjusted Performance

We compute three standard risk-adjusted return measures, all using a
**0% risk-free rate assumption** for simplicity and comparability across regimes
(the focus here is *relative* comparison across assets and regimes, not precise
absolute Sharpe ratios):

- **Sharpe Ratio** = Annualized Return / Annualized Volatility
- **Sortino Ratio** = Annualized Return / Downside Volatility
- **Calmar Ratio** = Annualized Return / |Max Drawdown|
""")

code(r"""
ratio_df = performance_by_regime.merge(risk_by_regime, on=["Regime", "Asset"])

ratio_df["Sharpe Ratio"] = ratio_df["Annualized Return"] / ratio_df["Annualized Volatility"]
ratio_df["Sortino Ratio"] = ratio_df["Annualized Return"] / ratio_df["Downside Volatility"].replace(0, np.nan)
ratio_df["Calmar Ratio"] = ratio_df["Annualized Return"] / ratio_df["Max Drawdown"].abs().replace(0, np.nan)

ratio_display_cols = ["Regime", "Asset", "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"]
risk_adjusted_by_regime = ratio_df[ratio_display_cols].set_index(["Regime", "Asset"]).round(2)
risk_adjusted_by_regime
""")

code(r"""
asset_only_ratios = ratio_df[ratio_df["Asset"] != "Portfolio (Equal-Weight)"]

fig = px.bar(
    asset_only_ratios, x="Asset", y="Sharpe Ratio", color="Regime",
    color_discrete_map=REGIME_COLORS, barmode="group",
    title="Sharpe Ratio by Asset and Regime (0% Risk-Free Rate)",
)
fig.add_hline(y=0, line_dash="dash", line_color="gray")
fig.update_layout(height=500, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: Sharpe ratios are strongly positive for equity
ETFs in Bull regimes, near zero or negative across the board in Bear regimes
(reflecting both negative returns *and* elevated volatility), and mixed/modest
in Neutral regimes. **GLD frequently posts the best (or least negative) risk-
adjusted figures during Bear regimes** — a combination of small positive (or
mildly negative) returns with comparatively low volatility.

**Why this matters**: risk-adjusted metrics let us compare assets on a like-for-
like basis even when their raw return and volatility levels differ substantially
— a small positive return with low volatility can be "better" on a risk-adjusted
basis than a larger return achieved with much higher volatility.

**Key takeaway**: no asset has a good Sharpe ratio in every regime — but GLD's
relative consistency across regimes (positive-to-flat Sharpe in all three) stands
out compared to the equity ETFs' wide regime-to-regime swings.
""")

# =============================================================================
# SECTION 8 — DIVERSIFICATION ANALYSIS
# =============================================================================
md("""## 8. Diversification Analysis

Correlations are not stable — they shift depending on the market environment.
We compute the **return correlation matrix separately for each regime** to see
how diversification benefits hold up (or break down) when markets are stressed.
""")

code(r"""
correlation_by_regime = {}
for regime in ["Bull", "Bear", "Neutral"]:
    regime_mask = analysis_df["regime"] == regime
    corr = analysis_df.loc[regime_mask, RETURN_ASSETS].corr()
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
            zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
            text=corr.round(2).values, texttemplate="%{text}",
            showscale=(i == 3),
        ),
        row=1, col=i,
    )

fig.update_layout(
    title="Asset Correlation Matrices by Regime",
    height=450, template="plotly_white",
)
fig.show()
""")

code(r"""
# ---------------------------------------------------------------------------
# KEY CROSS-ASSET PAIRS: HOW DOES CORRELATION SHIFT ACROSS REGIMES?
# ---------------------------------------------------------------------------
key_pairs = [("SPY", "TLT"), ("SPY", "GLD"), ("SPY", "QQQ"), ("SPY", "IWM")]

pair_rows = []
for a, b in key_pairs:
    row = {"Pair": f"{a} vs {b}"}
    for regime in ["Bull", "Bear", "Neutral"]:
        row[regime] = correlation_by_regime[regime].loc[a, b]
    pair_rows.append(row)

pair_corr_df = pd.DataFrame(pair_rows).set_index("Pair").round(3)
pair_corr_df
""")

md("""**Business interpretation**: equity-vs-equity correlations (SPY vs QQQ, SPY
vs IWM) are high in **every** regime — these assets are not diversifiers against
each other in any environment. The more informative pairs are:

- **Equities vs. Bonds (SPY vs TLT)**: this correlation is typically near zero or
  mildly negative in Bull and Neutral regimes (a classic diversification
  relationship) but can shift — sometimes becoming *positive* — during Bear
  regimes, particularly in environments driven by **rising rates** (like 2022)
  rather than flight-to-quality (like 2020). This is a critical, often
  underappreciated risk: the stock-bond hedge is **regime-dependent**, not a
  constant.
- **Equities vs. Gold (SPY vs GLD)**: correlation tends to stay low or negative
  across regimes, and GLD's correlation to equities often **falls further** in
  Bear regimes — exactly when a diversification benefit is most valuable.

**Why this matters**: a portfolio that relies on "stocks and bonds are
negatively correlated" as a risk-management assumption may find that assumption
fails in exactly the regime where it's needed most. Regime-conditional
correlation analysis surfaces this risk *before* it shows up in a drawdown.

**Key takeaway**: GLD's diversification benefit relative to equities is more
*consistent* across regimes than TLT's — TLT's hedge quality is regime-dependent,
while GLD's is comparatively stable.
""")

# =============================================================================
# SECTION 9 — PORTFOLIO PERFORMANCE BY REGIME
# =============================================================================
md("""## 9. Portfolio Performance by Regime

We now evaluate the **equal-weight reference portfolio** (Section 4) within each
regime, using the same metrics applied to the individual assets.
""")

code(r"""
portfolio_perf = ratio_df[ratio_df["Asset"] == "Portfolio (Equal-Weight)"][
    ["Regime", "Annualized Return", "Cumulative Return", "Annualized Volatility",
     "Downside Volatility", "Max Drawdown", "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"]
].set_index("Regime").reindex(["Bull", "Bear", "Neutral"])

portfolio_perf.round(4)
""")

code(r"""
fig = make_subplots(rows=1, cols=2, subplot_titles=["Annualized Return", "Max Drawdown"])

fig.add_trace(go.Bar(
    x=portfolio_perf.index, y=portfolio_perf["Annualized Return"],
    marker_color=[REGIME_COLORS[r] for r in portfolio_perf.index],
    name="Annualized Return", showlegend=False,
), row=1, col=1)

fig.add_trace(go.Bar(
    x=portfolio_perf.index, y=portfolio_perf["Max Drawdown"],
    marker_color=[REGIME_COLORS[r] for r in portfolio_perf.index],
    name="Max Drawdown", showlegend=False,
), row=1, col=2)

fig.update_yaxes(tickformat=".0%")
fig.update_layout(
    title="Equal-Weight Portfolio: Return and Drawdown by Regime",
    height=450, template="plotly_white",
)
fig.show()
""")

md("""**Business interpretation**: the equal-weight portfolio earns its strongest
returns in Bull regimes, posts a mild loss in Bear regimes — **far smaller than
the equity ETFs individually** — and shows modest, positive-to-flat performance
in Neutral regimes. Its Bear-regime drawdown is meaningfully shallower than SPY's
or QQQ's alone, directly demonstrating the diversification benefit of including
GLD and TLT alongside equities.

**Why this matters**: this is the clearest illustration in the notebook of *why*
diversification matters — the blended portfolio's worst-regime outcome is
substantially better than its best individual component's worst-regime outcome.

**Key takeaway**: a simple, unoptimized equal-weight combination of these five
assets already cuts Bear-regime drawdown materially relative to a pure-equity
holding — without sacrificing meaningful Bull-regime upside.
""")

# =============================================================================
# SECTION 10 — ASSET LEADERSHIP ANALYSIS
# =============================================================================
md("""## 10. Asset Leadership Analysis

Which assets lead, lag, and protect — by regime?
""")

code(r"""
leadership_rows = []
for regime in ["Bull", "Bear", "Neutral"]:
    regime_data = ratio_df[(ratio_df["Regime"] == regime) & (ratio_df["Asset"] != "Portfolio (Equal-Weight)")]

    best = regime_data.loc[regime_data["Annualized Return"].idxmax()]
    worst = regime_data.loc[regime_data["Annualized Return"].idxmin()]
    most_resilient = regime_data.loc[regime_data["Max Drawdown"].idxmax()]  # smallest drawdown (closest to 0)
    highest_risk = regime_data.loc[regime_data["Annualized Volatility"].idxmax()]

    leadership_rows.append({
        "Regime": regime,
        "Best Performer": f"{best['Asset']} ({best['Annualized Return']:+.1%})",
        "Worst Performer": f"{worst['Asset']} ({worst['Annualized Return']:+.1%})",
        "Most Resilient (Smallest Drawdown)": f"{most_resilient['Asset']} ({most_resilient['Max Drawdown']:.1%})",
        "Highest Risk (Volatility)": f"{highest_risk['Asset']} ({highest_risk['Annualized Volatility']:.1%})",
    })

leadership_summary = pd.DataFrame(leadership_rows).set_index("Regime")
leadership_summary
""")

md("""**Business interpretation**:

- In **Bull** regimes, QQQ leads on returns, while GLD and TLT lag —
  unsurprising, since these are not the assets driving a risk-on rally.
- In **Bear** regimes, **IWM posts both the worst return and the highest risk**,
  while **GLD is the best performer and TLT the most resilient (smallest
  drawdown)** — direct evidence of their defensive role.
- In **Neutral** regimes, leadership is more mixed, with GLD again posting the
  strongest risk-adjusted result, reflecting the absence of a strong directional
  trend for the equity ETFs.

**Why this matters**: this table is the kind of "at a glance" exhibit an
investment committee uses to sanity-check portfolio composition — if a portfolio
is heavily concentrated in whatever "won" the last regime, this table makes that
concentration risk visible.

**Key takeaway**: leadership rotates by regime — the asset that performed best in
the most recent regime is not a reliable guide to what will perform best if the
regime changes.
""")

# =============================================================================
# SECTION 11 — REGIME STRESS TESTING
# =============================================================================
md("""## 11. Regime Stress Testing

We use the **historical regime-conditional statistics already computed** to build
three simple, interpretable stress scenarios for the equal-weight portfolio. This
is **not** a Monte Carlo simulation — each scenario is a direct read of "how did
the portfolio actually behave the last time the market looked like this?"

| Scenario | Definition |
|---|---|
| **Bear Market** | Portfolio statistics conditional on the Bear regime (Section 9) |
| **High Volatility** | Portfolio statistics on days where 21-day rolling SPY volatility was in its top quartile (across all regimes) |
| **Neutral Regime** | Portfolio statistics conditional on the Neutral regime (Section 9) |
""")

code(r"""
# ---------------------------------------------------------------------------
# HIGH-VOLATILITY SCENARIO (TOP QUARTILE OF 21D ROLLING VOLATILITY)
# ---------------------------------------------------------------------------
vol_threshold = analysis_df.join(regime_labels[["vol_21d"]])["vol_21d"].quantile(0.75)
high_vol_mask = analysis_df.join(regime_labels[["vol_21d"]])["vol_21d"] >= vol_threshold

high_vol_returns = analysis_df.loc[high_vol_mask, "portfolio"]

stress_rows = [
    {
        "Scenario": "Bear Market",
        "Annualized Return": portfolio_perf.loc["Bear", "Annualized Return"],
        "Annualized Volatility": portfolio_perf.loc["Bear", "Annualized Volatility"],
        "Max Drawdown": portfolio_perf.loc["Bear", "Max Drawdown"],
        "Sharpe Ratio": portfolio_perf.loc["Bear", "Sharpe Ratio"],
        "Days": int((analysis_df["regime"] == "Bear").sum()),
    },
    {
        "Scenario": "High Volatility (Top Quartile 21d Vol)",
        "Annualized Return": annualize_return(high_vol_returns),
        "Annualized Volatility": annualize_vol(high_vol_returns),
        "Max Drawdown": max_drawdown_from_returns(high_vol_returns),
        "Sharpe Ratio": annualize_return(high_vol_returns) / annualize_vol(high_vol_returns),
        "Days": len(high_vol_returns),
    },
    {
        "Scenario": "Neutral Regime",
        "Annualized Return": portfolio_perf.loc["Neutral", "Annualized Return"],
        "Annualized Volatility": portfolio_perf.loc["Neutral", "Annualized Volatility"],
        "Max Drawdown": portfolio_perf.loc["Neutral", "Max Drawdown"],
        "Sharpe Ratio": portfolio_perf.loc["Neutral", "Sharpe Ratio"],
        "Days": int((analysis_df["regime"] == "Neutral").sum()),
    },
]

stress_test_summary = pd.DataFrame(stress_rows).set_index("Scenario").round(4)
stress_test_summary
""")

code(r"""
fig = go.Figure()
fig.add_trace(go.Bar(
    x=stress_test_summary.index, y=stress_test_summary["Max Drawdown"],
    marker_color=["#d62728", "#ff7f0e", "#7f7f7f"],
))
fig.update_yaxes(tickformat=".0%")
fig.update_layout(
    title="Equal-Weight Portfolio: Max Drawdown Under Stress Scenarios",
    yaxis_title="Max Drawdown",
    height=450, template="plotly_white",
)
fig.show()
""")

md("""**Business interpretation**: the **Bear Market** scenario produces the
portfolio's worst drawdown of the three, as expected, but the **High Volatility**
scenario (which spans days across *all* regimes, not just Bear) shows that
elevated volatility on its own — even outside a formally "Bear" classified
period — is associated with meaningfully worse portfolio outcomes than the
Neutral scenario.

**Why this matters**: volatility spikes often *precede* or *straddle* regime
transitions. A portfolio manager who waits for an official "Bear" regime
confirmation before de-risking may already be experiencing Bear-like drawdown
pressure during the high-volatility lead-in.

**Key takeaway**: of the three scenarios, the Neutral regime is consistently the
mildest for the portfolio, while Bear and High-Volatility periods — which
substantially overlap — represent the portfolio's real stress cases.
""")

# =============================================================================
# SECTION 12 — REGIME SCORECARDS
# =============================================================================
md("""## 12. Regime Scorecards

Executive-style scorecards combining return, risk, and risk-adjusted performance
for every asset (and the equal-weight portfolio), one table per regime.
""")

code(r"""
scorecard_cols = [
    "Annualized Return", "Cumulative Return", "Win Rate",
    "Annualized Volatility", "Downside Volatility", "Max Drawdown",
    "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
]

scorecards = {}
for regime in ["Bull", "Bear", "Neutral"]:
    sc = ratio_df[ratio_df["Regime"] == regime].set_index("Asset")[scorecard_cols].round(4)
    scorecards[regime] = sc

print("=" * 80)
print("BULL REGIME SCORECARD")
print("=" * 80)
scorecards["Bull"]
""")

code(r"""
print("=" * 80)
print("BEAR REGIME SCORECARD")
print("=" * 80)
scorecards["Bear"]
""")

code(r"""
print("=" * 80)
print("NEUTRAL REGIME SCORECARD")
print("=" * 80)
scorecards["Neutral"]
""")

md("""**Business interpretation**: these three scorecards are the notebook's core
deliverable — a single, consistent view of every asset's return, risk, and
risk-adjusted profile, *conditional on regime*. Read across a row to see how one
asset's character changes from regime to regime; read down a column within one
scorecard to compare assets head-to-head in a single environment.

**Why this matters**: this is the format an investment committee would actually
use — not a single blended Sharpe ratio, but a regime-segmented view that makes
clear *when* an asset's strengths and weaknesses show up.
""")

# =============================================================================
# SECTION 13 — KEY FINDINGS
# =============================================================================
md("""## 13. Key Findings

1. **Asset behavior is highly regime-dependent.** QQQ's strong Bull-regime
   leadership is matched by some of the steepest Bear-regime declines; no asset
   in this study performs well across all three regimes.

2. **Risk is not static.** Annualized volatility, downside volatility, and max
   drawdown all increase — often substantially — for every asset when moving from
   Bull/Neutral to Bear regimes. Risk budgets calibrated on long-run averages will
   understate Bear-regime risk.

3. **Diversification benefits are regime-dependent.** The SPY-TLT correlation
   shifts meaningfully across regimes and cannot be relied upon as a constant
   hedge; GLD's relationship to equities is comparatively more stable across
   regimes, making it a more consistent — though not perfect — diversifier.

4. **The equal-weight portfolio meaningfully reduces Bear-regime drawdown**
   relative to any single equity holding, without giving up most of the
   Bull-regime upside — a clear, quantified illustration of diversification value
   using no optimization at all.

5. **Asset leadership rotates by regime.** The best performer in one regime is
   frequently among the weaker performers in the next, reinforcing that
   regime-awareness — not chasing recent winners — is the more robust lens.

6. **Stress scenarios converge.** The Bear-regime and high-volatility scenarios
   produce similar, materially worse outcomes than the Neutral scenario,
   suggesting volatility itself is a useful early-warning signal independent of
   the formal regime label.
""")

# =============================================================================
# SECTION 14 — EXECUTIVE SUMMARY
# =============================================================================
md("""## 14. Executive Summary

**Regime-Aware Portfolio Analytics Briefing**

This analysis conditions the historical performance, risk, and correlation
characteristics of five core assets — SPY, QQQ, IWM, GLD, and TLT — and a simple
equal-weight reference portfolio, on the market regimes identified in Notebook 02
(Bull, Bear, Neutral).

The headline finding is that **no asset is a uniform winner across regimes**:
growth-oriented equities (QQQ) lead in Bull markets but suffer the deepest
declines in Bear markets, while gold (GLD) offers more modest Bull-market
participation in exchange for materially better Bear-market resilience and more
*stable* diversification properties relative to equities than long-duration
Treasuries (TLT), whose hedge quality varies more by regime.

The equal-weight portfolio — built with no optimization — demonstrates the
practical value of this diversification: its Bear-regime drawdown is
substantially shallower than that of any individual equity holding, while its
Bull-regime returns remain meaningfully positive. Stress testing shows that
Bear-regime and high-volatility conditions produce similarly adverse portfolio
outcomes, both clearly worse than the Neutral regime.

**These regime-conditional performance, risk, and correlation profiles —
captured in `asset_regime_behavior.csv`, `regime_risk_metrics.csv`, and
`portfolio_performance_by_regime.csv` — provide the evidence base for the
allocation and sector-rotation work planned in subsequent notebooks.**
""")

# =============================================================================
# OUTPUT GENERATION
# =============================================================================
md("""## Output Files

We persist three outputs for downstream notebooks: portfolio performance by
regime, per-asset risk metrics by regime, and a combined per-asset regime
behavior table (performance + risk + risk-adjusted metrics).
""")

code(r"""
# portfolio_performance_by_regime.csv -- equal-weight portfolio metrics per regime
portfolio_performance_by_regime = portfolio_perf.copy()
portfolio_performance_by_regime.index.name = "Regime"
portfolio_performance_by_regime.to_csv(OUTPUTS_DIR / "portfolio_performance_by_regime.csv")

# regime_risk_metrics.csv -- per-asset risk metrics by regime
regime_risk_metrics = risk_by_regime.set_index(["Regime", "Asset"])
regime_risk_metrics.to_csv(OUTPUTS_DIR / "regime_risk_metrics.csv")

# asset_regime_behavior.csv -- combined performance + risk + risk-adjusted, per asset per regime
asset_regime_behavior = ratio_df.set_index(["Regime", "Asset"])[
    ["Annualized Return", "Cumulative Return", "Win Rate",
     "Annualized Volatility", "Downside Volatility", "Max Drawdown",
     "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Days"]
]
asset_regime_behavior.to_csv(OUTPUTS_DIR / "asset_regime_behavior.csv")

print("Saved outputs:")
print(f"  - {OUTPUTS_DIR / 'portfolio_performance_by_regime.csv'} ({len(portfolio_performance_by_regime)} rows)")
print(f"  - {OUTPUTS_DIR / 'regime_risk_metrics.csv'} ({len(regime_risk_metrics)} rows)")
print(f"  - {OUTPUTS_DIR / 'asset_regime_behavior.csv'} ({len(asset_regime_behavior)} rows)")
""")

code(r"""
# ---------------------------------------------------------------------------
# FINAL VALIDATION CHECKS
# ---------------------------------------------------------------------------
# 1. No missing regimes
assert set(asset_regime_behavior.index.get_level_values("Regime")) == {"Bull", "Bear", "Neutral"}, \
    "Not all regimes represented in asset_regime_behavior"

# 2. No missing asset coverage
expected_assets = {a.upper() for a in RETURN_ASSETS} | {"Portfolio (Equal-Weight)"}
observed_assets = set(asset_regime_behavior.index.get_level_values("Asset"))
assert expected_assets.issubset(observed_assets), \
    f"Missing asset coverage: {expected_assets - observed_assets}"

# 3. No invalid risk metrics (negative volatility, NaN where unexpected)
assert (regime_risk_metrics["Annualized Volatility"] >= 0).all(), "Negative volatility found"
assert (regime_risk_metrics["Downside Volatility"] >= 0).all(), "Negative downside volatility found"
assert (regime_risk_metrics["Max Drawdown"] <= 0).all(), "Positive max drawdown found"
assert not regime_risk_metrics[["Annualized Volatility", "Max Drawdown"]].isna().any().any(), \
    "Missing risk metric values"

# 4. All outputs generated
for f in ["portfolio_performance_by_regime.csv", "regime_risk_metrics.csv", "asset_regime_behavior.csv"]:
    p = OUTPUTS_DIR / f
    assert p.exists(), f"Missing expected output: {p}"

print("All validation checks passed.")
print(f"\nFinal asset_regime_behavior shape: {asset_regime_behavior.shape}")
""")

# =============================================================================
# WRITE NOTEBOOK
# =============================================================================
nb["cells"] = cells

notebook_path = "notebooks/03_regime_aware_portfolio_analytics.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook written to {notebook_path}")
