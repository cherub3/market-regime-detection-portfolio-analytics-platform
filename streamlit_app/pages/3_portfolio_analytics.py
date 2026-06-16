"""
Portfolio Analytics.

Regime-aware portfolio performance and risk intelligence: portfolio
performance by regime, asset x regime heatmap, risk analytics, and
diversification insights. Data loaded exclusively via
utils.data_loader.load_all_data().
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go
import streamlit as st

from components.charts import build_sector_heatmap
from components.kpi_card import render_kpi_card
from components.layout import footer, page_header, section_divider, source_caption
from components.regime_badge import render_regime_badge
from utils.constants import REGIME_CLASSES, REGIME_COLORS
from utils.data_loader import load_all_data
from utils.formatting import format_number, format_percent
from utils.validation import summarize_health, validate_all

st.set_page_config(page_title="Portfolio Analytics", layout="wide")

PORTFOLIO_LABEL = "Portfolio (Equal-Weight)"

# ---------------------------------------------------------------------------
# DATA LOADING & VALIDATION (Phase A utilities only)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

REQUIRED = [
    "portfolio_performance_by_regime",
    "regime_risk_metrics",
    "asset_regime_behavior",
    "regime_labels",
]
missing_required = [name for name in REQUIRED if health.get(name) != "ok"]

page_header("Portfolio Analytics", "Regime-Aware Portfolio Performance & Risk Intelligence")

if missing_required:
    st.error(
        "Portfolio Analytics requires the following file(s), which are "
        f"missing or invalid: {', '.join(missing_required)}. "
        "Re-run the corresponding notebook(s) to populate `outputs/`."
    )
    st.stop()

portfolio_performance = data["portfolio_performance_by_regime"]
regime_risk_metrics = data["regime_risk_metrics"]
asset_regime_behavior = data["asset_regime_behavior"]
regime_labels = data["regime_labels"]

# ---------------------------------------------------------------------------
# DERIVED VALUES
# ---------------------------------------------------------------------------
current_regime = regime_labels["regime"].iloc[-1]

current_portfolio = portfolio_performance.loc[current_regime]
current_sharpe = current_portfolio["Sharpe Ratio"]
current_max_dd = current_portfolio["Max Drawdown"]

assets_current = asset_regime_behavior[
    (asset_regime_behavior["Regime"] == current_regime)
    & (asset_regime_behavior["Asset"] != PORTFOLIO_LABEL)
].set_index("Asset")

best_asset = assets_current["Sharpe Ratio"].idxmax()
worst_asset = assets_current["Sharpe Ratio"].idxmin()
best_asset_sharpe = assets_current.loc[best_asset, "Sharpe Ratio"]
worst_asset_sharpe = assets_current.loc[worst_asset, "Sharpe Ratio"]

# ---------------------------------------------------------------------------
# ROW 1 — KPI CARDS
# ---------------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    with st.container(border=True):
        st.markdown("**Current Regime**")
        render_regime_badge(current_regime)

with col2:
    render_kpi_card(
        label=f"Portfolio Sharpe ({current_regime})",
        value=format_number(current_sharpe, 2),
        status="good" if current_sharpe >= 0 else "bad",
        help_text="Equal-weight reference portfolio Sharpe ratio in the current regime.",
    )

with col3:
    render_kpi_card(
        label=f"Portfolio Max Drawdown ({current_regime})",
        value=format_percent(current_max_dd),
        status="bad" if current_max_dd < -0.10 else "warning",
        help_text="Equal-weight reference portfolio max drawdown in the current regime.",
    )

with col4:
    render_kpi_card(
        label=f"Best Asset ({current_regime})",
        value=best_asset,
        delta=f"Sharpe {format_number(best_asset_sharpe, 2)}",
        status="good",
        help_text="Highest-Sharpe asset in the current regime (excluding the portfolio itself).",
    )

with col5:
    render_kpi_card(
        label=f"Worst Asset ({current_regime})",
        value=worst_asset,
        delta=f"Sharpe {format_number(worst_asset_sharpe, 2)}",
        status="bad",
        help_text="Lowest-Sharpe asset in the current regime (excluding the portfolio itself).",
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 2 — PORTFOLIO PERFORMANCE BY REGIME
# ---------------------------------------------------------------------------
st.subheader("Portfolio Performance by Regime")

metrics_to_plot = ["Annualized Return", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown"]
perf = portfolio_performance.reindex(REGIME_CLASSES)

fig_perf = go.Figure()
for metric in metrics_to_plot:
    fig_perf.add_trace(go.Bar(
        x=perf.index,
        y=perf[metric],
        name=metric,
    ))
fig_perf.update_layout(
    title="Equal-Weight Portfolio Performance by Regime",
    barmode="group",
    template="plotly_white",
)
st.plotly_chart(fig_perf, width="stretch")
source_caption(3, "portfolio_performance_by_regime.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: The reference equal-weight portfolio has
delivered Sharpe ratios of
{format_number(perf.loc['Bull', 'Sharpe Ratio'], 2)} (Bull),
{format_number(perf.loc['Neutral', 'Sharpe Ratio'], 2)} (Neutral), and
{format_number(perf.loc['Bear', 'Sharpe Ratio'], 2)} (Bear), with a max
drawdown of {format_percent(perf.loc['Bear', 'Max Drawdown'])} during Bear
regimes.

**Why This Matters**: Risk-adjusted portfolio performance is highly
regime-dependent — the same allocation behaves very differently across
market environments.

**Key Takeaway**: In the current **{current_regime}** regime, the portfolio
has historically produced a Sharpe ratio of
**{format_number(current_sharpe, 2)}** with a max drawdown of
**{format_percent(current_max_dd)}**.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 3 — ASSET x REGIME HEATMAP (metric selector)
# ---------------------------------------------------------------------------
st.subheader("Asset x Regime Heatmap")

metric_options = {
    "Return": "Annualized Return",
    "Sharpe": "Sharpe Ratio",
    "Volatility": "Annualized Volatility",
    "Max Drawdown": "Max Drawdown",
}
selected_metric_label = st.radio(
    "Metric", options=list(metric_options.keys()), index=1, horizontal=True
)
selected_metric = metric_options[selected_metric_label]

heatmap_source = asset_regime_behavior[asset_regime_behavior["Asset"] != PORTFOLIO_LABEL]
fig_asset_heatmap = build_sector_heatmap(
    heatmap_source,
    value_col=selected_metric,
    sector_col="Asset",
    regime_col="Regime",
    title=f"Asset {selected_metric_label} by Regime",
)
st.plotly_chart(fig_asset_heatmap, width="stretch")
source_caption(3, "asset_regime_behavior.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: This heatmap shows {selected_metric_label} for
each asset (rows) across Bear, Neutral, and Bull regimes (columns).

**Why This Matters**: Asset behavior is not uniform across regimes — an
asset that looks attractive in Bull regimes may be a liability in Bear
regimes, and vice versa.

**Key Takeaway**: Use the Bear-regime column to identify which assets held
up (greener) versus which amplified losses (redder) — this directly informs
the diversification insights below.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 4 — RISK ANALYTICS
# ---------------------------------------------------------------------------
st.subheader("Risk Analytics")

risk_source = regime_risk_metrics[regime_risk_metrics["Asset"] != PORTFOLIO_LABEL]

col_vol, col_dd = st.columns(2)

with col_vol:
    fig_vol = go.Figure()
    for regime in REGIME_CLASSES:
        subset = risk_source[risk_source["Regime"] == regime]
        if subset.empty:
            continue
        fig_vol.add_trace(go.Bar(
            x=subset["Asset"],
            y=subset["Annualized Volatility"],
            name=regime,
            marker_color=REGIME_COLORS.get(regime, "#7f7f7f"),
        ))
    fig_vol.update_layout(
        title="Annualized Volatility by Asset & Regime",
        barmode="group",
        yaxis_tickformat=".0%",
        template="plotly_white",
    )
    st.plotly_chart(fig_vol, width="stretch")

with col_dd:
    fig_dd = go.Figure()
    for regime in REGIME_CLASSES:
        subset = risk_source[risk_source["Regime"] == regime]
        if subset.empty:
            continue
        fig_dd.add_trace(go.Bar(
            x=subset["Asset"],
            y=subset["Max Drawdown"],
            name=regime,
            marker_color=REGIME_COLORS.get(regime, "#7f7f7f"),
        ))
    fig_dd.update_layout(
        title="Max Drawdown by Asset & Regime",
        barmode="group",
        yaxis_tickformat=".0%",
        template="plotly_white",
    )
    st.plotly_chart(fig_dd, width="stretch")

source_caption(3, "regime_risk_metrics.csv")

# Sortino comparison for the portfolio across regimes (from asset_regime_behavior)
portfolio_rows = asset_regime_behavior[asset_regime_behavior["Asset"] == PORTFOLIO_LABEL].set_index("Regime")
fig_sortino = go.Figure(data=[go.Bar(
    x=[r for r in REGIME_CLASSES if r in portfolio_rows.index],
    y=[portfolio_rows.loc[r, "Sortino Ratio"] for r in REGIME_CLASSES if r in portfolio_rows.index],
    marker_color=[REGIME_COLORS.get(r, "#7f7f7f") for r in REGIME_CLASSES if r in portfolio_rows.index],
)])
fig_sortino.update_layout(title="Portfolio Sortino Ratio by Regime", template="plotly_white")
st.plotly_chart(fig_sortino, width="stretch")
source_caption(3, "asset_regime_behavior.csv")

with st.expander("Business Interpretation"):
    bear_vol_max = risk_source[risk_source["Regime"] == "Bear"].sort_values("Annualized Volatility", ascending=False)
    most_volatile_bear = bear_vol_max["Asset"].iloc[0] if not bear_vol_max.empty else "N/A"
    st.markdown(
        f"""
**Business Interpretation**: Volatility and drawdown both increase sharply
for most assets in Bear regimes, but not uniformly — **{most_volatile_bear}**
shows the highest Bear-regime volatility among individual assets.

**Why This Matters**: Position sizing and hedging decisions should account
for regime-conditional risk, not just long-run averages — an asset's
"normal" volatility can understate its Bear-regime risk significantly.

**Key Takeaway**: The portfolio's Sortino ratio
({format_number(portfolio_rows.loc[current_regime, 'Sortino Ratio'], 2) if current_regime in portfolio_rows.index else 'N/A'}
in {current_regime}) reflects how downside-specific risk compares across
regimes — Bear regimes show materially worse downside-adjusted returns.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 5 — DIVERSIFICATION INSIGHTS
# ---------------------------------------------------------------------------
st.subheader("Diversification Insights")

bear_assets = asset_regime_behavior[
    (asset_regime_behavior["Regime"] == "Bear") & (asset_regime_behavior["Asset"] != PORTFOLIO_LABEL)
].set_index("Asset")
bull_assets = asset_regime_behavior[
    (asset_regime_behavior["Regime"] == "Bull") & (asset_regime_behavior["Asset"] != PORTFOLIO_LABEL)
].set_index("Asset")

best_bear_diversifier = bear_assets["Sharpe Ratio"].idxmax()
best_bull_performer = bull_assets["Sharpe Ratio"].idxmax()
highest_risk_asset = bear_assets["Max Drawdown"].idxmin()  # most negative drawdown

# "Most consistent" = smallest range of Sharpe Ratio across regimes.
sharpe_by_asset = asset_regime_behavior[asset_regime_behavior["Asset"] != PORTFOLIO_LABEL].pivot_table(
    index="Asset", columns="Regime", values="Sharpe Ratio"
)
sharpe_range = (sharpe_by_asset.max(axis=1) - sharpe_by_asset.min(axis=1))
most_consistent_asset = sharpe_range.idxmin()

c1, c2, c3, c4 = st.columns(4)

with c1:
    with st.container(border=True):
        st.markdown("**Best Bear-Regime Diversifier**")
        st.markdown(f"### {best_bear_diversifier}")
        st.caption(f"Sharpe {format_number(bear_assets.loc[best_bear_diversifier, 'Sharpe Ratio'], 2)} in Bear")

with c2:
    with st.container(border=True):
        st.markdown("**Best Bull-Regime Performer**")
        st.markdown(f"### {best_bull_performer}")
        st.caption(f"Sharpe {format_number(bull_assets.loc[best_bull_performer, 'Sharpe Ratio'], 2)} in Bull")

with c3:
    with st.container(border=True):
        st.markdown("**Highest-Risk Asset (Bear)**")
        st.markdown(f"### {highest_risk_asset}")
        st.caption(f"Max Drawdown {format_percent(bear_assets.loc[highest_risk_asset, 'Max Drawdown'])} in Bear")

with c4:
    with st.container(border=True):
        st.markdown("**Most Consistent Asset**")
        st.markdown(f"### {most_consistent_asset}")
        st.caption(f"Sharpe range {format_number(sharpe_range.loc[most_consistent_asset], 2)} across regimes")

source_caption(3, "asset_regime_behavior.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: **{best_bear_diversifier}** has been the most
effective Bear-regime diversifier historically, while **{best_bull_performer}**
has led performance during Bull regimes. **{highest_risk_asset}** has shown
the deepest Bear-regime drawdown, and **{most_consistent_asset}** has the
narrowest Sharpe-ratio range across regimes (most consistent behavior).

**Why This Matters**: A portfolio built only for Bull-regime performance
(e.g. overweighting {best_bull_performer}) carries concentrated downside
risk in Bear regimes via assets like {highest_risk_asset}.

**Key Takeaway**: {best_bear_diversifier} and {most_consistent_asset} are
the strongest candidates for reducing regime-conditional risk without
requiring active regime forecasting.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 6 — CURRENT REGIME ASSESSMENT
# ---------------------------------------------------------------------------
st.subheader("Current Regime Assessment")

with st.container(border=True):
    st.markdown(f"### {render_regime_badge(current_regime, render=False)}", unsafe_allow_html=True)
    st.markdown(
        f"""
The reference equal-weight portfolio has historically delivered an
annualized return of
**{format_percent(current_portfolio['Annualized Return'])}**, a Sharpe ratio
of **{format_number(current_sharpe, 2)}**, and a max drawdown of
**{format_percent(current_max_dd)}** during **{current_regime}** regimes.

Within this regime, **{best_asset}** has been the strongest individual
performer (Sharpe {format_number(best_asset_sharpe, 2)}) and
**{worst_asset}** the weakest (Sharpe {format_number(worst_asset_sharpe, 2)}).

**Portfolio implication**: if the current {current_regime} regime persists
(see Market Regime Monitor for transition probabilities), historical
portfolio behavior suggests returns and drawdown consistent with the figures
above. {best_bear_diversifier} and {most_consistent_asset} remain relevant
as risk-reducing holdings should conditions shift toward Bear.
"""
    )

source_caption(3, "portfolio_performance_by_regime.csv / asset_regime_behavior.csv / regime_risk_metrics.csv")

footer()
