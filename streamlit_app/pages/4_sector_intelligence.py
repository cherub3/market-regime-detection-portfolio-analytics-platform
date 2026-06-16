"""
Sector Intelligence.

Regime-aware sector leadership and rotation analytics: sector leadership by
regime, sector x regime heatmap, resilience vs. sensitivity scatter, and
sector insight cards. Data loaded exclusively via
utils.data_loader.load_all_data().
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.express as px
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

st.set_page_config(page_title="Sector Intelligence", layout="wide")

# ---------------------------------------------------------------------------
# DATA LOADING & VALIDATION (Phase A utilities only)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

REQUIRED = [
    "sector_regime_performance",
    "sector_leadership",
    "sector_risk_profiles",
    "regime_labels",
]
missing_required = [name for name in REQUIRED if health.get(name) != "ok"]

page_header("Sector Intelligence", "Regime-Aware Sector Leadership & Rotation Analytics")

if missing_required:
    st.error(
        "Sector Intelligence requires the following file(s), which are "
        f"missing or invalid: {', '.join(missing_required)}. "
        "Re-run the corresponding notebook(s) to populate `outputs/`."
    )
    st.stop()

sector_regime_performance = data["sector_regime_performance"]
sector_leadership = data["sector_leadership"]
sector_risk_profiles = data["sector_risk_profiles"]
regime_labels = data["regime_labels"]

# ---------------------------------------------------------------------------
# DERIVED VALUES
# ---------------------------------------------------------------------------
current_regime = regime_labels["regime"].iloc[-1]

current_leaders = sector_leadership[sector_leadership["Regime"] == current_regime].sort_values("Rank")
top_sector_current = current_leaders.iloc[0]["Sector"]
top_sector_current_sharpe = current_leaders.iloc[0]["Sharpe Ratio"]

most_resilient_sector = sector_risk_profiles["Resilience Score"].idxmax()
most_sensitive_sector = sector_risk_profiles["Regime Sensitivity (Range)"].idxmax()

# "Sector Leadership Confidence" = Sharpe-ratio gap between rank 1 and rank 2
# in the current regime, as a proxy for how clear-cut the leadership is.
leadership_gap = current_leaders.iloc[0]["Sharpe Ratio"] - current_leaders.iloc[1]["Sharpe Ratio"]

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
        label=f"Top Sector ({current_regime})",
        value=top_sector_current,
        delta=f"Sharpe {format_number(top_sector_current_sharpe, 2)}",
        status="good",
        help_text="Highest-Sharpe sector in the current regime.",
    )

with col3:
    render_kpi_card(
        label="Most Resilient Sector",
        value=most_resilient_sector,
        delta=f"Score {format_number(sector_risk_profiles.loc[most_resilient_sector, 'Resilience Score'], 2)}",
        status="good",
        help_text="Highest cross-regime resilience score (Notebook 04).",
    )

with col4:
    render_kpi_card(
        label="Most Sensitive Sector",
        value=most_sensitive_sector,
        delta=f"Range {format_number(sector_risk_profiles.loc[most_sensitive_sector, 'Regime Sensitivity (Range)'], 2)}",
        status="warning",
        help_text="Largest Bull-Bear performance range (Notebook 04).",
    )

with col5:
    render_kpi_card(
        label="Sector Leadership Confidence",
        value=format_number(leadership_gap, 2),
        help_text=(
            f"Sharpe-ratio gap between the #1 and #2 sectors in the current "
            f"({current_regime}) regime — a larger gap indicates clearer leadership."
        ),
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 2 — SECTOR LEADERSHIP BY REGIME
# ---------------------------------------------------------------------------
st.subheader("Sector Leadership by Regime")

tabs = st.tabs(REGIME_CLASSES)
for tab, regime in zip(tabs, REGIME_CLASSES):
    with tab:
        regime_data = sector_leadership[sector_leadership["Regime"] == regime].sort_values("Sharpe Ratio", ascending=True)
        fig = go.Figure(data=[go.Bar(
            x=regime_data["Sharpe Ratio"],
            y=regime_data["Sector"],
            orientation="h",
            marker_color=REGIME_COLORS.get(regime, "#7f7f7f"),
            text=[format_number(v, 2) for v in regime_data["Sharpe Ratio"]],
            textposition="auto",
        )])
        fig.update_layout(
            title=f"Sector Sharpe Ratio Ranking — {regime}",
            xaxis_title="Sharpe Ratio",
            template="plotly_white",
        )
        st.plotly_chart(fig, width="stretch")

source_caption(4, "sector_leadership.csv")

with st.expander("Business Interpretation"):
    bear_leaders = sector_leadership[sector_leadership["Regime"] == "Bear"].sort_values("Sharpe Ratio", ascending=False)
    bear_top = bear_leaders.iloc[0]["Sector"]
    bull_leaders = sector_leadership[sector_leadership["Regime"] == "Bull"].sort_values("Sharpe Ratio", ascending=False)
    bull_top = bull_leaders.iloc[0]["Sector"]
    st.markdown(
        f"""
**Business Interpretation**: {bull_top} leads Bull-regime sector rankings,
while **{bear_top}** has the highest (relative) Sharpe ratio among sectors
during Bear regimes — even though its Bear-regime Sharpe is much lower than
its Bull-regime Sharpe, it has lost the least on a risk-adjusted basis.

**Why This Matters**: Sector leadership is not static — the sector that
outperforms in a Bull regime is not necessarily the one that holds up best
in a Bear regime. Use the tabs above to compare rankings across all three
regimes.

**Key Takeaway**: {bear_top} being the relative Bear-regime leader is a
data-driven finding, not a traditional "defensive sector" assumption —
position sizing decisions should reflect this rather than generic
defensive-sector heuristics.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 3 — SECTOR x REGIME HEATMAP (metric selector)
# ---------------------------------------------------------------------------
st.subheader("Sector x Regime Heatmap")

metric_options = {
    "Return": "Annualized Return",
    "Sharpe": "Sharpe Ratio",
    "Volatility": "Annualized Volatility",
    "Max Drawdown": "Max Drawdown",
}
selected_metric_label = st.radio(
    "Metric", options=list(metric_options.keys()), index=1, horizontal=True, key="sector_heatmap_metric"
)
selected_metric = metric_options[selected_metric_label]

fig_sector_heatmap = build_sector_heatmap(
    sector_regime_performance,
    value_col=selected_metric,
    sector_col="Sector",
    regime_col="Regime",
    title=f"Sector {selected_metric_label} by Regime",
)
st.plotly_chart(fig_sector_heatmap, width="stretch")
source_caption(4, "sector_regime_performance.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: This heatmap shows {selected_metric_label} for
each sector (rows) across Bear, Neutral, and Bull regimes (columns).

**Why This Matters**: Side-by-side comparison highlights which sectors
rotate strongly with the regime cycle versus which stay relatively stable.

**Key Takeaway**: In the current **{current_regime}** regime, **{top_sector_current}**
shows the strongest {selected_metric_label.lower()} — cross-reference with
the resilience/sensitivity scatter below before increasing exposure.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 4 — RESILIENCE VS SENSITIVITY SCATTER
# ---------------------------------------------------------------------------
st.subheader("Resilience vs. Regime Sensitivity")

scatter_df = sector_risk_profiles.reset_index()

fig_scatter = px.scatter(
    scatter_df,
    x="Regime Sensitivity (Range)",
    y="Resilience Score",
    text="Sector",
    color="Sector",
    title="Sector Resilience vs. Regime Sensitivity",
)
fig_scatter.update_traces(textposition="top center", marker=dict(size=14))
fig_scatter.update_layout(template="plotly_white", showlegend=False)
st.plotly_chart(fig_scatter, width="stretch")
source_caption(4, "sector_risk_profiles.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: Sectors in the upper-left (high resilience, low
sensitivity) are the most stable across regimes; sectors in the lower-right
(low resilience, high sensitivity) swing the most with the regime cycle.

**Why This Matters**: This chart separates "stable core holdings" from
"tactical, regime-dependent" sectors at a glance.

**Key Takeaway**: **{most_resilient_sector}** is the most resilient sector
overall (Resilience Score
{format_number(sector_risk_profiles.loc[most_resilient_sector, 'Resilience Score'], 2)}),
while **{most_sensitive_sector}** is the most regime-sensitive (Sensitivity
{format_number(sector_risk_profiles.loc[most_sensitive_sector, 'Regime Sensitivity (Range)'], 2)})
— size {most_sensitive_sector} positions with regime risk explicitly in mind.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 5 — SECTOR INSIGHT CARDS
# ---------------------------------------------------------------------------
st.subheader("Sector Insight Cards")

bear_leaders = sector_leadership[sector_leadership["Regime"] == "Bear"].sort_values("Sharpe Ratio", ascending=False)
bull_leaders = sector_leadership[sector_leadership["Regime"] == "Bull"].sort_values("Sharpe Ratio", ascending=False)

top_bull_sector = bull_leaders.iloc[0]
top_bear_sector = bear_leaders.iloc[0]

c1, c2, c3, c4 = st.columns(4)

with c1:
    with st.container(border=True):
        st.markdown("**Top Bull Sector**")
        st.markdown(f"### {top_bull_sector['Sector']}")
        st.caption(f"Sharpe {format_number(top_bull_sector['Sharpe Ratio'], 2)} in Bull")

with c2:
    with st.container(border=True):
        st.markdown("**Top Bear Sector (Relative)**")
        st.markdown(f"### {top_bear_sector['Sector']}")
        st.caption(f"Sharpe {format_number(top_bear_sector['Sharpe Ratio'], 2)} in Bear")

with c3:
    with st.container(border=True):
        st.markdown("**Most Resilient Sector**")
        st.markdown(f"### {most_resilient_sector}")
        st.caption(f"Resilience {format_number(sector_risk_profiles.loc[most_resilient_sector, 'Resilience Score'], 2)}")

with c4:
    with st.container(border=True):
        st.markdown("**Most Regime-Sensitive Sector**")
        st.markdown(f"### {most_sensitive_sector}")
        st.caption(f"Sensitivity {format_number(sector_risk_profiles.loc[most_sensitive_sector, 'Regime Sensitivity (Range)'], 2)}")

source_caption(4, "sector_leadership.csv / sector_risk_profiles.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: **{top_bull_sector['Sector']}** leads in Bull
regimes, and notably **{top_bear_sector['Sector']}** is also the relative
Bear-regime leader — the same sector tops both rankings in this dataset.

**Why This Matters**: This is a counter-narrative finding relative to
traditional "rotate into defensives in a downturn" heuristics. The data does
not support rotating out of {top_bull_sector['Sector']} purely on a regime
signal.

**Key Takeaway**: {most_resilient_sector} (most resilient) and
{top_bear_sector['Sector']} (Bear-regime relative leader) are the two
sectors best supported by the data for risk-aware core exposure;
{most_sensitive_sector} carries the highest regime-rotation risk and should
be sized tactically.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 6 — CURRENT REGIME ASSESSMENT
# ---------------------------------------------------------------------------
st.subheader("Current Regime Assessment")

current_sector_table = sector_leadership[sector_leadership["Regime"] == current_regime].sort_values("Rank")
weakest_current_sector = current_sector_table.iloc[-1]

with st.container(border=True):
    st.markdown(f"### {render_regime_badge(current_regime, render=False)}", unsafe_allow_html=True)
    st.markdown(
        f"""
In the current **{current_regime}** regime, **{top_sector_current}** is the
leading sector (Sharpe {format_number(top_sector_current_sharpe, 2)}), while
**{weakest_current_sector['Sector']}** ranks last (Sharpe
{format_number(weakest_current_sector['Sharpe Ratio'], 2)}).

**Risk sectors**: **{most_sensitive_sector}** carries the highest
cross-regime sensitivity (range
{format_number(sector_risk_profiles.loc[most_sensitive_sector, 'Regime Sensitivity (Range)'], 2)})
and would be the first sector to re-rate materially if the regime shifts.

**Defensive / stable sectors**: **{most_resilient_sector}** has the highest
resilience score
({format_number(sector_risk_profiles.loc[most_resilient_sector, 'Resilience Score'], 2)})
across all regimes observed.

**Positioning implication**: While {current_regime} persists, sector
exposure consistent with {top_sector_current}'s historical {current_regime}-regime
leadership is supported by the data, balanced with
{most_resilient_sector}'s cross-regime stability as a core holding.
"""
    )

source_caption(4, "sector_leadership.csv / sector_regime_performance.csv / sector_risk_profiles.csv")

footer()
