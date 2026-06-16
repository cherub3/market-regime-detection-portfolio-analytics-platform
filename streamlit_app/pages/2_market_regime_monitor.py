"""
Market Regime Monitor.

Historical regime analysis and transition intelligence: current regime
status, full regime timeline, transition matrix, regime characteristics,
and duration analysis. Data loaded exclusively via
utils.data_loader.load_all_data().
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import build_regime_timeline, build_transition_heatmap
from components.kpi_card import render_kpi_card
from components.layout import footer, page_header, section_divider, source_caption
from components.regime_badge import render_regime_badge
from utils.constants import REGIME_CLASSES, REGIME_COLORS
from utils.data_loader import load_all_data
from utils.formatting import format_duration, format_number, format_percent
from utils.validation import summarize_health, validate_all

st.set_page_config(page_title="Market Regime Monitor", layout="wide")

# ---------------------------------------------------------------------------
# DATA LOADING & VALIDATION (Phase A utilities only)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

REQUIRED = ["regime_labels", "regime_summary", "regime_transition_matrix"]
missing_required = [name for name in REQUIRED if health.get(name) != "ok"]

page_header("Market Regime Monitor", "Historical Regime Analysis & Transition Intelligence")

if missing_required:
    st.error(
        "The Market Regime Monitor requires the following file(s), which are "
        f"missing or invalid: {', '.join(missing_required)}. "
        "Re-run the corresponding notebook(s) to populate `outputs/`."
    )
    st.stop()

regime_labels = data["regime_labels"]
regime_summary = data["regime_summary"]
transition_matrix = data["regime_transition_matrix"]

# ---------------------------------------------------------------------------
# DERIVED VALUES
# ---------------------------------------------------------------------------
current_regime = regime_labels["regime"].iloc[-1]

# Current episode duration = consecutive trailing days with the same regime label.
regime_series = regime_labels["regime"]
current_duration = 1
for i in range(len(regime_series) - 2, -1, -1):
    if regime_series.iloc[i] == current_regime:
        current_duration += 1
    else:
        break

avg_duration = regime_summary.loc[current_regime, "Avg Duration (days)"]
longest_duration = regime_summary.loc[current_regime, "Longest (days)"]

# Most likely next regime, per transition matrix row for the current regime.
transition_row = transition_matrix.loc[current_regime]
most_likely_next = transition_row.idxmax()
most_likely_next_prob = transition_row.max()
stay_probability = transition_row[current_regime]

# ---------------------------------------------------------------------------
# ROW 1 — REGIME STATUS KPIs
# ---------------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    with st.container(border=True):
        st.markdown("**Current Regime**")
        render_regime_badge(current_regime)

with col2:
    render_kpi_card(
        label="Current Duration",
        value=format_duration(current_duration),
        help_text="Consecutive trading days in the current regime.",
    )

with col3:
    render_kpi_card(
        label="Average Duration",
        value=format_duration(avg_duration),
        help_text=f"Historical average duration of {current_regime} episodes.",
    )

with col4:
    render_kpi_card(
        label="Probability of Staying",
        value=format_percent(stay_probability),
        help_text=f"Transition-matrix probability of remaining in {current_regime}.",
    )

with col5:
    with st.container(border=True):
        st.markdown("**Most Likely Next Regime**")
        render_regime_badge(most_likely_next)
        st.caption(f"{format_percent(most_likely_next_prob)} probability")

section_divider()

# ---------------------------------------------------------------------------
# ROW 2 — REGIME TIMELINE (with date range selector)
# ---------------------------------------------------------------------------
st.subheader("Regime Timeline")

range_options = {"1Y": 252, "3Y": 756, "5Y": 1260, "All": len(regime_labels)}
selected_range = st.radio(
    "Date range", options=list(range_options.keys()), index=3, horizontal=True
)
window = min(range_options[selected_range], len(regime_labels))
timeline_df = regime_labels.tail(window)

fig_timeline = build_regime_timeline(
    timeline_df, title=f"Regime Timeline & SPY Price Index ({selected_range})"
)
st.plotly_chart(fig_timeline, width="stretch")
source_caption(2, "regime_labels.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: The chart overlays a SPY price index (built from
daily returns) with the regime classification for each day, over the
selected window ({selected_range}).

**Why This Matters**: Visualizing regime history alongside price shows how
each regime aligns with actual market drawdowns and rallies — Bear regimes
should align with major drawdowns (e.g. 2020, 2022), and Bull regimes with
sustained uptrends.

**Key Takeaway**: The current **{current_regime}** regime sits at the
right-hand edge of this chart — compare its color and recent path to prior
episodes of the same regime to gauge how "typical" current conditions look.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 3 — TRANSITION MATRIX
# ---------------------------------------------------------------------------
st.subheader("Regime Transition Matrix")

fig_heatmap = build_transition_heatmap(transition_matrix, title="Regime Transition Probabilities")
st.plotly_chart(fig_heatmap, width="stretch")
source_caption(2, "regime_transition_matrix.csv")

with st.expander("Business Interpretation"):
    diag_min = min(transition_matrix.loc[r, r] for r in REGIME_CLASSES if r in transition_matrix.index)
    st.markdown(
        f"""
**Business Interpretation**: Each row shows the probability of moving from
the row's regime to each column's regime on the next trading day. The
diagonal (e.g. Bull→Bull, Bear→Bear, Neutral→Neutral) represents the
probability of remaining in the same regime.

**Why This Matters**: All three diagonal probabilities exceed
{format_percent(diag_min)}, confirming that regimes are highly persistent —
once the market enters a regime, it tends to stay there for an extended
period (see Row 5 duration analysis).

**Key Takeaway**: From **{current_regime}**, the probability of remaining in
{current_regime} tomorrow is **{format_percent(stay_probability)}**, versus
**{format_percent(most_likely_next_prob if most_likely_next != current_regime else transition_row.drop(current_regime).max())}**
for the most likely alternative ({most_likely_next if most_likely_next != current_regime else transition_row.drop(current_regime).idxmax()}).
Regime changes are the exception, not the norm, on any given day.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 4 — REGIME CHARACTERISTICS
# ---------------------------------------------------------------------------
st.subheader("Regime Characteristics")

characteristics = pd.DataFrame({
    "Annualized Return": regime_summary["Annualized Return (from daily mean)"],
    "Volatility (21d, ann.)": regime_summary["vol_21d"] * (252 ** 0.5),
    "Average VIX": regime_summary["vix"],
    "Average Duration (days)": regime_summary["Avg Duration (days)"],
})
characteristics = characteristics.reindex(REGIME_CLASSES)

fig_chars = go.Figure()
for col in ["Annualized Return", "Volatility (21d, ann.)"]:
    fig_chars.add_trace(go.Bar(
        x=characteristics.index,
        y=characteristics[col],
        name=col,
    ))
fig_chars.update_layout(
    title="Regime Comparison — Return & Volatility (Annualized)",
    barmode="group",
    yaxis_tickformat=".0%",
    template="plotly_white",
)
st.plotly_chart(fig_chars, width="stretch")

col_vix, col_dur = st.columns(2)
with col_vix:
    fig_vix = go.Figure(data=[go.Bar(
        x=characteristics.index,
        y=characteristics["Average VIX"],
        marker_color=[REGIME_COLORS.get(r, "#7f7f7f") for r in characteristics.index],
    )])
    fig_vix.update_layout(title="Average VIX by Regime", template="plotly_white")
    st.plotly_chart(fig_vix, width="stretch")

with col_dur:
    fig_dur = go.Figure(data=[go.Bar(
        x=characteristics.index,
        y=characteristics["Average Duration (days)"],
        marker_color=[REGIME_COLORS.get(r, "#7f7f7f") for r in characteristics.index],
    )])
    fig_dur.update_layout(title="Average Duration (days) by Regime", template="plotly_white")
    st.plotly_chart(fig_dur, width="stretch")

source_caption(2, "regime_summary.csv")

with st.expander("Business Interpretation"):
    bull_ret = format_percent(characteristics.loc["Bull", "Annualized Return"])
    bear_ret = format_percent(characteristics.loc["Bear", "Annualized Return"])
    st.markdown(
        f"""
**Business Interpretation**: Bull regimes have historically delivered
{bull_ret} annualized returns at the lowest average VIX, while Bear regimes
show {bear_ret} annualized returns at the highest average VIX and volatility.

**Why This Matters**: These figures quantify the return/risk trade-off
embedded in each regime — they are the basis for the regime-conditional
portfolio performance shown in Portfolio Analytics.

**Key Takeaway**: The current **{current_regime}** regime has historically
produced {format_percent(characteristics.loc[current_regime, 'Annualized Return'])}
annualized returns with average VIX of
{format_number(characteristics.loc[current_regime, 'Average VIX'], 1)} —
use this as the baseline expectation while this regime persists.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 5 — REGIME DURATION ANALYSIS
# ---------------------------------------------------------------------------
st.subheader("Regime Duration Analysis")

fig_duration = go.Figure(data=[
    go.Bar(name="Current Duration", x=[current_regime], y=[current_duration], marker_color="#1f3864"),
    go.Bar(name="Historical Average", x=[current_regime], y=[avg_duration], marker_color="#9ca3af"),
    go.Bar(name="Historical Maximum", x=[current_regime], y=[longest_duration], marker_color="#d1d5db"),
])
fig_duration.update_layout(
    title=f"{current_regime} Regime Duration — Current vs. Historical",
    yaxis_title="Days",
    barmode="group",
    template="plotly_white",
)
st.plotly_chart(fig_duration, width="stretch")

pct_of_avg = (current_duration / avg_duration) * 100 if avg_duration else 0

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: The current {current_regime} episode is on day
{current_duration}, compared to a historical average duration of
{format_number(avg_duration, 0)} days and a maximum observed duration of
{format_number(longest_duration, 0)} days for this regime.

**Why This Matters**: Comparing current duration to historical norms gives a
sense of how "early" or "late" the current episode is relative to past
episodes of the same regime.

**Key Takeaway**: Current regime is **{format_number(pct_of_avg, 0)}%**
through its historical average duration — {"still early in a typical episode" if pct_of_avg < 50 else "past the midpoint of a typical episode" if pct_of_avg < 100 else "already longer than the historical average for this regime"}.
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
The market is currently in a **{current_regime}** regime, on day
**{current_duration}** of this episode (historical average for
{current_regime}: **{format_number(avg_duration, 0)} days**; longest on
record: **{format_number(longest_duration, 0)} days**).

Historically, {current_regime} regimes have delivered
**{format_percent(characteristics.loc[current_regime, 'Annualized Return'])}**
annualized returns with an average VIX of
**{format_number(characteristics.loc[current_regime, 'Average VIX'], 1)}**.

The transition matrix assigns a **{format_percent(stay_probability)}**
probability of remaining in {current_regime} on the next trading day, versus
**{format_percent(transition_row.drop(current_regime).max())}** for the most
likely alternative ({transition_row.drop(current_regime).idxmax()}).

**Expected near-term behavior**: absent a regime change, continuation of
{current_regime}-regime characteristics (return, volatility, and VIX levels
shown above) is the base case. See the Forecast Intelligence page for the
model's explicit next-day forecast.
"""
    )

source_caption(2, "regime_labels.csv / regime_summary.csv / regime_transition_matrix.csv")

footer()
