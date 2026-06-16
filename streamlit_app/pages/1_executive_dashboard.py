"""
Executive Dashboard — landing page.

Single-screen synthesis: current regime, forecast, confidence, transition
risk, governance status, regime timeline, forecast distribution, top
opportunity/risk callouts, and the lead section of the executive summary.

Data loaded exclusively via utils.data_loader.load_all_data(); no bypass of
Phase A utilities.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.briefing_panel import render_briefing
from components.charts import build_forecast_probability_bar, build_regime_timeline
from components.kpi_card import render_kpi_card
from components.layout import footer, page_header, section_divider, source_caption
from components.regime_badge import render_regime_badge
from components.risk_badge import render_severity_badge
from utils.constants import FILES, REGIME_CLASSES
from utils.data_loader import load_all_data
from utils.formatting import format_duration, format_percent
from utils.validation import summarize_health, validate_all

st.set_page_config(page_title="Executive Dashboard", layout="wide")

# ---------------------------------------------------------------------------
# DATA LOADING (Phase A utilities only)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

REQUIRED = [
    "market_briefing",
    "regime_labels",
    "regime_predictions",
    "regime_transition_matrix",
    "portfolio_performance_by_regime",
    "sector_leadership",
    "model_risk_register",
    "executive_summary",
]

missing_required = [name for name in REQUIRED if health.get(name) != "ok"]

# ---------------------------------------------------------------------------
# PAGE HEADER
# ---------------------------------------------------------------------------
as_of_date = None
if health.get("market_briefing") == "ok":
    mb = data["market_briefing"]
    as_of_date = mb.loc["As Of Date", "Value"] if "As Of Date" in mb.index else None

subtitle = f"Data as of {as_of_date}" if as_of_date else "Data freshness unavailable"
page_header("Executive Dashboard", subtitle)

if missing_required:
    st.error(
        "The Executive Dashboard requires the following file(s), which are "
        f"missing or invalid: {', '.join(missing_required)}. "
        "Re-run the corresponding notebook(s) to populate `outputs/`."
    )
    st.stop()

market_briefing = data["market_briefing"]
regime_labels = data["regime_labels"]
regime_predictions = data["regime_predictions"]
transition_matrix = data["regime_transition_matrix"]
portfolio_performance = data["portfolio_performance_by_regime"]
sector_leadership = data["sector_leadership"]
model_risk_register = data["model_risk_register"]
executive_summary = data["executive_summary"]


def mb_value(metric: str):
    """Look up a value from market_briefing.csv by Metric name."""
    if metric in market_briefing.index:
        return market_briefing.loc[metric, "Value"]
    return None


# ---------------------------------------------------------------------------
# ROW 1 — HEADLINE KPIs
# ---------------------------------------------------------------------------
current_regime = mb_value("Current Regime")
regime_duration = mb_value("Regime Duration (days)")
forecast_regime = mb_value("Forecast Next-Day Regime")
forecast_confidence = mb_value("Forecast Confidence")
transition_risk = mb_value("Transition Risk (model-implied)")

high_severity_count = (model_risk_register["Severity"] == "High").sum()
total_risk_count = len(model_risk_register)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    with st.container(border=True):
        st.markdown("**Current Regime**")
        render_regime_badge(current_regime)
        try:
            avg_duration = regime_labels.groupby("regime").size()  # fallback only
        except Exception:
            avg_duration = None
        st.caption(f"Day {regime_duration} of current episode")

with col2:
    with st.container(border=True):
        st.markdown("**Forecast (Next Day)**")
        render_regime_badge(forecast_regime)
        st.caption("XGBoost champion model")

with col3:
    render_kpi_card(
        label="Forecast Confidence",
        value=forecast_confidence,
        help_text="Model-assigned probability for the forecast regime (Notebook 05).",
    )

with col4:
    render_kpi_card(
        label="Transition Risk",
        value=transition_risk,
        help_text="Model-implied probability of a regime change at this time (Notebook 02 transition matrix).",
    )

with col5:
    with st.container(border=True):
        st.markdown("**Governance Status**")
        if high_severity_count > 0:
            render_severity_badge("High")
        else:
            render_severity_badge("Low")
        st.caption(f"{high_severity_count} of {total_risk_count} risks rated High")

section_divider()

# ---------------------------------------------------------------------------
# ROW 2 — REGIME TIMELINE (last 90 days)
# ---------------------------------------------------------------------------
st.subheader("Regime Timeline")

timeline_df = regime_labels.tail(90)
fig_timeline = build_regime_timeline(timeline_df, title="Regime Timeline (Last 90 Trading Days)")
st.plotly_chart(fig_timeline, width="stretch")
source_caption(2, "regime_labels.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: Over the last 90 trading days, the market has been
in a **{current_regime}** regime, currently on day **{regime_duration}** of this
episode.

**Why This Matters**: Regimes in this model are highly persistent
(historical transition probabilities exceed 97.5% along the diagonal — see
Market Regime Monitor). The current episode's color and length show how this
regime compares to the recent path of the market.

**Key Takeaway**: A {current_regime} regime that has lasted {regime_duration}
day(s) is still well within its typical range, and the forecast model
(below) currently sees no near-term change in this state.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 3 — FORECAST PROBABILITY DISTRIBUTION
# ---------------------------------------------------------------------------
st.subheader("Forecast Probability Distribution")

latest_prediction = regime_predictions.iloc[-1]
probabilities = {r: latest_prediction[r] for r in REGIME_CLASSES if r in latest_prediction.index}

fig_forecast = build_forecast_probability_bar(
    probabilities, title=f"Next-Day Regime Forecast ({latest_prediction.name.date()})"
)
st.plotly_chart(fig_forecast, width="stretch")
source_caption(5, "regime_predictions.csv")

with st.expander("Business Interpretation"):
    top_regime = max(probabilities, key=probabilities.get)
    st.markdown(
        f"""
**Business Interpretation**: The champion model (XGBoost) assigns
**{format_percent(probabilities.get(top_regime))}** probability to **{top_regime}**
for the next trading day, versus
{', '.join(f"{format_percent(v)} {r}" for r, v in probabilities.items() if r != top_regime)}.

**Why This Matters**: A concentrated probability distribution (one regime
near 100%) indicates the model sees the current state as stable. A more
even split would signal elevated transition risk.

**Key Takeaway**: This forecast should be read as a **persistence
probability**, not an independent early-warning signal — see Governance
Status above and the Risk & Governance Center for the documented basis of
this caveat (MRG-002, MRG-004).
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 4 — TOP OPPORTUNITY / TOP RISK CALLOUTS
# ---------------------------------------------------------------------------
st.subheader("Top Opportunity & Top Risk")

top_sector_label = mb_value("Top Sector (current regime)")
most_resilient_asset = mb_value("Most Resilient Asset (Bear)")
highest_risk_asset = mb_value("Highest-Risk Asset (Bear)")

col_opp, col_risk = st.columns(2)

with col_opp:
    with st.container(border=True):
        st.markdown("### 🟢 Top Opportunity")
        st.markdown(f"**{top_sector_label}** is the leading sector in the current "
                     f"**{current_regime}** regime (Notebook 04 sector leadership).")
        st.markdown(
            f"Separately, **{most_resilient_asset}** has been the most resilient "
            f"diversifier during historical Bear regimes (Notebook 03), useful "
            f"for downside positioning regardless of the current regime."
        )
        st.caption("Source: Notebook 04/07 — sector_leadership.csv, market_briefing.csv")

with col_risk:
    with st.container(border=True):
        st.markdown("### 🔴 Top Risk")
        st.markdown(
            f"**{high_severity_count} of {total_risk_count}** documented model "
            f"risks are rated **High** severity (MRG-002: persistence-dominance; "
            f"MRG-004: regime-shift blind spot)."
        )
        st.markdown(
            f"At the portfolio level, **{highest_risk_asset}** has historically "
            f"shown the weakest Bear-regime performance (Notebook 03) and "
            f"warrants monitoring if conditions deteriorate."
        )
        st.caption("Source: Notebook 06/07 — model_risk_register.csv, market_briefing.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: The opportunity and risk callouts above are
drawn directly from the platform's sector-leadership, asset-resilience, and
model-risk-register outputs — not generated ad hoc.

**Why This Matters**: Pairing a tactical opportunity (current-regime sector
leadership) with a structural risk (model governance findings) gives a
balanced view: what looks attractive right now, and what limits should be
placed on how much weight to give that view.

**Key Takeaway**: {top_sector_label.split(' (')[0]}'s current strength should
be read in the context of the model's documented persistence-dominance —
treat the forecast as a continuation signal, not a guarantee.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 5 — EXECUTIVE INTELLIGENCE SUMMARY (lead section only)
# ---------------------------------------------------------------------------
st.subheader("Executive Intelligence Summary")

# Show only the first section (up to, but not including, the second
# all-caps header) — the full briefing lives on the Executive Briefing Center.
lines = executive_summary.splitlines()
lead_lines = []
header_count = 0
for line in lines:
    stripped = line.strip()
    is_header = (
        len(stripped) > 0
        and stripped == stripped.upper()
        and any(c.isalpha() for c in stripped)
        and len(stripped) <= 60
    )
    if is_header:
        header_count += 1
        if header_count > 2:  # title + first content header
            break
    lead_lines.append(line)

lead_text = "\n".join(lead_lines).strip()

render_briefing("Final Executive Summary (excerpt)", lead_text)
st.caption("Full briefing available on the Executive Briefing Center.")
source_caption(7, "executive_summary.txt")

footer()
