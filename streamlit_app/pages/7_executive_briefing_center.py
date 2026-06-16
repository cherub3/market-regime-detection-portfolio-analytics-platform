"""
Executive Briefing Center.

Audience-specific intelligence briefings: executive, portfolio manager, and
research analyst briefings, with KPI summary, briefing highlights, and a
decision-support summary. Data loaded exclusively via
utils.data_loader.load_all_data().
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.briefing_panel import render_briefing
from components.kpi_card import render_kpi_card
from components.layout import footer, page_header, section_divider, source_caption
from components.regime_badge import render_regime_badge
from components.risk_badge import render_severity_badge
from utils.data_loader import load_all_data
from utils.validation import summarize_health, validate_all

st.set_page_config(page_title="Executive Briefing Center", layout="wide")

# ---------------------------------------------------------------------------
# DATA LOADING & VALIDATION (Phase A utilities only)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

REQUIRED = [
    "market_briefing",
    "executive_summary",
    "portfolio_manager_briefing",
    "research_analyst_briefing",
]
missing_required = [name for name in REQUIRED if health.get(name) != "ok"]

page_header("Executive Briefing Center", "Audience-Specific Intelligence Briefings")

if missing_required:
    st.error(
        "The Executive Briefing Center requires the following file(s), which "
        f"are missing or invalid: {', '.join(missing_required)}. "
        "Re-run the corresponding notebook(s) to populate `outputs/`."
    )
    st.stop()

market_briefing = data["market_briefing"]
executive_summary = data["executive_summary"]
portfolio_manager_briefing = data["portfolio_manager_briefing"]
research_analyst_briefing = data["research_analyst_briefing"]


def _metric(name: str) -> str:
    return str(market_briefing.loc[name, "Value"])


def _extract_section(text: str, header: str) -> str:
    """
    Extract the body of an ALL-CAPS section (as rendered by render_briefing's
    header detection) up to the next ALL-CAPS header line or end of text.
    """
    lines = text.splitlines()
    collecting = False
    body = []
    for line in lines:
        stripped = line.strip()
        is_header = (
            len(stripped) > 0
            and stripped == stripped.upper()
            and re.search(r"[A-Z]", stripped)
            and len(stripped) <= 60
            and not stripped.startswith(("-", "*", "1.", "2.", "3."))
        )
        if is_header:
            if stripped == header:
                collecting = True
                continue
            elif collecting:
                break
        elif collecting and stripped:
            body.append(stripped)
    return " ".join(body)


# ---------------------------------------------------------------------------
# ROW 1 — KPI SUMMARY (market_briefing.csv)
# ---------------------------------------------------------------------------
current_regime = _metric("Current Regime")
forecast_regime = _metric("Forecast Next-Day Regime")
forecast_confidence = _metric("Forecast Confidence")
transition_risk = _metric("Transition Risk (model-implied)")
high_severity_note = _metric("Highest-Severity Open Risks")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    with st.container(border=True):
        st.markdown("**Current Regime**")
        render_regime_badge(current_regime)

with col2:
    with st.container(border=True):
        st.markdown("**Forecast Regime**")
        render_regime_badge(forecast_regime)

with col3:
    render_kpi_card(
        label="Forecast Confidence",
        value=forecast_confidence,
        help_text="Model-assigned probability for the forecast regime.",
    )

with col4:
    render_kpi_card(
        label="Transition Risk",
        value=transition_risk,
        help_text="Model-implied probability of a regime change tomorrow.",
    )

with col5:
    with st.container(border=True):
        st.markdown("**Governance Status**")
        render_severity_badge("High")
        st.caption(high_severity_note)

source_caption(7, "market_briefing.csv")

section_divider()

# ---------------------------------------------------------------------------
# ROW 2 & 3 — AUDIENCE SELECTOR + BRIEFING PANEL
# ---------------------------------------------------------------------------
st.subheader("Audience-Specific Briefings")

tab_exec, tab_pm, tab_analyst = st.tabs(
    ["Executive Leadership", "Portfolio Manager", "Research Analyst"]
)

with tab_exec:
    render_briefing(
        "Executive Summary",
        executive_summary,
        download_filename="executive_summary.txt",
    )

with tab_pm:
    render_briefing(
        "Portfolio Manager Briefing",
        portfolio_manager_briefing,
        download_filename="portfolio_manager_briefing.txt",
    )

with tab_analyst:
    render_briefing(
        "Research Analyst Briefing",
        research_analyst_briefing,
        download_filename="research_analyst_briefing.txt",
    )

source_caption(7, "executive_summary.txt / portfolio_manager_briefing.txt / research_analyst_briefing.txt")

section_divider()

# ---------------------------------------------------------------------------
# ROW 4 — BRIEFING HIGHLIGHTS (extracted from executive_summary.txt)
# ---------------------------------------------------------------------------
st.subheader("Briefing Highlights")

current_state = _extract_section(executive_summary, "CURRENT MARKET STATE")
forecast_outlook = _extract_section(executive_summary, "FORECAST OUTLOOK")
key_opportunities = _extract_section(executive_summary, "KEY OPPORTUNITIES")
key_risks = _extract_section(executive_summary, "KEY RISKS")
governance_note = _extract_section(executive_summary, "GOVERNANCE CONSIDERATIONS")

h1, h2 = st.columns(2)
with h1:
    with st.container(border=True):
        st.markdown("**Current State**")
        st.markdown(current_state)
    with st.container(border=True):
        st.markdown("**Forecast**")
        st.markdown(forecast_outlook)

with h2:
    with st.container(border=True):
        st.markdown("**Key Opportunity**")
        st.markdown(key_opportunities)
    with st.container(border=True):
        st.markdown("**Key Risk**")
        st.markdown(key_risks)

with st.container(border=True):
    st.markdown("**Governance Note**")
    st.markdown(governance_note)

source_caption(7, "executive_summary.txt")

with st.expander("Business Interpretation"):
    st.markdown(
        """
**Communication**: These five highlights are extracted directly from the
Executive Summary's own section headers — no figures are recalculated or
re-derived here.

**Decision Support**: Use this panel as a one-screen "read before the
meeting" digest. Each box maps to a section of the full briefing if more
detail is needed.

**Business Implication**: If only one section of this page is read, it
should be this one — it condenses the current state, forecast, opportunity,
risk, and governance posture into five short paragraphs.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 5 — DECISION SUPPORT SUMMARY
# ---------------------------------------------------------------------------
st.subheader("Decision Support Summary")

with st.container(border=True):
    st.markdown(f"### {render_regime_badge(current_regime, render=False)}", unsafe_allow_html=True)
    st.markdown(
        f"""
**For Executive Leadership**: The platform reports a **{current_regime}**
regime with a **{forecast_confidence}** confidence continuation forecast and
**{transition_risk}** transition risk. No regime-driven action is indicated
today. The two High-severity governance items (model persistence-dominance
and regime-shift blind spot) are documented, mitigated, and should be
reviewed at the next model retraining cycle — they are not blocking
concerns.

**For Portfolio Managers**: No regime-driven rebalancing is indicated under
current conditions. Maintain awareness of **IWM** and the **Energy** sector
as the largest sources of regime-conditional drawdown risk, and continue to
treat **GLD** as the primary Bear-regime diversifier. Size any
regime-contingent hedges off the transition matrix and current regime
duration — not off today's forecast confidence alone.

**For Research Analysts**: The open research priority is identifying
non-persistence indicators that improve on the model at regime-transition
points — the model's only demonstrated weak spot (2.3% test-set error rate,
concentrated at transitions). A secondary question is whether Technology's
Bear-regime resilience generalizes beyond this sample's two Bear episodes.

**Bottom line**: Conditions are stable and well-understood. The platform's
value today is in monitoring (regime duration, forecast confidence trend,
IWM/Energy exposure) and governance (scheduled retraining), not in triggering
new portfolio action.
"""
    )

source_caption(7, "market_briefing.csv / executive_summary.txt / portfolio_manager_briefing.txt / research_analyst_briefing.txt")

footer()
