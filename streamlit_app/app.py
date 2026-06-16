"""
Market Regime Detection & Portfolio Analytics Platform
Home page / application entry point.

Sets global page config, injects the shared stylesheet, and renders the
platform landing page. All other pages live in pages/ and are routed
natively by Streamlit's multipage architecture.
"""

from pathlib import Path

import streamlit as st

from utils.constants import (
    APP_ICON,
    APP_LAYOUT,
    APP_SUBTITLE,
    APP_TITLE,
    FILES,
    HEALTH_STATUS_ICONS,
)
from utils.data_loader import OUTPUTS_DIR, clear_data_cache, load_all_data
from utils.validation import summarize_health, validate_all

# ---------------------------------------------------------------------------
# PAGE CONFIG  (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=APP_LAYOUT,
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# SHARED STYLESHEET
# ---------------------------------------------------------------------------
def load_css() -> None:
    css_path = Path(__file__).resolve().parent / "assets" / "style.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


load_css()


# ---------------------------------------------------------------------------
# DATA HEALTH INDICATOR (sidebar — visible on home page)
# ---------------------------------------------------------------------------
bundle = load_all_data()
health = validate_all(bundle["data"], bundle["errors"])
health_summary = summarize_health(health)

with st.sidebar:
    st.markdown(f"### {APP_ICON} {APP_TITLE}")
    st.caption(APP_SUBTITLE)
    st.markdown("---")

    overall = health_summary.get("overall", "critical")
    ok_count = health_summary.get("ok", 0)
    total_count = health_summary.get("total", 0)

    if overall == "ok":
        st.success(f"✅ Data OK ({ok_count}/{total_count} files)")
    elif overall == "degraded":
        st.warning(
            f"⚠️ Partial data — {health_summary.get('missing', 0)} missing, "
            f"{health_summary.get('invalid', 0)} invalid"
        )
    else:
        st.error("❌ Core data missing")

    with st.expander("Data health details"):
        for name in FILES:
            status = health.get(name, "missing")
            icon = HEALTH_STATUS_ICONS.get(status, "❓")
            st.markdown(f"{icon} `{name}` — {status}")

    st.markdown("---")
    if st.button("🔄 Refresh Data", width="stretch"):
        clear_data_cache()
        st.rerun()


# ---------------------------------------------------------------------------
# LANDING PAGE
# ---------------------------------------------------------------------------
st.title(f"{APP_ICON} {APP_TITLE}")
st.markdown(f'<p class="page-subtitle">{APP_SUBTITLE}</p>', unsafe_allow_html=True)
st.markdown("---")

st.markdown(
    """
Select a page from the sidebar to begin. The platform contains eight pages:
"""
)

pages = [
    ("pages/1_executive_dashboard.py",          "📊", "Executive Dashboard",            "Landing KPIs, regime status, and top-level insights for leadership."),
    ("pages/2_market_regime_monitor.py",         "📈", "Market Regime Monitor",           "Full regime history, transition matrix, duration analysis, and narrative assessment."),
    ("pages/3_portfolio_analytics.py",           "💼", "Portfolio Analytics",             "Regime-conditional portfolio and asset performance, risk analytics, and diversification insights."),
    ("pages/4_sector_intelligence.py",           "🏭", "Sector Intelligence",             "Sector leadership by regime, heatmaps, resilience vs. sensitivity scatter, and sector insight cards."),
    ("pages/5_forecast_intelligence.py",         "🔮", "Forecast Intelligence",           "Next-day regime forecast, model performance vs. persistence baseline, feature importance, and the persistence finding."),
    ("pages/6_model_intelligence_governance.py", "🧠", "Model Intelligence & Governance", "SHAP explainability, driver breakdown, transition-period analysis, model risk register, and trust assessment."),
    ("pages/7_executive_briefing_center.py",     "📋", "Executive Briefing Center",       "Audience-specific briefings (Executive, Portfolio Manager, Research Analyst) with download and decision-support summary."),
    ("pages/8_about.py",                         "ℹ️",  "About",                           "Project overview, methodology, technology stack, key findings, and repository structure."),
]

for path, icon, title, desc in pages:
    with st.container(border=True):
        col_link, col_desc = st.columns([0.35, 0.65])
        with col_link:
            st.page_link(path, label=f"{icon} {title}", width="stretch")
        with col_desc:
            st.caption(desc)
