"""
About.

Project overview, business problem, data sources, analytics pipeline,
technology stack, key findings, governance, repository structure, and future
improvements. Static reference page — no data loading required, but health
indicators are shown for consistency with other pages.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.layout import footer, page_header, section_divider, source_caption
from utils.data_loader import load_all_data
from utils.validation import summarize_health, validate_all

st.set_page_config(page_title="About", layout="wide")

# ---------------------------------------------------------------------------
# DATA LOADING & VALIDATION (Phase A utilities only — for health indicator consistency)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

page_header("About", "Project Overview, Methodology & Technology")

# ---------------------------------------------------------------------------
# 1. PROJECT OVERVIEW
# ---------------------------------------------------------------------------
st.subheader("1. Project Overview")
st.markdown(
    """
The **Market Regime Detection & Portfolio Analytics Platform** is an
end-to-end analytics application that classifies historical and current
market conditions into **Bull / Neutral / Bear regimes**, analyzes how
portfolios, asset classes, and sectors behave within each regime, forecasts
the next-day regime, and explains *why* the forecasting model makes the
decisions it does — including a documented model risk register.

The platform spans seven Jupyter notebooks (data engineering through
executive decision support) and this seven-page Streamlit application, which
turns the notebooks' outputs into an interactive, audience-aware decision
support tool.
"""
)

section_divider()

# ---------------------------------------------------------------------------
# 2. BUSINESS PROBLEM
# ---------------------------------------------------------------------------
st.subheader("2. Business Problem")
st.markdown(
    """
Markets do not behave uniformly — the same asset, sector, or portfolio
allocation can perform very differently depending on whether conditions are
trending up (Bull), range-bound (Neutral), or in a sustained drawdown (Bear).
Most retail and many institutional dashboards report point-in-time metrics
without this context.

This platform addresses three practical questions:

1. **What regime are we in, and how confident is that classification?**
2. **How should portfolio and sector exposure differ by regime**, based on
   historical data rather than heuristics?
3. **Can the next regime be forecast — and if a model is built to do so, can
   its reasoning, limitations, and risks be explained to non-technical
   stakeholders** (portfolio managers, risk committees, executives)?
"""
)

section_divider()

# ---------------------------------------------------------------------------
# 3. DATA SOURCES
# ---------------------------------------------------------------------------
st.subheader("3. Data Sources")
st.markdown(
    """
- **Market price data**: daily OHLC/returns for SPY, QQQ, IWM, GLD, TLT, and
  sector ETFs, sourced and assembled in Notebook 01.
- **Macroeconomic indicators**: Fed Funds rate, 10-year and 2-year Treasury
  yields (and the resulting yield curve slope), unemployment rate, and CPI
  year-over-year inflation.
- **Volatility**: VIX index level, plus rolling realized volatility and
  drawdown measures computed from price data.
- **Derived analytics outputs**: all `outputs/*.csv` and `outputs/*.txt`
  files produced by Notebooks 01–07 (regime labels, transition matrices,
  portfolio/sector performance, forecasts, SHAP values, risk register, and
  audience-specific briefings) — these are the **only** files this
  application reads, via `load_all_data()`.
"""
)

section_divider()

# ---------------------------------------------------------------------------
# 4. ANALYTICS PIPELINE
# ---------------------------------------------------------------------------
st.subheader("4. Analytics Pipeline")
st.markdown(
    """
The platform is built on a strictly sequential notebook pipeline, where each
notebook consumes the outputs of the previous one:
"""
)

pipeline_steps = [
    ("Notebook 01", "Data Foundation & Market Overview", "Ingest price, macro, and volatility data; build the unified daily dataset."),
    ("Notebook 02", "Market Regime Detection Engine", "Fit a Hidden Markov Model to classify each day into Bull / Neutral / Bear; build the transition matrix."),
    ("Notebook 03", "Regime-Aware Portfolio Analytics", "Compute portfolio and per-asset performance, risk, and diversification metrics conditional on regime."),
    ("Notebook 04", "Sector Rotation Intelligence Engine", "Rank sector leadership, resilience, and regime sensitivity across regimes."),
    ("Notebook 05", "Market Regime Prediction Engine", "Train and compare forecasting models (Naive Persistence, Logistic Regression, XGBoost) for next-day regime."),
    ("Notebook 06", "Model Explainability & Governance", "Compute SHAP-based feature importance and build the model risk register."),
    ("Notebook 07", "Executive Intelligence & Decision Support", "Synthesize all prior notebooks into audience-specific briefings and the consolidated market briefing."),
    ("Streamlit Platform", "Interactive Application", "Render every notebook's outputs as KPIs, charts, and narratives across 8 pages."),
]

for i, (nb, title, desc) in enumerate(pipeline_steps):
    with st.container(border=True):
        st.markdown(f"**{nb} — {title}**")
        st.caption(desc)
    if i < len(pipeline_steps) - 1:
        st.markdown(
            "<div style='text-align:center; font-size:1.5rem; color:#9ca3af;'>↓</div>",
            unsafe_allow_html=True,
        )

section_divider()

# ---------------------------------------------------------------------------
# 5. TECHNOLOGY STACK
# ---------------------------------------------------------------------------
st.subheader("5. Technology Stack")

t1, t2 = st.columns(2)
with t1:
    with st.container(border=True):
        st.markdown("**Analytics & Modeling**")
        st.markdown(
            """
- Python, pandas, NumPy
- Jupyter Notebooks (analytics pipeline, Notebooks 01–07)
- `hmmlearn` (Hidden Markov Model regime detection)
- scikit-learn (Logistic Regression baseline)
- XGBoost (champion forecasting model)
- SHAP (model explainability)
"""
        )

with t2:
    with st.container(border=True):
        st.markdown("**Application Layer**")
        st.markdown(
            """
- Streamlit (multi-page application framework)
- Plotly (interactive charts)
- Custom component library: KPI cards, regime/severity badges,
  scorecards, briefing panels, layout helpers, chart builders
- `st.cache_data` for data loading; file-level validation and health
  reporting on every page
"""
        )

section_divider()

# ---------------------------------------------------------------------------
# 6. KEY FINDINGS
# ---------------------------------------------------------------------------
st.subheader("6. Key Findings")
st.markdown(
    """
- **Regimes are highly persistent.** All three regimes (Bull, Neutral, Bear)
  show next-day "stay" probabilities above 97.5% — once the market enters a
  regime, it tends to remain there for weeks to months.
- **Regime-conditional performance differs sharply.** The equal-weight
  reference portfolio's Sharpe ratio ranges from roughly **+2.1 in Bull**
  regimes to **-0.09 in Bear** regimes, with Bear-regime max drawdown around
  **-21%**.
- **The forecasting model matches a naive persistence baseline.** The
  champion model (XGBoost) achieves 97.7% accuracy / 97.1% macro F1 —
  statistically identical to Logistic Regression and to a "tomorrow = today"
  naive rule.
- **This is explained, not hidden**: SHAP analysis shows persistence-type
  features account for **~47%** of the model's total attention, confirming
  the model has *learned* the persistence structure rather than failing to
  add value.
- **Errors concentrate at regime transitions.** Roughly 2.3% of test-set
  predictions are wrong, and these errors cluster at the start of new
  regimes — the model's one demonstrated blind spot.
- **Sector findings challenge conventional heuristics.** Technology is the
  relative Bear-regime leader (not traditional defensives), Consumer Staples
  is the most cross-regime resilient sector, and GLD is the strongest
  Bear-regime portfolio diversifier.
"""
)

section_divider()

# ---------------------------------------------------------------------------
# 7. GOVERNANCE & EXPLAINABILITY
# ---------------------------------------------------------------------------
st.subheader("7. Governance & Explainability")
st.markdown(
    """
Model risk is treated as a first-class deliverable, not an afterthought:

- A **7-entry model risk register** (`model_risk_register.csv`) documents
  each known risk with severity, likelihood, mitigation, and owner. Two
  risks are rated **High**: persistence-dominance (MRG-002) and the
  regime-shift blind spot (MRG-004).
- **SHAP-based explainability** is surfaced directly in the application
  (Model Intelligence & Governance page) — both overall and per-regime
  feature importance, plus a driver-category breakdown (Persistence / Macro
  / Volatility / Other).
- **Every page that presents a finding pairs it with a "Business
  Interpretation / Why This Matters / Key Takeaway"** block, so technical
  results are never presented without their business implication.
- The **Executive Briefing Center** translates all of the above into three
  audience-specific, chart-free briefings (Executive, Portfolio Manager,
  Research Analyst), each with its own decision-support guidance.
"""
)

section_divider()

# ---------------------------------------------------------------------------
# 8. REPOSITORY STRUCTURE
# ---------------------------------------------------------------------------
st.subheader("8. Repository Structure")
st.code(
    """
Market Regime Detection & Portfolio Analytics Platform/
├── data/                     Raw and intermediate data files
├── notebooks/                01–07: analytics pipeline (HMM, portfolio,
│                              sector, forecasting, explainability, briefings)
├── outputs/                  CSV/TXT artifacts consumed by the Streamlit app
├── scripts/                  Supporting utility scripts
├── streamlit_app/
│   ├── app.py                Entry point: nav, data load, health indicator
│   ├── assets/style.css      Global styling
│   ├── components/           Reusable UI: KPI cards, badges, scorecards,
│   │                          briefing panels, layout helpers, chart builders
│   ├── pages/                1 Executive Dashboard ... 8 About
│   └── utils/                constants, data_loader, validation, formatting
├── requirements.txt
└── README.md
""",
    language="text",
)

section_divider()

# ---------------------------------------------------------------------------
# 9. FUTURE IMPROVEMENTS
# ---------------------------------------------------------------------------
st.subheader("9. Future Improvements")
st.markdown(
    """
- **Transition-focused modeling**: research non-persistence leading
  indicators that specifically target the model's weak spot — the first
  days of a new regime.
- **Live data refresh**: connect `load_all_data()` to a scheduled pipeline
  run so regime labels, forecasts, and briefings update automatically rather
  than from static notebook outputs.
- **Extended universe**: broaden sector and asset coverage beyond the
  current ETF set, and validate the Technology Bear-regime resilience
  finding across a longer sample with more Bear episodes.
- **User-configurable portfolios**: allow custom portfolio weights in
  Portfolio Analytics instead of the equal-weight reference portfolio.
- **Automated model monitoring**: operationalize the retraining and
  re-validation cadence referenced in the model risk register (MRG-006/007).
"""
)

source_caption(7, "Notebooks 01-07 (methodology) / outputs/*.csv, *.txt (data)")

footer()
