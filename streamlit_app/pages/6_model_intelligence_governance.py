"""
Model Intelligence & Governance.

Combined explainability and governance page: SHAP-based feature importance
(overall and per-regime), persistence/macro/volatility driver breakdown,
transition-period analysis from shap_summary, the model risk register, and
an executive trust assessment. Data loaded exclusively via
utils.data_loader.load_all_data().
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go
import streamlit as st

from components.charts import build_shap_importance_bar
from components.kpi_card import render_kpi_card
from components.layout import footer, page_header, section_divider, source_caption
from components.risk_badge import render_severity_badge
from utils.constants import SEVERITY_ORDER
from utils.data_loader import load_all_data
from utils.formatting import format_number, format_percent
from utils.validation import summarize_health, validate_all

st.set_page_config(page_title="Model Intelligence & Governance", layout="wide")

# ---------------------------------------------------------------------------
# DATA LOADING & VALIDATION (Phase A utilities only)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

REQUIRED = ["shap_feature_importance", "shap_summary", "model_risk_register"]
missing_required = [name for name in REQUIRED if health.get(name) != "ok"]

page_header("Model Intelligence & Governance", "Explainability, Transparency & Model Risk Oversight")

if missing_required:
    st.error(
        "Model Intelligence & Governance requires the following file(s), "
        f"which are missing or invalid: {', '.join(missing_required)}. "
        "Re-run the corresponding notebook(s) to populate `outputs/`."
    )
    st.stop()

shap_feature_importance = data["shap_feature_importance"]
shap_summary = data["shap_summary"]
model_risk_register = data["model_risk_register"]

# ---------------------------------------------------------------------------
# DERIVED VALUES
# ---------------------------------------------------------------------------
overall_importance = shap_feature_importance["Overall"].sort_values(ascending=False)
top_driver = overall_importance.index[0]

PERSISTENCE_FEATURES = [
    f for f in shap_feature_importance.index
    if f.startswith("prev_regime_") or f.endswith("_share_21d")
]
total_importance = shap_feature_importance["Overall"].sum()
persistence_share = shap_feature_importance.loc[PERSISTENCE_FEATURES, "Overall"].sum() / total_importance

MACRO_FEATURES = [f for f in shap_feature_importance.index if f in
                  ["yield_curve_slope", "fedfunds", "dgs10", "dgs2", "unrate", "cpi_yoy"]]
VOL_FEATURES = [f for f in shap_feature_importance.index if f in
                ["vol_21d", "drawdown", "vix"]]
OTHER_FEATURES = [f for f in shap_feature_importance.index
                  if f not in PERSISTENCE_FEATURES + MACRO_FEATURES + VOL_FEATURES]

macro_share = shap_feature_importance.loc[MACRO_FEATURES, "Overall"].sum() / total_importance if MACRO_FEATURES else 0
vol_share = shap_feature_importance.loc[VOL_FEATURES, "Overall"].sum() / total_importance if VOL_FEATURES else 0
other_share = shap_feature_importance.loc[OTHER_FEATURES, "Overall"].sum() / total_importance if OTHER_FEATURES else 0

# Predicted regime-change rate: rows where the predicted regime differs from
# the active prev_regime_* one-hot feature. A proxy for "where the model
# predicts a transition" — these are the highest-risk predictions per MRG-004.
prev_regime_cols = ["prev_regime_Bear", "prev_regime_Neutral", "prev_regime_Bull"]
prev_regime_label = shap_summary[prev_regime_cols].idxmax(axis=1).str.replace("prev_regime_", "", regex=False)
predicted_change = shap_summary["Predicted"] != prev_regime_label
predicted_change_rate = predicted_change.mean()

high_severity_count = (model_risk_register["Severity"] == "High").sum()
total_risk_count = len(model_risk_register)
governance_status = "High" if high_severity_count > 0 else "Low"

# ---------------------------------------------------------------------------
# ROW 1 — KPI CARDS
# ---------------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    render_kpi_card(
        label="Top Driver (Overall)",
        value=top_driver,
        delta=f"{format_number(overall_importance.iloc[0], 3)}",
        help_text="Feature with the highest mean |SHAP value| across all predictions.",
    )

with col2:
    render_kpi_card(
        label="Persistence Share",
        value=format_percent(persistence_share, 1),
        status="warning",
        help_text="Share of total SHAP importance attributable to prev_regime_* and *_share_21d features.",
    )

with col3:
    render_kpi_card(
        label="Predicted Regime-Change Rate",
        value=format_percent(predicted_change_rate, 1),
        help_text=(
            "Share of predictions where the forecast regime differs from the "
            "prior regime — these are the model's transition calls, the "
            "highest-risk and historically least-reliable predictions (MRG-004)."
        ),
    )

with col4:
    with st.container(border=True):
        st.markdown("**High-Severity Risks**")
        st.markdown(f"### {high_severity_count} / {total_risk_count}")
        st.caption("Documented in model_risk_register.csv")

with col5:
    with st.container(border=True):
        st.markdown("**Governance Status**")
        render_severity_badge(governance_status)
        st.caption(f"{high_severity_count} High-severity open risk(s)")

section_divider()

# ---------------------------------------------------------------------------
# ROW 2 — SHAP IMPORTANCE (Overall / Bull / Neutral / Bear)
# ---------------------------------------------------------------------------
st.subheader("SHAP Feature Importance")

tabs = st.tabs(["Overall", "Bear", "Neutral", "Bull"])
for tab, regime_class in zip(tabs, ["Overall", "Bear", "Neutral", "Bull"]):
    with tab:
        fig = build_shap_importance_bar(shap_feature_importance, regime_class=regime_class, top_n=10)
        st.plotly_chart(fig, width="stretch")

source_caption(6, "shap_feature_importance.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: **{top_driver}** is the single most important
feature overall. Switching tabs shows that different features dominate
depending on which regime is being predicted — e.g. `prev_regime_Bull`
matters most for Bull predictions, `prev_regime_Neutral` for Neutral.

**Why This Matters**: A model that relies on different signals per regime
(rather than one global rule) is consistent with regime-specific dynamics —
but it also means each regime's forecast reliability depends on that
regime's specific persistence pattern.

**Key Takeaway**: Across all four views, persistence-type features
(`prev_regime_*`, `*_share_21d`) consistently rank at or near the top — see
Row 3 for the aggregate share.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 3 — DRIVER BREAKDOWN (Persistence / Macro / Volatility / Other)
# ---------------------------------------------------------------------------
st.subheader("Driver Category Breakdown")

categories = ["Persistence", "Macro", "Volatility / Drawdown", "Other"]
shares = [persistence_share, macro_share, vol_share, other_share]

fig_breakdown = go.Figure(data=[go.Pie(
    labels=categories,
    values=shares,
    hole=0.45,
    marker_colors=["#d62728", "#1f3864", "#ff7f0e", "#9ca3af"],
)])
fig_breakdown.update_layout(title="SHAP Attention by Driver Category", template="plotly_white")
st.plotly_chart(fig_breakdown, width="stretch")
source_caption(6, "shap_feature_importance.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: Of the model's total attention (SHAP
importance), **{format_percent(persistence_share, 1)}** goes to persistence
features, **{format_percent(macro_share, 1)}** to macro features (yield
curve, rates, inflation, unemployment), and
**{format_percent(vol_share, 1)}** to volatility/drawdown features.

**Why This Matters**: Persistence features accounting for roughly **half**
of total model attention is the platform's central explainability finding —
it directly explains why model accuracy matches the persistence baseline
(Forecast Intelligence, Row 3).

**Key Takeaway**: The model is best described as "persistence, refined by
macro and volatility context" — not an independent regime-prediction engine.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 4 — TRANSITION / ERROR ANALYSIS (from shap_summary)
# ---------------------------------------------------------------------------
st.subheader("Transition Period Analysis")

change_counts = predicted_change.value_counts()
n_change = int(change_counts.get(True, 0))
n_stable = int(change_counts.get(False, 0))

fig_transition = go.Figure(data=[go.Bar(
    x=["Predicted: Continuation", "Predicted: Regime Change"],
    y=[n_stable, n_change],
    marker_color=["#2ca02c", "#d62728"],
)])
fig_transition.update_layout(
    title="Predictions: Continuation vs. Regime Change",
    yaxis_title="Number of Days",
    template="plotly_white",
)
st.plotly_chart(fig_transition, width="stretch")
source_caption(6, "shap_summary.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: Out of {len(shap_summary)} predictions in the
SHAP sample, **{n_change}** ({format_percent(predicted_change_rate, 1)}) were
"regime change" calls (forecast differs from the prior day's regime), while
**{n_stable}** were "continuation" calls.

**Why This Matters**: Regime-change predictions are rare by construction —
and per MRG-004, the model is structurally most likely to misclassify the
first day(s) of an actual new regime, which are exactly these
highest-value, lowest-frequency predictions.

**Key Takeaway**: The platform's errors and forecasting risk concentrate
around regime transitions, not steady-state periods — this is consistent
with the persistence-dominance finding above (Row 3) and is the reason
MRG-004 is rated High severity.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 5 — MODEL RISK REGISTER
# ---------------------------------------------------------------------------
st.subheader("Model Risk Register")

severity_filter = st.multiselect(
    "Filter by severity",
    options=SEVERITY_ORDER,
    default=SEVERITY_ORDER,
)

filtered_register = model_risk_register[model_risk_register["Severity"].isin(severity_filter)]
filtered_register = filtered_register.copy()
filtered_register["_order"] = filtered_register["Severity"].apply(
    lambda s: SEVERITY_ORDER.index(s) if s in SEVERITY_ORDER else len(SEVERITY_ORDER)
)
filtered_register = filtered_register.sort_values("_order").drop(columns="_order")

for risk_id, row in filtered_register.iterrows():
    with st.container(border=True):
        col_id, col_sev, col_body = st.columns([1, 1, 6])
        with col_id:
            st.markdown(f"**{risk_id}**")
        with col_sev:
            render_severity_badge(row["Severity"])
        with col_body:
            st.markdown(row["Risk Description"])
            st.caption(f"Likelihood: {row['Likelihood']} | Owner: {row['Owner']}")
            st.caption(f"Mitigation: {row['Mitigation']}")

source_caption(6, "model_risk_register.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: {total_risk_count} risks are documented, of
which **{high_severity_count}** are rated High severity (MRG-002:
persistence-dominance; MRG-004: regime-shift blind spot).

**Why This Matters**: A formal risk register with severity, likelihood,
mitigation, and ownership is standard practice for production model
governance — every finding on this page traces to a specific, owned risk
entry.

**Key Takeaway**: No risk on this register is rated "Critical" or
unmitigated — each has an assigned owner and documented mitigation, but the
two High-severity items (MRG-002, MRG-004) should be re-reviewed at every
model retraining cycle.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 6 — TRUST ASSESSMENT
# ---------------------------------------------------------------------------
st.subheader("Trust Assessment")

with st.container(border=True):
    st.markdown(
        f"""
**Why the model works**: The champion model's top driver is **{top_driver}**,
and persistence-type features account for **{format_percent(persistence_share, 1)}**
of total SHAP attention. Given that regime transition probabilities exceed
97.5% on the diagonal (Market Regime Monitor), a model that has learned to
weight recent regime history heavily is learning the *correct* structure of
this data — not taking a shortcut.

**Where it fails**: The model's **{format_percent(predicted_change_rate, 1)}**
"regime change" predictions are its highest-risk calls — per MRG-004, these
are structurally the most likely to be wrong, precisely because they occur
at the start of new regimes where persistence-based features have not yet
adjusted.

**How risks are managed**: {total_risk_count} risks are documented in the
Model Risk Register above, with **{high_severity_count} rated High**
severity. Each has a named owner and mitigation — primarily disclosure
requirements (always pair accuracy with the persistence baseline) and
re-validation triggers (retraining cadence, regime-label versioning).

**Should forecasts be trusted?** Yes, **as a calibrated persistence-probability
indicator** — the confidence score is a meaningful signal of how stable
current conditions look. **No**, not as an independent early-warning system
for regime changes — for that, this platform's forecast should be combined
with the Market Regime Monitor's duration context and treated as one input
among several, not a standalone trigger.
"""
    )

source_caption(6, "shap_feature_importance.csv / shap_summary.csv / model_risk_register.csv")

footer()
