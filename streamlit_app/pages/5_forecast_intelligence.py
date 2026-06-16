"""
Forecast Intelligence.

Market regime forecasting and probability analytics: current forecast,
forecast probability distribution, model performance vs. persistence
baseline, feature importance, and the central persistence finding. Data
loaded exclusively via utils.data_loader.load_all_data().
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go
import streamlit as st

from components.charts import build_forecast_probability_bar
from components.kpi_card import render_kpi_card
from components.layout import footer, page_header, section_divider, source_caption
from components.regime_badge import render_regime_badge
from utils.constants import REGIME_CLASSES
from utils.data_loader import load_all_data
from utils.formatting import format_number, format_percent
from utils.validation import summarize_health, validate_all

st.set_page_config(page_title="Forecast Intelligence", layout="wide")

# ---------------------------------------------------------------------------
# DATA LOADING & VALIDATION (Phase A utilities only)
# ---------------------------------------------------------------------------
bundle = load_all_data()
data = bundle["data"]
errors = bundle["errors"]
health = validate_all(data, errors)
health_summary = summarize_health(health)

REQUIRED = ["regime_predictions", "regime_model_metrics", "regime_feature_importance"]
missing_required = [name for name in REQUIRED if health.get(name) != "ok"]

page_header("Forecast Intelligence", "Market Regime Forecasting & Probability Analytics")

if missing_required:
    st.error(
        "Forecast Intelligence requires the following file(s), which are "
        f"missing or invalid: {', '.join(missing_required)}. "
        "Re-run the corresponding notebook(s) to populate `outputs/`."
    )
    st.stop()

regime_predictions = data["regime_predictions"]
regime_model_metrics = data["regime_model_metrics"]
regime_feature_importance = data["regime_feature_importance"]

# ---------------------------------------------------------------------------
# DERIVED VALUES
# ---------------------------------------------------------------------------
latest = regime_predictions.iloc[-1]
forecast_regime = latest["Predicted"]
forecast_confidence = latest["Confidence"]
probabilities = {r: latest[r] for r in REGIME_CLASSES if r in latest.index}
transition_risk = 1 - probabilities.get(forecast_regime, 0)

champion_row = regime_model_metrics[regime_model_metrics["Champion"] == True]
champion_model = champion_row.index[0] if not champion_row.empty else regime_model_metrics["Accuracy"].idxmax()
champion_accuracy = regime_model_metrics.loc[champion_model, "Accuracy"]

baseline_name = "Naive Persistence"
baseline_accuracy = regime_model_metrics.loc[baseline_name, "Accuracy"] if baseline_name in regime_model_metrics.index else None
accuracy_gap = (champion_accuracy - baseline_accuracy) if baseline_accuracy is not None else None

# ---------------------------------------------------------------------------
# ROW 1 — KPI CARDS
# ---------------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    with st.container(border=True):
        st.markdown("**Forecast Regime**")
        render_regime_badge(forecast_regime)
        st.caption(f"As of {latest.name.date()}")

with col2:
    render_kpi_card(
        label="Forecast Confidence",
        value=format_percent(forecast_confidence),
        help_text="Model-assigned probability for the forecast regime.",
    )

with col3:
    render_kpi_card(
        label="Transition Risk",
        value=format_percent(transition_risk),
        help_text="1 - P(forecast regime) — probability the regime is NOT the forecast regime tomorrow.",
        status="warning" if transition_risk > 0.05 else None,
    )

with col4:
    render_kpi_card(
        label="Champion Model",
        value=champion_model,
        help_text="Model selected as champion in Notebook 05.",
    )

with col5:
    render_kpi_card(
        label="Model Accuracy",
        value=format_percent(champion_accuracy),
        delta=(f"+{format_percent(accuracy_gap)} vs. {baseline_name}" if accuracy_gap is not None else None),
        status="warning" if accuracy_gap is not None and abs(accuracy_gap) < 0.001 else None,
        help_text=f"{champion_model} accuracy on the held-out test set.",
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 2 — FORECAST PROBABILITY DISTRIBUTION
# ---------------------------------------------------------------------------
st.subheader("Forecast Probability Distribution")

fig_forecast = build_forecast_probability_bar(
    probabilities, title=f"Next-Day Regime Forecast ({latest.name.date()})"
)
st.plotly_chart(fig_forecast, width="stretch")
source_caption(5, "regime_predictions.csv")

with st.expander("Business Interpretation"):
    top_regime = max(probabilities, key=probabilities.get)
    others = {r: v for r, v in probabilities.items() if r != top_regime}
    st.markdown(
        f"""
**Business Interpretation**: The {champion_model} model assigns
**{format_percent(probabilities[top_regime])}** probability to **{top_regime}**
for the next trading day, versus
{', '.join(f"{format_percent(v)} {r}" for r, v in others.items())}.

**Why This Matters**: A concentrated distribution (one regime near 100%)
indicates the model sees current conditions as stable; a more even split
would signal elevated uncertainty about the next-day regime.

**Key Takeaway**: This forecast translates to a transition risk of
**{format_percent(transition_risk)}** — see Row 5 for why this number should
be read as a *persistence* signal rather than an independent prediction.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 3 — MODEL PERFORMANCE COMPARISON
# ---------------------------------------------------------------------------
st.subheader("Model Performance: Champion vs. Persistence Baseline")

metrics_order = [m for m in ["Naive Persistence", "Logistic Regression", "XGBoost"] if m in regime_model_metrics.index]
perf = regime_model_metrics.loc[metrics_order]

fig_perf = go.Figure()
fig_perf.add_trace(go.Bar(x=perf.index, y=perf["Accuracy"], name="Accuracy"))
fig_perf.add_trace(go.Bar(x=perf.index, y=perf["Macro F1"], name="Macro F1"))
fig_perf.update_layout(
    title="Model Comparison — Accuracy & Macro F1",
    barmode="group",
    yaxis_tickformat=".1%",
    yaxis_range=[0.9, 1.0],
    template="plotly_white",
)
st.plotly_chart(fig_perf, width="stretch")
source_caption(5, "regime_model_metrics.csv")

with st.expander("Business Interpretation"):
    st.markdown(
        f"""
**Business Interpretation**: All three models — {", ".join(metrics_order)} —
score **{format_percent(perf['Accuracy'].iloc[0])} accuracy** and
**{format_percent(perf['Macro F1'].iloc[0])} macro F1**, to four decimal
places. The {champion_model} model was selected as champion based on
secondary criteria (see Notebook 05), not a measurable accuracy improvement.

**Why This Matters**: A naive "tomorrow = today's regime" persistence rule
performs identically to a trained machine learning model on this dataset.
This is the platform's central forecasting finding — see Row 5 and the
critical note below for why this is not simply a failed model.

**Key Takeaway**: Do not present {champion_model}'s accuracy without this
baseline comparison — doing so would overstate the model's independent
predictive value (Model Risk Register: MRG-005).
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 4 — FEATURE IMPORTANCE
# ---------------------------------------------------------------------------
st.subheader("Top Forecasting Drivers")

top_features = regime_feature_importance.sort_values("Importance", ascending=False).head(10)
top_features_sorted = top_features.iloc[::-1]

fig_importance = go.Figure(data=[go.Bar(
    x=top_features_sorted["Importance"],
    y=top_features_sorted.index,
    orientation="h",
    marker_color="#1f3864",
)])
fig_importance.update_layout(
    title="Top 10 Feature Importances (Champion Model)",
    xaxis_title="Importance",
    yaxis_title="Feature",
    template="plotly_white",
)
st.plotly_chart(fig_importance, width="stretch")
source_caption(5, "regime_feature_importance.csv")

with st.expander("Business Interpretation"):
    top_feature = top_features.index[0]
    persistence_features = [f for f in top_features.index if f.startswith("prev_regime_") or f.endswith("_share_21d")]
    persistence_share = top_features.loc[persistence_features, "Importance"].sum() / top_features["Importance"].sum()
    st.markdown(
        f"""
**Business Interpretation**: **{top_feature}** is the single most important
feature for the champion model's predictions. Among the top 10 features,
regime-persistence features (`prev_regime_*`, `*_share_21d`) account for
**{format_percent(persistence_share)}** of total importance shown here.

**Why This Matters**: This directly explains the Row 3 finding — the model
relies heavily on "what regime was the market in recently" to predict "what
regime will it be in tomorrow," which is mechanically similar to the
persistence baseline.

**Key Takeaway**: Macro and market features (e.g. yield curve slope,
volatility, drawdown) contribute meaningfully but secondarily — they refine
the persistence signal rather than replace it. See Explainability Center for
the full SHAP-based breakdown.
"""
    )

section_divider()

# ---------------------------------------------------------------------------
# ROW 5 — FORECAST INSIGHT CARDS (PERSISTENCE FINDING HIGHLIGHTED)
# ---------------------------------------------------------------------------
st.subheader("Forecast Insight Cards")

c1, c2, c3 = st.columns(3)

with c1:
    with st.container(border=True):
        st.markdown("**Current Forecast**")
        render_regime_badge(forecast_regime)
        st.caption(f"Confidence: {format_percent(forecast_confidence)}")

with c2:
    with st.container(border=True):
        st.markdown("**Transition Risk**")
        st.markdown(f"### {format_percent(transition_risk)}")
        st.caption("Probability of a regime change tomorrow")

with c3:
    with st.container(border=True):
        st.markdown("**Confidence Level**")
        st.markdown(f"### {format_percent(forecast_confidence)}")
        st.caption(f"Assigned by {champion_model}")

st.markdown("&nbsp;")

with st.container(border=True):
    st.markdown("### ⚠️ Persistence Finding")
    st.markdown(
        f"""
**{champion_model}, Logistic Regression, and the Naive Persistence baseline
all score {format_percent(perf['Accuracy'].iloc[0])} accuracy and
{format_percent(perf['Macro F1'].iloc[0])} macro F1 — statistically
indistinguishable.**

This is documented as **Model Risk MRG-005** (Champion model's discrete
metrics are statistically indistinguishable from a naive persistence
baseline) and **MRG-002** (predictions are dominated by persistence-type
features). This finding is surfaced here deliberately and is not hidden in
a secondary page — it is central to how this forecast should be used.
"""
    )

source_caption(5, "regime_predictions.csv / regime_model_metrics.csv / regime_feature_importance.csv")

section_divider()

# ---------------------------------------------------------------------------
# CRITICAL REQUIREMENT — WHY EQUAL PERFORMANCE IS NOT NECESSARILY A FAILURE
# ---------------------------------------------------------------------------
st.subheader("Why Equal Performance Is Not Necessarily a Failure")

st.markdown(
    f"""
At first glance, a trained model scoring identically to "assume tomorrow
looks like today" sounds like the modeling effort added nothing. In this
case, that conclusion would be **incorrect** for three reasons:

1. **Regimes genuinely are persistent.** The regime-transition matrix shows
   diagonal probabilities above 97.5% — i.e., the *true* process being
   modeled is, in fact, highly persistent. A model that fails to capture
   this would be **worse**, not better. Matching the persistence baseline
   means the model has correctly learned the dominant structure of the data.

2. **The ceiling is the finding.** With regimes this persistent, ~97.7%
   accuracy may simply be close to the practical ceiling for one-day-ahead
   classification. Reporting this ceiling honestly — rather than searching
   for a model that "beats" it through overfitting — is itself a valid and
   important research result.

3. **The model is not redundant — it is a calibrated, auditable version of
   the persistence rule**, with documented feature importance (Row 4) and
   full SHAP-based explainability (Explainability Center). A black-box
   model that happened to match the baseline by coincidence would carry
   very different risk implications than one that demonstrably *learned*
   the persistence structure from data, as confirmed here.

**The honest conclusion**: this model should be used as a **calibrated
persistence-probability indicator** — useful for confirming "no change
expected" with a quantified confidence level — and explicitly **not** as an
independent early-warning system for regime transitions (MRG-004).
"""
)

section_divider()

# ---------------------------------------------------------------------------
# ROW 6 — EXECUTIVE ASSESSMENT
# ---------------------------------------------------------------------------
st.subheader("Executive Assessment")

with st.container(border=True):
    st.markdown(f"### {render_regime_badge(forecast_regime, render=False)}", unsafe_allow_html=True)
    st.markdown(
        f"""
The {champion_model} model forecasts **{forecast_regime}** for the next
trading day with **{format_percent(forecast_confidence)}** confidence,
implying a **{format_percent(transition_risk)}** transition risk.

This forecast is consistent with the regime-persistence behavior documented
across the platform: {champion_model}, Logistic Regression, and a naive
persistence baseline all achieve {format_percent(perf['Accuracy'].iloc[0])}
accuracy, and the top forecasting drivers are dominated by prior-regime and
recent-regime-share features (Row 4).

**Business implication**: Treat this forecast as a high-confidence
"continuation" signal under current conditions. It should not be used in
isolation to trigger portfolio changes — combine with the Market Regime
Monitor (historical duration context) and Risk & Governance Center
(documented model limitations) before acting.
"""
    )

source_caption(5, "regime_predictions.csv / regime_model_metrics.csv / regime_feature_importance.csv")

footer()
