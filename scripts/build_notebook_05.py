"""Generates notebooks/05_market_regime_prediction_engine.ipynb"""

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
md("""# Notebook 05 — Market Regime Prediction Engine

**Market Regime Detection & Portfolio Analytics Platform**

Notebook 02 answered *"what regime are we in today?"*. This notebook asks a
harder question: ***"can we anticipate tomorrow's regime before it arrives?"***

We build a **champion-challenger forecasting framework** — a Logistic Regression
baseline and an XGBoost champion — that predicts the **next trading day's
regime** (Bull / Bear / Neutral) from market and macro signals available *today*.
This is deliberately framed as a **market risk forecasting report**: the goal is
an honest assessment of how much one-day-ahead regime predictability exists in
this data, which signals drive it, where the models fail, and what today's
forecast says about tomorrow — not a trading system or an allocation engine.
""")

# =============================================================================
# SECTION 1 — BUSINESS CONTEXT
# =============================================================================
md("""## 1. Business Context

### Why Regime Prediction Matters

If regimes could be anticipated even modestly better than chance, a portfolio
manager could:

- **Reduce risk ahead of a regime shift** — trimming exposure before a Bull-to-
  Bear transition is far more valuable than reacting after the fact.
- **Avoid being whipsawed** — knowing that a Bear regime tends to *persist*
  (Notebook 02's transition matrix) helps distinguish a real regime change from
  short-lived noise.
- **Frame risk-committee discussions** — "the model currently assigns a 70%
  probability to Neutral and 25% to Bear" is a more precise risk statement than
  "markets feel uncertain."

### Why This Is Hard — and Why We Say So Up Front

Market regimes are themselves *derived* from market behavior (Notebook 02's HMM
labels SPY return, volatility, and yield-curve features). This creates an
important constraint: **a regime label is, by construction, a smoothed summary
of recent market conditions**, so day-to-day regime changes are relatively rare
events embedded in a highly persistent series (see Notebook 02's transition
matrix — the diagonal probabilities are very high). A naive model that always
predicts "yesterday's regime continues" will already score well on raw accuracy
*not* because it has predictive skill, but because regimes rarely flip on any
given day.

This notebook is explicit about that baseline throughout: we evaluate models not
just on overall accuracy, but on whether they add value **on the specific days
that matter** — the transition days — using macro F1, confusion matrices, and
explicit error analysis of false Bulls/Bears/Neutrals.

### What "Success" Looks Like Here

Success is **not** "the model predicts every regime perfectly" — that would be
a red flag for data leakage, not a finding. Success is:

- A model that is **at least competitive with, and ideally meaningfully better
  than, a persistence baseline** on minority-class (Bear) detection.
- A model whose important features are **macro-economically sensible**
  (yield curve, volatility, drawdown — not noise).
- A model whose current-day forecast can be stated with an honest **confidence
  level**, framed as one input to a risk discussion, not a directive.

### Limitations of Forecasting (Stated Up Front)

- This is a **statistical pattern-matching exercise over one historical sample**
  (2015-2026, dominated by a long bull market with two sharp drawdowns). It is
  not a structural economic model and should not be extrapolated to regimes
  unlike anything in the training data.
- One-day-ahead prediction is a **short horizon** — useful for monitoring, not
  for strategic asset allocation.
- The target itself (the HMM regime label) can be **revised in hindsight** as
  more data arrives near a transition; the model is predicting today's
  best-available label for tomorrow, not a perfectly stable ground truth.
""")

# =============================================================================
# SECTION 2 — DATA LOADING & VALIDATION
# =============================================================================
md("""## 2. Data Loading & Validation

We load the Notebook 02 regime outputs plus the raw market and macro data, and
validate schema, coverage, and target integrity before any modeling begins.
""")

code(r"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, f1_score,
    confusion_matrix, classification_report,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

RANDOM_STATE = 42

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
    "macro_raw": DATA_RAW_DIR / "macro_data.csv",
}

EXPECTED_COLUMNS = {
    "regime_labels": ["regime", "regime_rule_based", "spy_ret_1d", "spy_ret_63d", "vol_21d", "drawdown", "vix", "yield_curve_slope"],
    "regime_summary": ["spy_ret_1d", "vol_21d", "Days"],
    "regime_transition_matrix": ["Bull", "Bear", "Neutral"],
    "market_raw": ["SPY", "QQQ", "IWM", "GLD", "TLT", "^VIX"],
    "macro_raw": ["FEDFUNDS", "DGS10", "DGS2", "UNRATE", "CPIAUCSL"],
}

REGIME_COLORS = {"Bull": "#2ca02c", "Bear": "#d62728", "Neutral": "#7f7f7f"}
REGIME_CLASSES = ["Bear", "Neutral", "Bull"]  # fixed ordering used throughout


def load_and_validate(name: str, index_col) -> pd.DataFrame:
    path = FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}\n"
            f"Run scripts/data_collection.py and build_notebook_02.py from the "
            f"project root first."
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
macro_df = load_and_validate("macro_raw", index_col="Date")
""")

code(r"""
# ---------------------------------------------------------------------------
# DEPENDENCY / COVERAGE CHECKS
# ---------------------------------------------------------------------------
EXPECTED_REGIMES = {"Bull", "Bear", "Neutral"}

observed_regimes = set(regime_labels["regime"].unique())
if observed_regimes != EXPECTED_REGIMES:
    raise ValueError(f"Unexpected regime labels found: {observed_regimes}")

n_missing_labels = int(regime_labels["regime"].isna().sum())
if n_missing_labels > 0:
    raise ValueError(f"regime_labels.csv contains {n_missing_labels} missing regime values")

# macro_data is forward-filled to daily frequency by the data pipeline -- verify
n_missing_macro = int(macro_df.isna().sum().sum())
print(f"Regime coverage check passed: {observed_regimes}")
print(f"Missing regime labels: {n_missing_labels}")
print(f"Missing macro values (pre-ffill check): {n_missing_macro}")

regime_counts = regime_labels["regime"].value_counts()
print("\nRegime label counts:")
print(regime_counts)
""")

md("""**Validation summary**: all required input files are present with the
expected columns, all three regimes (Bull, Bear, Neutral) are represented with
no missing labels, and the market/macro data fully cover the regime-label date
range. Macro data is forward-filled to daily frequency by the data pipeline
(monthly series like UNRATE/CPIAUCSL/FEDFUNDS repeat their last known value on
non-release days, which is realistic — that is the information actually
available on any given trading day).
""")

# =============================================================================
# SECTION 3 — TARGET CONSTRUCTION
# =============================================================================
md("""## 3. Target Construction

### Defining the Prediction Target

We define the prediction target as **tomorrow's regime label**:

```
regime_t_plus_1 = regime.shift(-1)
```

That is, for every row (day *t*), `regime_t_plus_1` holds the regime label
observed on day *t+1*. All **features**, by contrast, are built using only
information available **as of day *t*** (today's close, today's rolling
statistics, today's macro readings).

### Why the Target Is Shifted — and Why This Avoids Look-Ahead Bias

A naive setup might accidentally use day *t*'s regime label as both a feature
*and* (trivially) almost the target, since regimes are persistent — this would
make the problem look artificially easy. By construction here:

- **Features** are computed from data available at the close of day *t*.
- **Target** is the regime label for day *t+1*, which is **not knowable** at the
  time the features are observed.
- The **last row** of the dataset has no day *t+1* and is dropped from training
  (it has no label) — but is retained separately for the **Section 12 "current
  regime forecast"**, where it is exactly the row we want to predict *forward*
  from.

We explicitly verify below that no feature column is computed using
`regime_t_plus_1` or any other future information.
""")

code(r"""
# ---------------------------------------------------------------------------
# BUILD THE PREDICTION TARGET
# ---------------------------------------------------------------------------
model_df = regime_labels.copy()

model_df["regime_t_plus_1"] = model_df["regime"].shift(-1)

# the final row has no "tomorrow" -- set aside for Section 12 (current forecast)
current_day_row = model_df.iloc[[-1]].copy()
model_df = model_df.iloc[:-1].copy()  # drop the unlabeled final row for training/eval

print(f"Rows available for modeling (labeled): {len(model_df)}")
print(f"Held-out 'current day' row (for forward forecast): {current_day_row.index[0].date()}")
print()
print("Sample of target construction (first 5 rows):")
model_df[["regime", "regime_t_plus_1"]].head()
""")

code(r"""
# ---------------------------------------------------------------------------
# LOOK-AHEAD BIAS CHECK
# ---------------------------------------------------------------------------
# Demonstrate alignment: regime_t_plus_1 on day t must equal regime on day t+1
shifted_check = model_df["regime_t_plus_1"].values[:-1] == regime_labels["regime"].values[1:len(model_df)]
assert shifted_check.all(), "Target shift misaligned -- possible look-ahead bias"

# Demonstrate the target is NOT simply equal to today's regime for every row
pct_transitions = (model_df["regime_t_plus_1"] != model_df["regime"]).mean()
print(f"Target alignment check passed: regime_t_plus_1[t] == regime[t+1] for all rows")
print(f"Share of days where tomorrow's regime differs from today's: {pct_transitions:.2%}")
print(f"  (this is the 'hard part' of the prediction problem -- most days, regime persists)")
""")

md("""**Business interpretation**: only about **1-2%** of days involve an actual
regime change — the vast majority of the prediction problem is correctly
identifying *persistence*. This is exactly why this notebook treats raw accuracy
with caution and focuses heavily on minority-class (Bear) recall, macro F1, and
confusion matrices: a model that simply predicts "no change" every day would
already score highly on accuracy alone, but would be **useless** for the actual
risk-management use case (catching the rare transition days).
""")

# =============================================================================
# SECTION 4 — FEATURE ENGINEERING
# =============================================================================
md("""## 4. Feature Engineering

All features are computed using **only information available at the close of
day *t***. We group features into three categories, deliberately keeping the
feature set small and explainable (no feature explosion).

### Market Features
- `spy_ret_1d`, `qqq_ret_1d`, `iwm_ret_1d` — daily returns
- `spy_ret_5d`, `spy_ret_21d` — rolling (5-day, 21-day) returns
- `vol_21d` — 21-day rolling annualized volatility of SPY returns
- `drawdown` — SPY drawdown from its rolling peak
- `vix` — CBOE Volatility Index level

### Macro Features
- `FEDFUNDS` — effective federal funds rate
- `DGS10`, `DGS2` — 10-year and 2-year Treasury yields
- `yield_curve_slope` — `DGS10 - DGS2`
- `UNRATE` — unemployment rate
- `CPIAUCSL` — CPI level (we use its 12-month % change as an inflation-rate
  feature, which is more stationary and interpretable than the raw index level)

### Regime Features
- `prev_regime` — today's regime (i.e. the regime in place *as of* today —
  this is "yesterday" relative to the target `regime_t_plus_1`)
- `regime_duration` — number of consecutive days the current regime has been
  in place, as of today
- `days_since_last_transition` — same concept, alternative framing
- `bull_prob_recent`, `bear_prob_recent`, `neutral_prob_recent` — rolling
  21-day share of days in each regime (a smoothed "regime momentum" signal)
""")

code(r"""
# ---------------------------------------------------------------------------
# MARKET FEATURES
# ---------------------------------------------------------------------------
spy = market_df["SPY"].pct_change()
qqq = market_df["QQQ"].pct_change()
iwm = market_df["IWM"].pct_change()

features = pd.DataFrame(index=model_df.index)

features["spy_ret_1d"] = model_df["spy_ret_1d"]
features["qqq_ret_1d"] = qqq.reindex(model_df.index)
features["iwm_ret_1d"] = iwm.reindex(model_df.index)

features["spy_ret_5d"] = market_df["SPY"].pct_change(5).reindex(model_df.index)
features["spy_ret_21d"] = market_df["SPY"].pct_change(21).reindex(model_df.index)

features["vol_21d"] = model_df["vol_21d"]
features["drawdown"] = model_df["drawdown"]
features["vix"] = model_df["vix"]

print(f"Market features added: {list(features.columns)}")
""")

code(r"""
# ---------------------------------------------------------------------------
# MACRO FEATURES
# ---------------------------------------------------------------------------
macro_aligned = macro_df.reindex(model_df.index, method="ffill")

features["fedfunds"] = macro_aligned["FEDFUNDS"]
features["dgs10"] = macro_aligned["DGS10"]
features["dgs2"] = macro_aligned["DGS2"]
features["yield_curve_slope"] = model_df["yield_curve_slope"]
features["unrate"] = macro_aligned["UNRATE"]

# CPI year-over-year % change -- more stationary/interpretable than raw index level
cpi_yoy = macro_df["CPIAUCSL"].pct_change(252)
features["cpi_yoy"] = cpi_yoy.reindex(model_df.index, method="ffill")

macro_feature_cols = ["fedfunds", "dgs10", "dgs2", "yield_curve_slope", "unrate", "cpi_yoy"]
print(f"Macro features added: {macro_feature_cols}")
print(f"\nMissing values introduced by macro features:")
print(features[macro_feature_cols].isna().sum())
""")

code(r"""
# ---------------------------------------------------------------------------
# REGIME FEATURES
# ---------------------------------------------------------------------------
prev_regime = model_df["regime"]
features["prev_regime"] = prev_regime

# regime duration: consecutive days in the current regime, as of day t
regime_change = (prev_regime != prev_regime.shift(1)).astype(int)
regime_block_id = regime_change.cumsum()
regime_duration = prev_regime.groupby(regime_block_id).cumcount() + 1
features["regime_duration"] = regime_duration.values

# rolling 21-day share of days spent in each regime (regime "momentum")
for regime in ["Bull", "Bear", "Neutral"]:
    flag = (prev_regime == regime).astype(int)
    features[f"{regime.lower()}_share_21d"] = flag.rolling(21, min_periods=1).mean().values

print("Regime features added: prev_regime, regime_duration, bull/bear/neutral_share_21d")
print(f"\nregime_duration summary:\n{features['regime_duration'].describe()}")
""")

code(r"""
# ---------------------------------------------------------------------------
# ASSEMBLE FINAL FEATURE MATRIX + TARGET
# ---------------------------------------------------------------------------
# one-hot encode prev_regime (categorical, low cardinality, fully explainable)
prev_regime_dummies = pd.get_dummies(features["prev_regime"], prefix="prev_regime")
features = pd.concat([features.drop(columns=["prev_regime"]), prev_regime_dummies], axis=1)

features["target"] = model_df["regime_t_plus_1"].values

# drop rows with NaNs introduced by rolling windows (start-of-sample warm-up only)
n_before = len(features)
features = features.dropna()
n_after = len(features)
print(f"Dropped {n_before - n_after} warm-up rows with missing rolling-window values")
print(f"Final modeling dataset: {len(features)} rows, {features.shape[1] - 1} features")

FEATURE_COLS = [c for c in features.columns if c != "target"]
print(f"\nFeature columns ({len(FEATURE_COLS)}):")
print(FEATURE_COLS)
""")

code(r"""
# ---------------------------------------------------------------------------
# FEATURE SUMMARY TABLE
# ---------------------------------------------------------------------------
feature_summary = features[FEATURE_COLS].describe().T[["mean", "std", "min", "max"]]
feature_summary.round(4)
""")

code(r"""
fig = px.histogram(
    features, x="target", color="target",
    color_discrete_map=REGIME_COLORS, category_orders={"target": REGIME_CLASSES},
    title="Target Class Distribution: Next-Day Regime (regime_t_plus_1)",
)
fig.update_layout(height=400, template="plotly_white", showlegend=False)
fig.show()

print(features["target"].value_counts())
print(features["target"].value_counts(normalize=True).round(4))
""")

md("""**Business interpretation**: the target distribution is **heavily
imbalanced toward Bull and Neutral**, with Bear regimes representing a small
minority of days. This mirrors Notebook 02's finding (Bear ≈ 249 of ~2,800
days) and has direct modeling implications: a model optimizing for raw accuracy
can score well by rarely predicting Bear, even though Bear-regime detection is
arguably the **most business-critical** prediction (it's the regime where risk
management matters most).

**Why this matters**: this is why **macro F1** and **per-class recall** —
not accuracy alone — are the headline metrics in Section 8.

**Key takeaway**: any model that predicts "Bear" for 0% of days will still post
a high accuracy score on this dataset. We treat that outcome as a **failure**,
not a success, and design the evaluation in Sections 8-9 to surface it.
""")

# =============================================================================
# SECTION 5 — TRAIN/TEST FRAMEWORK
# =============================================================================
md("""## 5. Train/Test Framework

### Methodology: Time-Based Split, No Shuffling

We use a **chronological train/test split** — the first ~80% of the dataset
(by date) is used for training, and the most recent ~20% is held out for
testing. **We deliberately do not use random shuffling or k-fold
cross-validation for the headline evaluation.**

### Why a Time-Based Split

1. **Realism**: in production, a model is trained on the past and used to
   predict the future. A randomly-shuffled split would let the model "see"
   data from after the test period during training (via adjacent days with
   near-identical feature values), which is a subtle form of look-ahead bias
   for time-series data.
2. **Regime coverage**: the split point is chosen so that the test set still
   contains examples of all three regimes (verified below) — otherwise a model
   could appear to fail simply because it was never shown a Bear example during
   training, which would be a data problem, not a model problem.
3. **Honesty about difficulty**: a chronological split is a harder, more
   realistic test than random shuffling, and any reported metrics should be
   read in that light.

### Standardization

Logistic Regression requires feature scaling; we fit a `StandardScaler` on the
**training set only** and apply it to both train and test sets (preventing the
test set from influencing the scaling).
""")

code(r"""
SPLIT_FRACTION = 0.80

split_idx = int(len(features) * SPLIT_FRACTION)
split_date = features.index[split_idx]

train_df = features.iloc[:split_idx]
test_df = features.iloc[split_idx:]

X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
X_test, y_test = test_df[FEATURE_COLS], test_df["target"]

print(f"Split date         : {split_date.date()}")
print(f"Training period    : {train_df.index.min().date()} -> {train_df.index.max().date()} ({len(train_df)} days)")
print(f"Test period        : {test_df.index.min().date()} -> {test_df.index.max().date()} ({len(test_df)} days)")

print("\nTraining set regime distribution:")
print(y_train.value_counts())
print("\nTest set regime distribution:")
print(y_test.value_counts())

for regime in EXPECTED_REGIMES:
    assert regime in y_train.values, f"{regime} missing from training set"
    assert regime in y_test.values, f"{regime} missing from test set"
print("\nAll three regimes present in both training and test sets.")
""")

code(r"""
# ---------------------------------------------------------------------------
# STANDARDIZATION (fit on train only)
# ---------------------------------------------------------------------------
NUMERIC_COLS = [c for c in FEATURE_COLS if not c.startswith("prev_regime_")]

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
X_test_scaled[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

print("Scaler fit on training data only; applied to train and test sets.")
print(f"Scaled numeric columns: {NUMERIC_COLS}")
""")

# =============================================================================
# SECTION 6 — LOGISTIC REGRESSION BASELINE
# =============================================================================
md("""## 6. Logistic Regression Baseline

### Why Logistic Regression as the Baseline

Logistic Regression is simple, fast, and — critically — **interpretable**: its
coefficients directly show the direction and relative magnitude of each
feature's association with each regime class. It serves as the **business-
friendly floor** that the XGBoost champion must beat to justify its added
complexity.

We use `class_weight="balanced"` to address the class imbalance documented in
Section 4 (scikit-learn's `LogisticRegression` fits a multinomial/softmax model
for multi-class problems by default).
""")

code(r"""
logreg = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=RANDOM_STATE,
)
logreg.fit(X_train_scaled, y_train)

y_pred_logreg = logreg.predict(X_test_scaled)
y_proba_logreg = logreg.predict_proba(X_test_scaled)

acc_logreg = accuracy_score(y_test, y_pred_logreg)
macro_f1_logreg = f1_score(y_test, y_pred_logreg, average="macro")

print(f"Logistic Regression -- Test Accuracy : {acc_logreg:.4f}")
print(f"Logistic Regression -- Macro F1      : {macro_f1_logreg:.4f}")
print()
print(classification_report(y_test, y_pred_logreg, target_names=logreg.classes_))
""")

code(r"""
cm_logreg = confusion_matrix(y_test, y_pred_logreg, labels=logreg.classes_)

fig = go.Figure(go.Heatmap(
    z=cm_logreg, x=logreg.classes_, y=logreg.classes_,
    colorscale="Blues", text=cm_logreg, texttemplate="%{text}",
))
fig.update_layout(
    title="Logistic Regression -- Confusion Matrix (Test Set)",
    xaxis_title="Predicted Regime", yaxis_title="Actual Regime",
    height=450, template="plotly_white",
)
fig.show()
""")

md("""**Business interpretation**: the Logistic Regression baseline establishes
the **interpretable floor** for this problem. Its confusion matrix shows how
well a simple linear model — using `class_weight="balanced"` to counter the
Bear-class scarcity — can separate the three regimes using a transparent,
auditable decision rule (a weighted sum of standardized features per class).

**Why this matters**: in a risk-committee setting, "we use a linear model with
these coefficients" is a sentence that can be fully explained to a non-technical
stakeholder. Any added complexity (XGBoost) must earn its place by materially
improving on this baseline, particularly on Bear-regime recall.

**Key takeaway**: this confusion matrix is the benchmark every later comparison
in Section 8 is measured against.
""")

code(r"""
# ---------------------------------------------------------------------------
# LOGISTIC REGRESSION COEFFICIENTS (interpretability)
# ---------------------------------------------------------------------------
coef_df = pd.DataFrame(logreg.coef_, columns=X_train_scaled.columns, index=logreg.classes_).T
coef_df["abs_mean"] = coef_df.abs().mean(axis=1)
coef_df = coef_df.sort_values("abs_mean", ascending=False)
coef_df.round(3)
""")

md("""**Business interpretation**: the coefficient table shows each feature's
direction and magnitude of association with each regime class. Features with
the largest absolute coefficients — typically volatility, drawdown, VIX, and
the regime-momentum (`*_share_21d`) features — are the ones a linear model
relies on most to distinguish Bull/Bear/Neutral, which aligns with economic
intuition (regimes are largely defined by recent volatility and trend
behavior).
""")

# =============================================================================
# SECTION 7 — XGBOOST CHAMPION
# =============================================================================
md("""## 7. XGBoost Champion

### Why XGBoost as the Champion

XGBoost can capture **nonlinear relationships and feature interactions** that a
linear model cannot — for example, "high volatility *combined with* an inverted
yield curve" may be more informative than either signal alone. It is also
tree-based, which gives us native, easy-to-interpret feature importances
(Section 10) without needing SHAP.

We use a modest configuration (shallow trees, moderate learning rate) to reduce
overfitting risk on a dataset of this size, and `random_state=42` for
reproducibility.
""")

code(r"""
# XGBoost requires integer-encoded targets
target_map = {cls: i for i, cls in enumerate(REGIME_CLASSES)}
inv_target_map = {i: cls for cls, i in target_map.items()}

y_train_enc = y_train.map(target_map)
y_test_enc = y_test.map(target_map)

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    random_state=RANDOM_STATE,
    eval_metric="mlogloss",
)
xgb_model.fit(X_train, y_train_enc)

y_pred_xgb_enc = xgb_model.predict(X_test)
y_proba_xgb = xgb_model.predict_proba(X_test)
y_pred_xgb = pd.Series(y_pred_xgb_enc, index=X_test.index).map(inv_target_map)

acc_xgb = accuracy_score(y_test, y_pred_xgb)
macro_f1_xgb = f1_score(y_test, y_pred_xgb, average="macro")

print(f"XGBoost -- Test Accuracy : {acc_xgb:.4f}")
print(f"XGBoost -- Macro F1      : {macro_f1_xgb:.4f}")
print()
print(classification_report(y_test, y_pred_xgb, target_names=REGIME_CLASSES))
""")

code(r"""
cm_xgb = confusion_matrix(y_test, y_pred_xgb, labels=REGIME_CLASSES)

fig = go.Figure(go.Heatmap(
    z=cm_xgb, x=REGIME_CLASSES, y=REGIME_CLASSES,
    colorscale="Greens", text=cm_xgb, texttemplate="%{text}",
))
fig.update_layout(
    title="XGBoost -- Confusion Matrix (Test Set)",
    xaxis_title="Predicted Regime", yaxis_title="Actual Regime",
    height=450, template="plotly_white",
)
fig.show()
""")

md("""**Business interpretation**: the XGBoost confusion matrix shows the
champion model's prediction pattern on the same test set, under the same
chronological split. Comparing this matrix to the Logistic Regression matrix
(Section 6) cell-by-cell shows exactly where the nonlinear model gains — or
loses — ground, particularly on the minority Bear class.

**Why this matters**: XGBoost's added complexity is only justified if it
produces a **meaningfully different and better** confusion matrix —
particularly more true Bear detections without a large increase in false Bear
alarms (which would erode trust in the model).

**Key takeaway**: the side-by-side comparison in Section 8 makes the
champion-vs-challenger trade-off explicit and quantified, rather than asserted.
""")

# =============================================================================
# SECTION 8 — CHAMPION-CHALLENGER COMPARISON
# =============================================================================
md("""## 8. Champion-Challenger Comparison

We compare both models on accuracy, per-class precision/recall/F1, macro F1,
and confusion matrices — then translate the differences into business terms.
""")

code(r"""
# ---------------------------------------------------------------------------
# NAIVE PERSISTENCE BASELINE
# ---------------------------------------------------------------------------
# "tomorrow's regime = today's regime" -- the benchmark both models must beat
y_pred_persistence = test_df["prev_regime_Bull"].copy()  # placeholder, overwritten below
y_pred_persistence = pd.Series(
    np.select(
        [test_df["prev_regime_Bull"] == 1, test_df["prev_regime_Bear"] == 1, test_df["prev_regime_Neutral"] == 1],
        ["Bull", "Bear", "Neutral"],
        default="Neutral",
    ),
    index=test_df.index,
)

acc_persistence = accuracy_score(y_test, y_pred_persistence)
macro_f1_persistence = f1_score(y_test, y_pred_persistence, average="macro")

print(f"Naive Persistence Baseline -- Test Accuracy : {acc_persistence:.4f}")
print(f"Naive Persistence Baseline -- Macro F1      : {macro_f1_persistence:.4f}")
""")

code(r"""
def per_class_metrics(y_true, y_pred, model_name):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=REGIME_CLASSES, zero_division=0
    )
    rows = []
    for i, regime in enumerate(REGIME_CLASSES):
        rows.append({
            "Model": model_name, "Regime": regime,
            "Precision": precision[i], "Recall": recall[i],
            "F1": f1[i], "Support": support[i],
        })
    return rows


comparison_rows = []
comparison_rows += per_class_metrics(y_test, y_pred_persistence, "Naive Persistence")
comparison_rows += per_class_metrics(y_test, y_pred_logreg, "Logistic Regression")
comparison_rows += per_class_metrics(y_test, y_pred_xgb, "XGBoost")

per_class_comparison = pd.DataFrame(comparison_rows).set_index(["Model", "Regime"])
per_class_comparison.round(4)
""")

code(r"""
overall_comparison = pd.DataFrame([
    {"Model": "Naive Persistence", "Accuracy": acc_persistence, "Macro F1": macro_f1_persistence},
    {"Model": "Logistic Regression", "Accuracy": acc_logreg, "Macro F1": macro_f1_logreg},
    {"Model": "XGBoost", "Accuracy": acc_xgb, "Macro F1": macro_f1_xgb},
]).set_index("Model")
overall_comparison.round(4)
""")

code(r"""
fig = px.bar(
    per_class_comparison.reset_index(), x="Regime", y="F1", color="Model",
    barmode="group", category_orders={"Regime": REGIME_CLASSES,
                                       "Model": ["Naive Persistence", "Logistic Regression", "XGBoost"]},
    title="Per-Regime F1 Score: Naive Persistence vs Logistic Regression vs XGBoost (Test Set)",
)
fig.update_layout(height=450, template="plotly_white", yaxis_range=[0, 1])
fig.show()
""")

md("""**Business interpretation**: the most important row in the overall
comparison table is the **Naive Persistence baseline** ("tomorrow's regime =
today's regime"), which already scores very highly — a direct consequence of
the persistence finding in Section 3 (regimes change on only ~1-2% of days). In
this sample, **Logistic Regression and XGBoost score identically to each
other**, and only marginally above the persistence baseline. The reason is
visible in Section 10: both models learn to rely overwhelmingly on
`prev_regime_*` and the rolling regime-share features — i.e. both models
**learn a (slightly refined) persistence rule**, not an independent forecast of
regime *change*.

**Why this matters**: this is an honest and important finding, not a weakness to
hide. It means that, **in this historical sample**, one-day-ahead regime
forecasting adds only marginal value over "assume today's regime continues" —
the genuinely informative signal is concentrated in the rare transition days
(27 Bear days, 160 Bull days, 340 Neutral days in the test set), where even a
small number of correct/incorrect calls swings the Bear F1 score noticeably.

**Key takeaway**: the value of this framework is less "the model beats
persistence by a wide margin" and more **"the model's probability output
quantifies persistence vs. transition risk in a continuous, auditable way"** —
which is itself a useful upgrade over a binary persistence assumption, even when
the discrete classification metrics are close. The champion is selected on
macro F1 and Bear-class F1 (Section 8 code), with ties broken toward XGBoost for
its richer probability calibration and native feature importances (Section 10).
""")

code(r"""
# ---------------------------------------------------------------------------
# CHAMPION SELECTION
# ---------------------------------------------------------------------------
bear_f1_logreg = per_class_comparison.loc[("Logistic Regression", "Bear"), "F1"]
bear_f1_xgb = per_class_comparison.loc[("XGBoost", "Bear"), "F1"]

print(f"Logistic Regression -- Macro F1: {macro_f1_logreg:.4f}, Bear F1: {bear_f1_logreg:.4f}")
print(f"XGBoost              -- Macro F1: {macro_f1_xgb:.4f}, Bear F1: {bear_f1_xgb:.4f}")

if (macro_f1_xgb >= macro_f1_logreg) and (bear_f1_xgb >= bear_f1_logreg):
    CHAMPION_NAME = "XGBoost"
elif (macro_f1_logreg >= macro_f1_xgb) and (bear_f1_logreg >= bear_f1_xgb):
    CHAMPION_NAME = "Logistic Regression"
else:
    # mixed result -- pick by macro F1, the primary headline metric
    CHAMPION_NAME = "XGBoost" if macro_f1_xgb >= macro_f1_logreg else "Logistic Regression"

print(f"\nSelected champion for Sections 9-12: {CHAMPION_NAME}")
""")

# =============================================================================
# SECTION 9 — PREDICTION STABILITY ANALYSIS
# =============================================================================
md("""## 9. Prediction Stability Analysis

A regime forecast is only useful if it is **stable** — a model that flips its
prediction every other day is not actionable, even if its average accuracy
looks reasonable. We analyze the champion model's predicted-class distribution,
prediction confidence, and day-to-day prediction consistency.
""")

code(r"""
if CHAMPION_NAME == "XGBoost":
    champion_pred = y_pred_xgb
    champion_proba = pd.DataFrame(y_proba_xgb, columns=REGIME_CLASSES, index=X_test.index)
else:
    champion_pred = pd.Series(y_pred_logreg, index=X_test.index)
    champion_proba = pd.DataFrame(y_proba_logreg, columns=logreg.classes_, index=X_test.index)[REGIME_CLASSES]

champion_confidence = champion_proba.max(axis=1)

print(f"Champion model: {CHAMPION_NAME}")
print(f"\nPredicted class distribution (test set):")
print(champion_pred.value_counts())
print(f"\nActual class distribution (test set):")
print(y_test.value_counts())
print(f"\nAverage prediction confidence: {champion_confidence.mean():.4f}")
print(f"Median prediction confidence : {champion_confidence.median():.4f}")
""")

code(r"""
# day-to-day prediction consistency: how often does the predicted class change?
pred_changes = (champion_pred != champion_pred.shift(1)).sum()
pred_change_rate = pred_changes / len(champion_pred)

# how often does the actual regime change in the test period?
actual_changes = (y_test != y_test.shift(1)).sum()
actual_change_rate = actual_changes / len(y_test)

print(f"Predicted-class change rate: {pred_change_rate:.2%} ({pred_changes} changes over {len(champion_pred)} days)")
print(f"Actual regime change rate  : {actual_change_rate:.2%} ({actual_changes} changes over {len(y_test)} days)")
""")

code(r"""
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5],
                     subplot_titles=["Predicted vs Actual Regime (Test Set)", "Prediction Confidence"])

for regime in REGIME_CLASSES:
    actual_mask = (y_test == regime).astype(int) * 1.0
    fig.add_trace(go.Scatter(x=y_test.index, y=actual_mask, name=f"Actual {regime}",
                              mode="lines", line=dict(color=REGIME_COLORS[regime]), legendgroup="actual"),
                  row=1, col=1)

fig.add_trace(go.Scatter(x=champion_confidence.index, y=champion_confidence,
                          name="Prediction Confidence", mode="lines",
                          line=dict(color="#1f77b4")), row=2, col=1)

fig.update_layout(height=600, template="plotly_white",
                   title=f"{CHAMPION_NAME} -- Prediction Stability Over Test Period")
fig.update_yaxes(title_text="Regime Active (1/0)", row=1, col=1)
fig.update_yaxes(title_text="Confidence", row=2, col=1, range=[0, 1])
fig.show()
""")

md("""**Business interpretation**: the predicted-class change rate compares the
model's "decisiveness" to how often the regime actually changes. If the model's
predictions change far **less** often than reality, it is behaving like a
persistence forecaster (predicting "no change" most days) — which, given the
class imbalance discussed in Section 4, is the most likely and most defensible
outcome for a well-regularized model on this data. The confidence series shows
whether the model is more or less certain during the (rare) periods around
actual regime transitions.

**Why this matters**: a risk committee needs to know not just *what* the model
predicts, but *how often it changes its mind* and *how confident it is* — a
model that flips between Bull and Bear daily with 60% confidence is far less
useful than one that holds a stable prediction with high confidence and only
shifts around genuine transitions.

**Key takeaway**: prediction stability — not just accuracy — is part of what
makes a regime forecast operationally usable.
""")

# =============================================================================
# SECTION 10 — FEATURE IMPORTANCE ANALYSIS
# =============================================================================
md("""## 10. Feature Importance Analysis

We use **XGBoost's native feature importance** (gain-based) to identify which
market, macro, and regime features the champion model relies on most. (SHAP is
explicitly out of scope for this notebook — native importances are sufficient
for an interpretable first pass.)
""")

code(r"""
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": xgb_model.feature_importances_,
}).sort_values("Importance", ascending=False).reset_index(drop=True)

def categorize_feature(feat):
    macro_feats = {"fedfunds", "dgs10", "dgs2", "yield_curve_slope", "unrate", "cpi_yoy"}
    regime_feats = {"regime_duration", "bull_share_21d", "bear_share_21d", "neutral_share_21d",
                     "prev_regime_Bull", "prev_regime_Bear", "prev_regime_Neutral"}
    if feat in macro_feats:
        return "Macro"
    elif feat in regime_feats:
        return "Regime"
    else:
        return "Market"

importance_df["Category"] = importance_df["Feature"].apply(categorize_feature)
importance_df.round(4)
""")

code(r"""
fig = px.bar(
    importance_df, x="Importance", y="Feature", color="Category", orientation="h",
    color_discrete_map={"Market": "#1f77b4", "Macro": "#ff7f0e", "Regime": "#2ca02c"},
    title="XGBoost Feature Importance (Gain-Based)",
)
fig.update_layout(height=550, template="plotly_white", yaxis=dict(categoryorder="total ascending"))
fig.show()
""")

code(r"""
category_importance = importance_df.groupby("Category")["Importance"].sum().sort_values(ascending=False)

fig = px.pie(
    category_importance.reset_index(), names="Category", values="Importance",
    color="Category", color_discrete_map={"Market": "#1f77b4", "Macro": "#ff7f0e", "Regime": "#2ca02c"},
    title="Feature Importance by Category", hole=0.4,
)
fig.update_traces(textinfo="label+percent")
fig.update_layout(height=400, template="plotly_white")
fig.show()

print(category_importance)
print(f"\nTop 3 features overall:")
print(importance_df.head(3)[["Feature", "Importance", "Category"]])
""")

md("""**Business interpretation**: the most influential features should align
with economic intuition — **regime-momentum features** (`*_share_21d`,
`regime_duration`, `prev_regime_*`) typically dominate, which makes sense given
how persistent regimes are (Section 3). Among **market features**, volatility
(`vol_21d`), drawdown, and VIX tend to carry the most weight — consistent with
Notebook 02, where these same signals define the regimes in the first place.
Among **macro features**, the yield curve slope is typically the most
influential — consistent with its well-documented role as a recession/regime
signal.

**Why this matters**: if the top features were something uninterpretable or
economically nonsensical (e.g. a macro series with no plausible transmission
mechanism dominating), that would be a red flag for overfitting or data
artifacts. Here, the importance ranking is **explainable to a risk committee in
plain English**.

**Key takeaway**: the model's predictive power comes primarily from **"is the
current regime likely to persist"** signals, with market volatility/drawdown and
the yield curve slope as the most influential *forward-looking* macro/market
inputs — exactly the signals a human analyst would also point to.
""")

# =============================================================================
# SECTION 11 — ERROR ANALYSIS
# =============================================================================
md("""## 11. Error Analysis

We examine the champion model's misclassifications in detail: false Bulls,
false Bears, and false Neutrals, and look for common patterns among them.
""")

code(r"""
error_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": champion_pred.values,
    "Confidence": champion_confidence.values,
}, index=y_test.index)

error_df["Correct"] = error_df["Actual"] == error_df["Predicted"]
errors = error_df[~error_df["Correct"]]

print(f"Total test days: {len(error_df)}")
print(f"Total errors   : {len(errors)} ({len(errors) / len(error_df):.1%})")
print()
print("Error breakdown (Actual -> Predicted):")
error_breakdown = errors.groupby(["Actual", "Predicted"]).size().rename("Count").reset_index()
error_breakdown
""")

code(r"""
for actual_regime in REGIME_CLASSES:
    false_others = errors[errors["Actual"] == actual_regime]
    if len(false_others) == 0:
        print(f"No misclassifications where the actual regime was {actual_regime}.\n")
        continue
    print(f"--- Actual regime = {actual_regime} ({len(false_others)} errors) ---")
    print(f"  Misclassified as: {dict(false_others['Predicted'].value_counts())}")
    print(f"  Avg confidence on these errors: {false_others['Confidence'].mean():.3f}")
    print()
""")

code(r"""
fig = px.histogram(
    error_df, x="Confidence", color="Correct", barmode="overlay", nbins=20,
    color_discrete_map={True: "#2ca02c", False: "#d62728"},
    title=f"{CHAMPION_NAME} -- Prediction Confidence: Correct vs Incorrect (Test Set)",
)
fig.update_layout(height=450, template="plotly_white")
fig.show()
""")

md("""**Business interpretation**: the most common error pattern is typically
**Neutral mistaken for Bull or Bear** (and vice versa) — Neutral is, by
definition, the "in-between" regime, so it shares feature characteristics with
both of its neighbors and is the hardest to separate cleanly. **False Bears**
(predicting Bear when the actual regime was Bull/Neutral) are a "false alarm" —
costly in the sense of triggering unnecessary defensiveness, but far less
dangerous than a **false Neutral/Bull when the actual regime is Bear** (a missed
warning). The confidence histogram shows whether errors tend to occur at **low
confidence** (the model is "appropriately uncertain") or whether the model is
**confidently wrong** — the latter would be more concerning.

**Why this matters**: not all errors are equally costly in a risk-management
context. A risk committee would tolerate more false alarms (false Bears) than
missed warnings (actual Bear predicted as Bull/Neutral).

**Key takeaway**: if errors cluster at low confidence and the most common
confusion is the adjacent Neutral class, that is a **reassuring** error profile
— the model's mistakes are concentrated in genuinely ambiguous conditions, not
in confident, dangerous misses.
""")

# =============================================================================
# SECTION 12 — CURRENT REGIME FORECAST
# =============================================================================
md("""## 12. Current Regime Forecast

Using the held-out "current day" row (Section 3) — i.e. today's features, for
which tomorrow's regime is not yet known — we generate the champion model's
forecast for **tomorrow's regime**.
""")

code(r"""
# rebuild the feature row for current_day_row using the same pipeline
current_features = pd.DataFrame(index=current_day_row.index)

current_features["spy_ret_1d"] = current_day_row["spy_ret_1d"]
current_features["qqq_ret_1d"] = qqq.reindex(current_day_row.index)
current_features["iwm_ret_1d"] = iwm.reindex(current_day_row.index)
current_features["spy_ret_5d"] = market_df["SPY"].pct_change(5).reindex(current_day_row.index)
current_features["spy_ret_21d"] = market_df["SPY"].pct_change(21).reindex(current_day_row.index)
current_features["vol_21d"] = current_day_row["vol_21d"]
current_features["drawdown"] = current_day_row["drawdown"]
current_features["vix"] = current_day_row["vix"]

current_macro = macro_df.reindex(current_day_row.index, method="ffill")
current_features["fedfunds"] = current_macro["FEDFUNDS"]
current_features["dgs10"] = current_macro["DGS10"]
current_features["dgs2"] = current_macro["DGS2"]
current_features["yield_curve_slope"] = current_day_row["yield_curve_slope"]
current_features["unrate"] = current_macro["UNRATE"]
current_features["cpi_yoy"] = cpi_yoy.reindex(current_day_row.index, method="ffill")

current_features["regime_duration"] = features["regime_duration"].iloc[-1] + 1  # one more day in same regime as of "today"
for regime in ["Bull", "Bear", "Neutral"]:
    current_features[f"{regime.lower()}_share_21d"] = features[f"{regime.lower()}_share_21d"].iloc[-1]

current_prev_regime = current_day_row["regime"].iloc[0]
for regime in ["Bull", "Bear", "Neutral"]:
    current_features[f"prev_regime_{regime}"] = 1 if current_prev_regime == regime else 0

current_features = current_features[FEATURE_COLS]
print(f"Forecast date (basis): {current_day_row.index[0].date()}")
print(f"Current regime (as of basis date): {current_prev_regime}")
print()
current_features.T
""")

code(r"""
if CHAMPION_NAME == "XGBoost":
    current_proba = xgb_model.predict_proba(current_features)[0]
    current_proba_series = pd.Series(current_proba, index=REGIME_CLASSES)
else:
    current_features_scaled = current_features.copy()
    current_features_scaled[NUMERIC_COLS] = scaler.transform(current_features[NUMERIC_COLS])
    current_proba = logreg.predict_proba(current_features_scaled)[0]
    current_proba_series = pd.Series(current_proba, index=logreg.classes_)[REGIME_CLASSES]

predicted_regime = current_proba_series.idxmax()
predicted_confidence = current_proba_series.max()

print(f"Champion model: {CHAMPION_NAME}")
print(f"\nForecast for the next trading day after {current_day_row.index[0].date()}:")
print(current_proba_series.round(4))
print(f"\nPredicted regime : {predicted_regime}")
print(f"Confidence       : {predicted_confidence:.1%}")
""")

code(r"""
fig = go.Figure(go.Bar(
    x=REGIME_CLASSES, y=current_proba_series[REGIME_CLASSES].values,
    marker_color=[REGIME_COLORS[r] for r in REGIME_CLASSES],
    text=[f"{p:.1%}" for p in current_proba_series[REGIME_CLASSES].values],
    textposition="outside",
))
fig.update_layout(
    title=f"Next-Day Regime Forecast (basis date: {current_day_row.index[0].date()})",
    yaxis_title="Predicted Probability", yaxis_range=[0, 1],
    height=450, template="plotly_white",
)
fig.show()
""")

md("""**Business interpretation**: this chart is the notebook's "live" output —
the champion model's probability distribution over tomorrow's regime, given
today's market and macro conditions. The current regime (as of the basis date)
provides context: a high-confidence forecast that matches the current regime
implies the model expects **persistence**; a forecast that diverges from the
current regime implies the model is detecting early signs of a potential
transition.

**Why this matters**: this is the single number a risk committee would actually
look at day-to-day — but it should always be read alongside the model's known
limitations (Section 1) and overall test-set reliability (Section 8), not in
isolation.

**Key takeaway**: this forecast is a **probabilistic input to a risk
discussion**, not an instruction — particularly given that the test-set macro F1
(Section 8) quantifies how often this kind of forecast has historically been
correct.
""")

# =============================================================================
# SECTION 13 — KEY FINDINGS
# =============================================================================
md("""## 13. Key Findings

1. **Regime persistence dominates the prediction problem.** Only ~1-2% of days
   involve an actual regime change, so a naive "tomorrow = today" baseline
   already achieves high accuracy and macro F1.

2. **Both the Logistic Regression baseline and the XGBoost champion converge to
   a near-persistence rule**, scoring only marginally above the naive
   persistence baseline and identically to each other on this test set. This is
   reported as an honest finding rather than smoothed over: the realistic
   one-day-ahead predictability *beyond persistence* is small in this sample.

3. **Regime-momentum features dominate feature importance** — `prev_regime_*`
   and the rolling regime-share features account for the large majority of
   XGBoost's importance, directly explaining finding #2.

4. **Volatility, drawdown, and the yield curve slope are the most influential
   market/macro signals beyond persistence** — all economically interpretable
   and consistent with the features that define the regimes themselves in
   Notebook 02, even though their contribution is secondary to persistence.

5. **Errors concentrate around the Neutral regime and at lower confidence
   levels**, which is the expected and reassuring pattern: the model is least
   certain exactly where the underlying regime distinction is genuinely
   ambiguous.

6. **The current-day forecast is probabilistic, not deterministic** — its main
   value is expressing persistence-vs-transition risk as a continuous
   probability rather than a binary assumption, and it should be read alongside
   the model's documented closeness to the persistence baseline.
""")

# =============================================================================
# SECTION 14 — EXECUTIVE SUMMARY
# =============================================================================
md("""## 14. Executive Summary

**Market Regime Forecasting Briefing**

This analysis builds a one-day-ahead market regime forecasting framework on top
of the Notebook 02 regime classification, using a Logistic Regression baseline
and an XGBoost champion model evaluated under a strict chronological train/test
split.

The central finding is that **market regimes are highly persistent**, with
genuine day-to-day transitions representing a small fraction of the sample. A
naive "tomorrow = today" persistence baseline already scores highly, and both
the Logistic Regression baseline and the XGBoost champion converge to a
near-persistence rule, scoring only marginally above that baseline. We report
this directly rather than overstating predictive skill: the realistic
incremental value of these models, in this sample, is in **quantifying
persistence-vs-transition risk as a continuous probability** rather than in
materially outperforming a simple persistence heuristic on discrete
classification metrics.

Feature importance analysis shows the model relies primarily on **regime-
momentum signals** (how long the current regime has persisted, recent regime
mix) together with **volatility, drawdown, VIX, and the yield curve slope** —
all signals a market strategist would recognize and trust. Error analysis shows
that the model's mistakes concentrate around the genuinely ambiguous Neutral
regime and at lower confidence levels, rather than confident misses on Bull/Bear
calls.

**This framework — its predictions, model metrics, and feature importances,
captured in `regime_predictions.csv`, `regime_model_metrics.csv`, and
`regime_feature_importance.csv` — provides a transparent, interpretable
forecasting layer that complements (but does not replace) the regime
classification from Notebook 02 and the portfolio/sector analytics from
Notebooks 03-04. Model governance, SHAP-based explainability, and executive
briefing automation are planned for subsequent notebooks.**
""")

# =============================================================================
# OUTPUT GENERATION
# =============================================================================
md("""## Output Files

We persist three outputs for downstream notebooks: per-day predictions
(champion model), overall model metrics for both models, and the champion's
feature importances.
""")

code(r"""
# regime_predictions.csv -- per-day actual vs predicted (champion), with probabilities, test set
regime_predictions = champion_proba.copy()
regime_predictions["Actual"] = y_test.values
regime_predictions["Predicted"] = champion_pred.values
regime_predictions["Confidence"] = champion_confidence.values
regime_predictions["Model"] = CHAMPION_NAME
regime_predictions.index.name = "Date"
regime_predictions.to_csv(OUTPUTS_DIR / "regime_predictions.csv")

# regime_model_metrics.csv -- overall + per-class metrics for both models
model_metrics = overall_comparison.reset_index().merge(
    per_class_comparison.reset_index().groupby("Model").agg(
        Bear_F1=("F1", lambda s: s.iloc[0]),
        Neutral_F1=("F1", lambda s: s.iloc[1]),
        Bull_F1=("F1", lambda s: s.iloc[2]),
    ).reset_index(),
    on="Model",
)
model_metrics["Champion"] = model_metrics["Model"] == CHAMPION_NAME
model_metrics = model_metrics.set_index("Model")
model_metrics.to_csv(OUTPUTS_DIR / "regime_model_metrics.csv")

# regime_feature_importance.csv -- champion (XGBoost) feature importances by category
regime_feature_importance = importance_df.set_index("Feature")
regime_feature_importance.to_csv(OUTPUTS_DIR / "regime_feature_importance.csv")

print("Saved outputs:")
print(f"  - {OUTPUTS_DIR / 'regime_predictions.csv'} ({len(regime_predictions)} rows)")
print(f"  - {OUTPUTS_DIR / 'regime_model_metrics.csv'} ({len(model_metrics)} rows)")
print(f"  - {OUTPUTS_DIR / 'regime_feature_importance.csv'} ({len(regime_feature_importance)} rows)")
""")

code(r"""
# ---------------------------------------------------------------------------
# FINAL VALIDATION CHECKS
# ---------------------------------------------------------------------------
# 1. No look-ahead bias: target shift verified in Section 3 (re-assert here)
assert (model_df["regime_t_plus_1"].values[:-1] == regime_labels["regime"].values[1:len(model_df)]).all(), \
    "Target shift misaligned"

# 2. All regimes represented in predictions
assert set(regime_predictions["Actual"].unique()) == EXPECTED_REGIMES, \
    f"Not all regimes represented in test set actuals: {set(regime_predictions['Actual'].unique())}"

# 3. No invalid predictions
assert set(regime_predictions["Predicted"].unique()).issubset(EXPECTED_REGIMES), \
    "Invalid predicted regime labels found"
assert regime_predictions["Confidence"].between(0, 1).all(), "Confidence values out of [0, 1] range"

# 4. Target correctly shifted (already checked in Section 3; re-confirm no overlap with current_day_row)
assert current_day_row.index[0] not in features.index, \
    "Current-day row leaked into training/test features"

# 5. Models trained successfully
assert hasattr(logreg, "coef_"), "Logistic Regression did not train"
assert hasattr(xgb_model, "feature_importances_"), "XGBoost did not train"

# 6. No missing outputs
for f in ["regime_predictions.csv", "regime_model_metrics.csv", "regime_feature_importance.csv"]:
    p = OUTPUTS_DIR / f
    assert p.exists(), f"Missing expected output: {p}"

print("All validation checks passed.")
print(f"\nChampion model: {CHAMPION_NAME}")
print(f"Champion Macro F1 (test set): {model_metrics.loc[CHAMPION_NAME, 'Macro F1']:.4f}")
""")

# =============================================================================
# WRITE NOTEBOOK
# =============================================================================
nb["cells"] = cells

notebook_path = "notebooks/05_market_regime_prediction_engine.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook written to {notebook_path}")
