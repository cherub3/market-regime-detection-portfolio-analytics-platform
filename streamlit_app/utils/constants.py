"""
Central constants for the Market Regime Detection & Portfolio Analytics Platform.

This module contains ONLY static configuration: file registry, expected schemas,
color mappings, and app/sidebar metadata. No business logic, no I/O.
"""

# ---------------------------------------------------------------------------
# APP METADATA
# ---------------------------------------------------------------------------
APP_TITLE = "Market Regime Detection & Portfolio Analytics Platform"
APP_ICON = "📊"
APP_LAYOUT = "wide"
APP_SUBTITLE = "Regime-aware market intelligence, portfolio analytics, and forecast governance"

# ---------------------------------------------------------------------------
# SIDEBAR / NAVIGATION METADATA
# ---------------------------------------------------------------------------
# (label, page_key) — page_key maps to a placeholder/content render function.
NAV_PAGES = [
    ("Executive Dashboard", "executive_dashboard"),
    ("Market Regime Monitor", "market_regime_monitor"),
    ("Portfolio Analytics", "portfolio_analytics"),
    ("Sector Intelligence", "sector_intelligence"),
    ("Forecast Intelligence", "forecast_intelligence"),
    ("Explainability Center", "explainability_center"),
    ("Risk & Governance Center", "risk_governance_center"),
    ("Executive Briefing Center", "executive_briefing_center"),
    ("About", "about"),
]

DEFAULT_PAGE = "executive_dashboard"

# ---------------------------------------------------------------------------
# FILE REGISTRY
# ---------------------------------------------------------------------------
# name -> (filename, index_col, parse_dates, file_type)
#   index_col   : column name to use as DataFrame index, or None
#   parse_dates : True if the index column should be parsed as dates
#   file_type   : "csv" or "text"
FILES = {
    # Tier 1 — decision-critical
    "regime_labels": ("regime_labels.csv", "Date", True, "csv"),
    "regime_predictions": ("regime_predictions.csv", "Date", True, "csv"),
    "regime_transition_matrix": ("regime_transition_matrix.csv", "regime_hmm", False, "csv"),
    "market_briefing": ("market_briefing.csv", "Metric", False, "csv"),
    "executive_summary": ("executive_summary.txt", None, False, "text"),

    # Tier 2 — supporting evidence
    "portfolio_performance_by_regime": ("portfolio_performance_by_regime.csv", "Regime", False, "csv"),
    "sector_leadership": ("sector_leadership.csv", None, False, "csv"),
    "regime_model_metrics": ("regime_model_metrics.csv", "Model", False, "csv"),
    "shap_feature_importance": ("shap_feature_importance.csv", "Feature", False, "csv"),
    "regime_summary": ("regime_summary.csv", "Regime", False, "csv"),

    # Tier 3 — deep-dive / audit
    "asset_regime_behavior": ("asset_regime_behavior.csv", None, False, "csv"),
    "sector_risk_profiles": ("sector_risk_profiles.csv", "Sector", False, "csv"),
    "regime_feature_importance": ("regime_feature_importance.csv", "Feature", False, "csv"),
    "shap_summary": ("shap_summary.csv", "Date", True, "csv"),
    "model_risk_register": ("model_risk_register.csv", "Risk ID", False, "csv"),
    "regime_risk_metrics": ("regime_risk_metrics.csv", None, False, "csv"),
    "sector_regime_performance": ("sector_regime_performance.csv", None, False, "csv"),

    # Tier 4 — reference
    "market_snapshot": ("market_snapshot.csv", "Ticker", False, "csv"),
    "asset_summary": ("asset_summary.csv", "Ticker", False, "csv"),
    "macro_snapshot": ("macro_snapshot.csv", "Date", True, "csv"),

    # Briefings (text)
    "portfolio_manager_briefing": ("portfolio_manager_briefing.txt", None, False, "text"),
    "research_analyst_briefing": ("research_analyst_briefing.txt", None, False, "text"),
}

# Tiers used by the validation / health framework to decide failure severity.
FILE_TIERS = {
    "regime_labels": 1,
    "regime_predictions": 1,
    "regime_transition_matrix": 1,
    "market_briefing": 1,
    "executive_summary": 1,

    "portfolio_performance_by_regime": 2,
    "sector_leadership": 2,
    "regime_model_metrics": 2,
    "shap_feature_importance": 2,
    "regime_summary": 2,

    "asset_regime_behavior": 3,
    "sector_risk_profiles": 3,
    "regime_feature_importance": 3,
    "shap_summary": 3,
    "model_risk_register": 3,
    "regime_risk_metrics": 3,
    "sector_regime_performance": 3,

    "market_snapshot": 4,
    "asset_summary": 4,
    "macro_snapshot": 4,

    "portfolio_manager_briefing": 2,
    "research_analyst_briefing": 2,
}

# ---------------------------------------------------------------------------
# EXPECTED SCHEMAS
# ---------------------------------------------------------------------------
# name -> list of required columns (post index extraction, i.e. excluding the
# column used as index_col, since pandas removes it from .columns)
EXPECTED_COLUMNS = {
    "regime_labels": [
        "regime", "regime_rule_based", "spy_ret_1d", "spy_ret_63d",
        "vol_21d", "drawdown", "vix", "yield_curve_slope",
    ],
    "regime_predictions": [
        "Bear", "Neutral", "Bull", "Actual", "Predicted", "Confidence", "Model",
    ],
    "regime_transition_matrix": ["Bull", "Bear", "Neutral"],
    "market_briefing": ["Value"],
    "executive_summary": [],

    "portfolio_performance_by_regime": [
        "Annualized Return", "Cumulative Return", "Annualized Volatility",
        "Downside Volatility", "Max Drawdown", "Sharpe Ratio",
        "Sortino Ratio", "Calmar Ratio",
    ],
    "sector_leadership": [
        "Regime", "Rank", "Sector", "Ticker", "Annualized Return",
        "Sharpe Ratio", "Max Drawdown",
    ],
    "regime_model_metrics": [
        "Accuracy", "Macro F1", "Bear_F1", "Neutral_F1", "Bull_F1", "Champion",
    ],
    "shap_feature_importance": ["Bear", "Neutral", "Bull", "Overall"],
    "regime_summary": [
        "spy_ret_1d", "vol_21d", "yield_curve_slope", "spy_ret_63d",
        "drawdown", "vix", "Annualized Return (from daily mean)", "Days",
        "Number of Episodes", "Avg Duration (days)", "Median Duration (days)",
        "Shortest (days)", "Longest (days)",
    ],

    "asset_regime_behavior": [
        "Regime", "Asset", "Annualized Return", "Cumulative Return", "Win Rate",
        "Annualized Volatility", "Downside Volatility", "Max Drawdown",
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Days",
    ],
    "sector_risk_profiles": [
        "Ticker", "Consistency (Share of Regimes Positive)",
        "Avg Annualized Volatility", "Avg Max Drawdown",
        "Cross-Regime Return Std Dev", "Risk Control Score",
        "Drawdown Resistance Score", "Consistency Score",
        "Resilience Score", "Regime Sensitivity (Range)",
    ],
    "regime_feature_importance": ["Importance", "Category"],
    "shap_summary": [
        "Predicted", "spy_ret_1d", "qqq_ret_1d", "iwm_ret_1d", "spy_ret_5d",
        "spy_ret_21d", "vol_21d", "drawdown", "vix", "fedfunds", "dgs10",
        "dgs2", "yield_curve_slope", "unrate", "cpi_yoy", "regime_duration",
        "bull_share_21d", "bear_share_21d", "neutral_share_21d",
        "prev_regime_Bear", "prev_regime_Bull", "prev_regime_Neutral",
    ],
    "model_risk_register": [
        "Risk Description", "Severity", "Likelihood", "Mitigation", "Owner",
    ],
    "regime_risk_metrics": [
        "Regime", "Asset", "Annualized Volatility", "Downside Volatility", "Max Drawdown",
    ],
    "sector_regime_performance": [
        "Regime", "Sector", "Ticker", "Annualized Return", "Cumulative Return",
        "Win Rate", "Annualized Volatility", "Downside Volatility",
        "Max Drawdown", "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Days",
    ],

    "market_snapshot": ["Annualized Return", "Annualized Volatility", "Max Drawdown"],
    "asset_summary": ["Annualized Return", "Annualized Volatility", "Return/Risk Ratio", "Group", "Name"],
    "macro_snapshot": ["FEDFUNDS", "DGS10", "DGS2", "UNRATE", "CPIAUCSL", "YIELD_CURVE_SLOPE"],

    "portfolio_manager_briefing": [],
    "research_analyst_briefing": [],
}

# ---------------------------------------------------------------------------
# REGIME COLOR MAPPING (established convention across Notebooks 02-07)
# ---------------------------------------------------------------------------
REGIME_COLORS = {
    "Bull": "#2ca02c",
    "Bear": "#d62728",
    "Neutral": "#7f7f7f",
}

REGIME_CLASSES = ["Bear", "Neutral", "Bull"]

REGIME_ICONS = {
    "Bull": "🟢",
    "Bear": "🔴",
    "Neutral": "⚪",
}

# ---------------------------------------------------------------------------
# SEVERITY COLOR MAPPING (Risk & Governance Center)
# ---------------------------------------------------------------------------
SEVERITY_COLORS = {
    "High": "#d62728",
    "Medium-High": "#ff7f0e",
    "Medium": "#f0ad4e",
    "Low-Medium": "#8db600",
    "Low": "#2ca02c",
}

SEVERITY_ORDER = ["High", "Medium-High", "Medium", "Low-Medium", "Low"]

# ---------------------------------------------------------------------------
# DATA HEALTH STATUS LABELS
# ---------------------------------------------------------------------------
HEALTH_STATUS_OK = "ok"
HEALTH_STATUS_MISSING = "missing"
HEALTH_STATUS_INVALID = "invalid"

HEALTH_STATUS_ICONS = {
    HEALTH_STATUS_OK: "✅",
    HEALTH_STATUS_MISSING: "❌",
    HEALTH_STATUS_INVALID: "⚠️",
}

# Cache TTL (seconds) for all data loaders.
CACHE_TTL_SECONDS = 3600
