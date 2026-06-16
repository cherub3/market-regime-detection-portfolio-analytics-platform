"""
Reusable formatting helpers for the Market Regime Detection & Portfolio
Analytics Platform. Pure functions only — no Streamlit calls, no page logic.
"""

from utils.constants import REGIME_COLORS, REGIME_ICONS, SEVERITY_COLORS


def format_percent(value, decimals: int = 1) -> str:
    """Format a fractional value (e.g. 0.0123) as a percentage string ('1.2%')."""
    if value is None:
        return "N/A"
    try:
        return f"{value * 100:.{decimals}f}%"
    except (TypeError, ValueError):
        return "N/A"


def format_number(value, decimals: int = 2) -> str:
    """Format a numeric value with a fixed number of decimals, with N/A fallback."""
    if value is None:
        return "N/A"
    try:
        return f"{value:,.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def format_currency(value, decimals: int = 0, symbol: str = "$") -> str:
    """Format a numeric value as currency, with N/A fallback."""
    if value is None:
        return "N/A"
    try:
        return f"{symbol}{value:,.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def format_duration(days, unit: str = "days") -> str:
    """Format a duration in days as a readable string, with N/A fallback."""
    if days is None:
        return "N/A"
    try:
        days_int = int(round(days))
        return f"{days_int} {unit}" if days_int != 1 else f"{days_int} day"
    except (TypeError, ValueError):
        return "N/A"


def format_regime(regime: str) -> str:
    """Format a regime label with its icon, e.g. 'Bull' -> '🟢 Bull'."""
    if regime is None:
        return "N/A"
    icon = REGIME_ICONS.get(regime, "")
    return f"{icon} {regime}".strip()


def format_severity(severity: str) -> str:
    """Format a severity label for display, e.g. 'High' -> '🔴 High'."""
    if severity is None:
        return "N/A"
    color_to_icon = {
        "#d62728": "🔴",
        "#ff7f0e": "🟠",
        "#f0ad4e": "🟡",
        "#8db600": "🟢",
        "#2ca02c": "🟢",
    }
    icon = color_to_icon.get(SEVERITY_COLORS.get(severity, ""), "")
    return f"{icon} {severity}".strip()
