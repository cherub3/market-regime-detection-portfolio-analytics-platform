"""
Reusable Plotly chart builders.

Every function takes a DataFrame (and optional parameters) and returns a
plotly.graph_objects.Figure. No Streamlit calls, no page-specific logic,
no data loading.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.constants import REGIME_CLASSES, REGIME_COLORS


def build_regime_timeline(
    regime_labels: pd.DataFrame,
    regime_col: str = "regime",
    price_return_col: str = "spy_ret_1d",
    title: str = "Regime Timeline",
) -> go.Figure:
    """
    Build a regime-colored timeline with a cumulative price line overlay.

    Parameters
    ----------
    regime_labels    : DataFrame indexed by date, with a regime column and
                        a daily-return column used to derive a price index.
    regime_col       : name of the regime label column
    price_return_col : name of the daily-return column used to build a
                        cumulative price index (price starts at 100)
    title            : chart title
    """
    df = regime_labels.copy()
    price_index = (1 + df[price_return_col].fillna(0)).cumprod() * 100

    fig = go.Figure()

    for regime in REGIME_CLASSES:
        mask = df[regime_col] == regime
        if not mask.any():
            continue
        fig.add_trace(
            go.Scatter(
                x=df.index[mask],
                y=price_index[mask],
                mode="markers",
                name=regime,
                marker=dict(color=REGIME_COLORS.get(regime, "#7f7f7f"), size=4),
                showlegend=True,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=price_index,
            mode="lines",
            name="Price Index",
            line=dict(color="rgba(31,56,100,0.3)", width=1),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price Index (base=100)",
        legend_title="Regime",
        template="plotly_white",
    )
    return fig


def build_transition_heatmap(
    transition_matrix: pd.DataFrame,
    title: str = "Regime Transition Probabilities",
) -> go.Figure:
    """
    Build a heatmap of regime transition probabilities.

    Parameters
    ----------
    transition_matrix : square DataFrame, index = "from" regime,
                         columns = "to" regime, values = probabilities.
    title              : chart title
    """
    fig = px.imshow(
        transition_matrix,
        text_auto=".2%",
        color_continuous_scale="Blues",
        labels=dict(x="To Regime", y="From Regime", color="Probability"),
        title=title,
    )
    fig.update_layout(template="plotly_white")
    return fig


def build_forecast_probability_bar(
    probabilities: dict,
    title: str = "Forecast Probability by Regime",
) -> go.Figure:
    """
    Build a bar chart of forecast probabilities for the next-day regime.

    Parameters
    ----------
    probabilities : dict mapping regime name -> probability (0-1),
                     e.g. {"Bear": 0.0019, "Neutral": 0.9822, "Bull": 0.0159}
    title          : chart title
    """
    regimes = [r for r in REGIME_CLASSES if r in probabilities]
    values = [probabilities[r] for r in regimes]
    colors = [REGIME_COLORS.get(r, "#7f7f7f") for r in regimes]

    fig = go.Figure(
        data=[
            go.Bar(
                x=regimes,
                y=values,
                marker_color=colors,
                text=[f"{v:.1%}" for v in values],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Regime",
        yaxis_title="Probability",
        yaxis_tickformat=".0%",
        template="plotly_white",
    )
    return fig


def build_shap_importance_bar(
    shap_feature_importance: pd.DataFrame,
    regime_class: str = "Overall",
    top_n: int = 10,
    title: str = None,
) -> go.Figure:
    """
    Build a horizontal bar chart of top SHAP feature importances.

    Parameters
    ----------
    shap_feature_importance : DataFrame indexed by Feature, with columns
                                including the requested regime_class.
    regime_class             : "Bear" | "Neutral" | "Bull" | "Overall"
    top_n                    : number of top features to display
    title                    : chart title (defaults to a generated title)
    """
    if title is None:
        title = f"Top SHAP Feature Importance ({regime_class})"

    series = shap_feature_importance[regime_class].sort_values(ascending=False).head(top_n)
    series = series.iloc[::-1]  # reverse for horizontal bar (largest on top)

    fig = go.Figure(
        data=[
            go.Bar(
                x=series.values,
                y=series.index,
                orientation="h",
                marker_color="#1f3864",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Mean |SHAP value|",
        yaxis_title="Feature",
        template="plotly_white",
    )
    return fig


def build_sector_heatmap(
    sector_regime_performance: pd.DataFrame,
    value_col: str = "Sharpe Ratio",
    sector_col: str = "Sector",
    regime_col: str = "Regime",
    title: str = None,
) -> go.Figure:
    """
    Build a Sector x Regime heatmap for a given performance metric.

    Parameters
    ----------
    sector_regime_performance : long-format DataFrame with sector_col,
                                  regime_col, and value_col columns.
    value_col                  : metric to display (e.g. "Sharpe Ratio")
    sector_col                 : column name for sector labels
    regime_col                 : column name for regime labels
    title                       : chart title (defaults to a generated title)
    """
    if title is None:
        title = f"Sector {value_col} by Regime"

    pivot = sector_regime_performance.pivot_table(
        index=sector_col, columns=regime_col, values=value_col, aggfunc="mean"
    )

    ordered_cols = [c for c in REGIME_CLASSES if c in pivot.columns]
    pivot = pivot[ordered_cols]

    fig = px.imshow(
        pivot,
        text_auto=".2f",
        color_continuous_scale="RdYlGn",
        labels=dict(x="Regime", y="Sector", color=value_col),
        title=title,
    )
    fig.update_layout(template="plotly_white")
    return fig
