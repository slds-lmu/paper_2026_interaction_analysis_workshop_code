"""
This module defines functions to visualize simulation results.
"""

from typing import Literal, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from interaction_effects.plotting import set_style


def get_boxplot_style():
    """
    Set the style of the boxplot.

    Returns
    -------
    Dict
        Dictionary containing the style of the boxplot.
    """
    style = {
        "boxprops": {"edgecolor": "black"},
        "whiskerprops": {"color": "black"},
        "capprops": {"color": "black"},
        "medianprops": {"color": "black", "linewidth": 1.5},
        "flierprops": {
            "marker": "o",
            "markeredgecolor": "black",
            "markersize": 1,
            "linestyle": "none",
        },
        "palette": "Dark2",
    }

    return style


def boxplot_model_results(
    metric: Literal["MSE", "MAE", "R2"],
    df: pd.DataFrame,
    ylim: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    """
    Create a boxplot of the model evaluation results.

    Parameters
    ----------
    metric : Literal["MSE", "MAE", "R2"]
        The metric to plot.
    df : pd.DataFrame
        The dataframe containing the model evaluation results.
    ylim : Optional[Tuple[float, float]], optional
        The y-axis limits, by default None.

    Returns
    -------
    plt.Figure
        The figure object containing the generated plot.
    """
    set_style()
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=300, sharey=True)
    fig.suptitle("Model evaluation", fontsize=16, fontweight="bold")
    ax[0].set_title(f"{metric} on train set")
    sns.boxplot(
        x="model",
        y=f"{metric}_train",
        hue="model",
        data=df,
        ax=ax[0],
        **get_boxplot_style(),
    )
    ax[0].set_ylabel(metric)
    ax[0].set_xlabel("Model")
    plt.setp(ax[0].get_xticklabels(), rotation=45, ha="right")
    ax[0].grid(axis="y", alpha=0.5)
    if ylim is not None:
        ax[0].set_ylim(ylim)
    sns.boxplot(
        x="model",
        y=f"{metric}_test",
        hue="model",
        data=df,
        ax=ax[1],
        **get_boxplot_style(),
    )
    sns.despine()
    ax[1].set_title(f"{metric} on test set")
    ax[1].set_xlabel("Model")
    plt.setp(ax[1].get_xticklabels(), rotation=45, ha="right")
    ax[1].grid(axis="y", alpha=0.5)

    fig.tight_layout()

    return fig


def boxplot_iq_results(
    raw_data: pd.DataFrame,
    y_lim1: Optional[Tuple[float, float]] = None,
    y_lim2: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, plt.Figure]:
    """
    Create boxplots for interaction quantification results.

    Parameters
    ----------
    raw_data : pd.DataFrame
        DataFrame containing the interaction quantification results.
    y_lim1 : Optional[Tuple[float, float]], optional
        Y-axis limits for the first set of metrics, by default None.
    y_lim2 : Optional[Tuple[float, float]], optional
        Y-axis limits for the second set of metrics, by default None.

    Returns
    -------
    Tuple[plt.Figure, plt.Figure]
        A tuple containing two matplotlib Figure objects, one for each set of metrics.
    """
    set_style()
    raw_data = raw_data.copy()
    raw_data = raw_data.rename(
        columns={
            "h-statistic.pdp": "H-statistic (PD)",
            "h-statistic.ale": "H-statistic (ALE)",
            "our-iq.int-pd.variance-proportion": "Ours "
            "($\\widehat{IQ}_{\\text{rel},g_{jl}}$)",
            "repid-iq.pdp": "REPID (PD)",
            "repid-iq.ale": "REPID (ALE)",
            "our-iq.fv.variance-proportion": "Ours "
            "($\\widehat{IQ}_{h_{g_{jl}}}$)",
        }
    )
    df_long = raw_data.drop(columns={"repetition"}).melt(
        id_vars=["model", "interacting_feature.name"],
        var_name="metric",
        value_name="value",
    )

    df1 = df_long[
        df_long["metric"].isin(
            [
                "H-statistic (PD)",
                "H-statistic (ALE)",
                "Ours ($\\widehat{IQ}_{\\text{rel},g_{jl}}$)",
            ]
        )
    ]

    style = get_boxplot_style()

    g1 = sns.FacetGrid(
        df1.sort_values(by=["model", "interacting_feature.name"]),
        col="model",
        col_wrap=3,
        sharey=True,
        sharex=False,
        ylim=y_lim1,
    )
    g1.map_dataframe(
        sns.boxplot,
        x="interacting_feature.name",
        y="value",
        hue="metric",
        **style,
    )
    g1.set_xticklabels(
        [f"${label._text}$" for label in g1.axes[-1].get_xticklabels()],
    )

    df2 = df_long[
        df_long["metric"].isin(
            [
                "REPID (PD)",
                "REPID (ALE)",
                "Ours ($\\widehat{IQ}_{h_{g_{jl}}}$)",
            ]
        )
    ]

    style["palette"] = sns.color_palette("Dark2")[3:6]

    g2 = sns.FacetGrid(
        df2.sort_values(by=["model", "interacting_feature.name"]),
        col="model",
        col_wrap=3,
        sharey=True,
        sharex=False,
        ylim=y_lim2,
    )

    g2.map_dataframe(
        sns.boxplot,
        x="interacting_feature.name",
        y="value",
        hue="metric",
        **style,
    )

    g2.set_xticklabels(
        [f"${label._text}$" for label in g2.axes[-1].get_xticklabels()],
    )

    g1.figure.set_size_inches(12, 8), g2.figure.set_size_inches(12, 8)
    g1.figure.set_dpi(300), g2.figure.set_dpi(300)
    g1.add_legend(title="Metric", loc="lower right", bbox_to_anchor=(0.8, 0.25))
    g2.add_legend(title="Metric", loc="lower right", bbox_to_anchor=(0.8, 0.25))
    g1.map(plt.grid, axis="y", alpha=0.5, color="#b0b0b0")
    g2.map(plt.grid, axis="y", alpha=0.5, color="#b0b0b0")
    g1.set_axis_labels("Interacting Feature", "")
    g2.set_axis_labels("Interacting Feature", "")

    return g1.figure, g2.figure


def boxplot_significance_results(
    raw_data: pd.DataFrame,
    alpha_level: float = 0.05,
    y_lim: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    """
    Create boxplots for interaction significance results.

    Parameters
    ----------
    raw_data : pd.DataFrame
        DataFrame containing the interaction significance results.
    alpha_level : float, optional
        Significance level to draw a horizontal line at, by default 0.05.
    y_lim : Optional[Tuple[float, float]], optional
        Y-axis limits for the boxplot, by default None.

    Returns
    -------
    plt.Figure
        A matplotlib Figure object containing the boxplots.
    """
    set_style()
    style = get_boxplot_style()
    style.pop("palette")

    g = sns.FacetGrid(
        raw_data.sort_values(by=["model", "interacting_feature.name"]),
        col="model",
        col_wrap=3,
        sharey=True,
        sharex=False,
        ylim=y_lim,
    )
    g.map_dataframe(
        sns.boxplot,
        x="interacting_feature.name",
        y="p_value",
        **style,
    )
    g.map(
        plt.axhline,
        y=alpha_level,
        color=sns.color_palette("Dark2")[3],
        linestyle="--",
        linewidth=0.5,
        label=f"Significance Level ($\\alpha={alpha_level}$)",
    )
    g.set_xticklabels(
        [f"${label._text}$" for label in g.axes[-1].get_xticklabels()],
    )

    g.figure.set_size_inches(12, 8)
    g.figure.set_dpi(300)
    g.set_axis_labels("Interacting Feature", "approx. p-value")
    g.add_legend(loc="lower right", bbox_to_anchor=(0.775, 0.25))
    g.map(plt.grid, axis="y", alpha=0.5, color="#b0b0b0")

    return g.figure


def boxplot_categorization_results(
    raw_data: pd.DataFrame,
    threshold: float = None,
) -> Tuple[plt.Figure, plt.Figure]:
    """
    Create boxplots for interaction categorization results.

    Parameters
    ----------
    raw_data : pd.DataFrame
        DataFrame containing the interaction categorization results.
    threshold : float, optional
        Threshold value to draw a horizontal line at, by default None.

    Returns
    -------
    Tuple[plt.Figure, plt.Figure]
        A tuple containing two matplotlib Figure objects, one for each set of metrics.
    """
    set_style()
    style = get_boxplot_style()
    style.pop("palette")

    g1 = sns.FacetGrid(
        raw_data.sort_values(by=["model", "interacting_feature.name"]),
        col="model",
        col_wrap=3,
        sharey=True,
        sharex=True,
    )
    g1.map_dataframe(
        sns.boxplot,
        x="interacting_feature.name",
        y="linear_interaction.confidence",
        **style,
    )
    for ax in g1.axes.flat:
        ax.tick_params(labelbottom=True)
    g1.set_xticklabels(
        [f"${label._text}$" for label in g1.axes[-1].get_xticklabels()],
    )

    g2 = sns.FacetGrid(
        raw_data.sort_values(by=["model", "interacting_feature.name"]),
        col="model",
        col_wrap=3,
        sharey=True,
    )
    g2.map_dataframe(
        sns.boxplot,
        x="interacting_feature.name",
        y="product_separability.confidence",
        **style,
    )
    for ax in g2.axes.flat:
        ax.tick_params(labelbottom=True)
    g2.set_xticklabels(
        [f"${label._text}$" for label in g2.axes[-1].get_xticklabels()],
    )

    if threshold is not None:
        g1.map(
            plt.axhline,
            y=threshold,
            color=sns.color_palette("Dark2")[1],
            linestyle="--",
            linewidth=0.5,
            label=f"Threshold ({threshold})",
        )
        g2.map(
            plt.axhline,
            y=threshold,
            color=sns.color_palette("Dark2")[1],
            linestyle="--",
            linewidth=0.5,
            label=f"Threshold ({threshold})",
        )

    g1.figure.set_size_inches(12, 8), g2.figure.set_size_inches(12, 8)
    g1.figure.set_dpi(300), g2.figure.set_dpi(300)
    g1.set_axis_labels("Interacting Feature", "$R^2_{\\text{lin}}$"),
    g2.set_axis_labels("Interacting Feature", "$R^2_{\\text{prod}}$")
    g1.map(plt.grid, axis="y", alpha=0.5, color="#b0b0b0")
    g2.map(plt.grid, axis="y", alpha=0.5, color="#b0b0b0")

    return g1.figure, g2.figure
