"""
This module contains functions for plotting interaction effects.
"""

from dataclasses import dataclass
from typing import Callable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec


def set_style() -> None:
    sns.set_style("ticks")
    sns.set_palette("Dark2")


def visualize_ice(
    ice: np.ndarray, pdp: np.ndarray, grid: np.ndarray, feature: str
) -> None:
    for i in range(ice.shape[0]):
        plt.plot(grid, ice[i, :], alpha=0.5, linewidth=0.5, color="black")
    plt.plot(grid, pdp, label="Average", color="red", linewidth=2)
    plt.legend()
    plt.xlabel(feature)
    plt.show()


def plot_own_vs_groundtruth(data, x=None, y=None, **kwargs):
    """
    Custom function to plot with different styles based on the method.
    """
    ax = plt.gca()
    handles = []
    labels = []

    methods = data["method"].unique()
    if "groundtruth" in methods:
        grid_group = data[data["method"] == "groundtruth"]
        groundtruth_line = ax.plot(
            grid_group[x],
            grid_group[y],
            color=sns.color_palette("Dark2")[3],
            linestyle="--",
            linewidth=2,
        )
        handles.append(groundtruth_line[0])
        labels.append("true")
        methods = methods[methods != "groundtruth"]

    if "corrected_groundtruth" in methods:
        grid_group = data[data["method"] == "corrected_groundtruth"]
        groundtruth_line = ax.plot(
            grid_group[x],
            grid_group[y],
            color=sns.color_palette("Dark2")[1],
            alpha=0.5,
            linestyle=":",
            linewidth=2,
        )
        handles.append(groundtruth_line[0])
        labels.append("true (adap.)")
        methods = methods[methods != "corrected_groundtruth"]

    for i, method in enumerate(methods):
        grid_group = data[data["method"] == method]
        method_line = ax.plot(
            grid_group[x],
            grid_group[y],
            color=sns.color_palette("Dark2")[i],
            linestyle="-",
            linewidth=2,
        )
        handles.append(method_line[0])
        labels.append(method)

    return handles, labels


def plot_grid_lines(data, x=None, y=None, **kwargs):
    ax = plt.gca()
    handles = []
    labels = []

    unique_grids = [g for g in data["FOI.value"].unique() if g != "groundtruth"]
    grid_palette = sns.color_palette("viridis", n_colors=len(unique_grids))
    grid_colors = dict(zip(unique_grids, grid_palette))
    for grid_val in np.sort(unique_grids):
        color = grid_colors[grid_val]
        grid_group = data[data["FOI.value"] == grid_val]
        # Sort the data by feature values for better visualization
        grid_group = grid_group.sort_values(x)
        line = ax.plot(
            grid_group[x],
            grid_group[y],
            color=color,
            alpha=0.5,
            linewidth=2,
            marker="+",
        )
        handles.append(line[0])
        labels.append(f"FOI.value={grid_val:.2f}")

    grid_group = data[data["FOI.value"] == "groundtruth"]
    if not grid_group.empty:
        groundtruth_line = ax.plot(
            grid_group[x],
            grid_group[y],
            color=sns.color_palette("Dark2")[3],
            linestyle="--",
            alpha=1,
            linewidth=2,
        )
        handles.append(groundtruth_line[0])
        labels.append("groundtruth")

    return handles, labels


def plot_grid_lines_interval_labels(data, x=None, y=None, **kwargs):
    ax = plt.gca()
    handles = []
    labels = []

    unique_grids = list(data["FOI.interval"].sort_values().unique())
    grid_palette = sns.color_palette("viridis", n_colors=len(unique_grids))
    grid_colors = dict(zip(unique_grids, grid_palette))
    for grid_val in unique_grids:
        color = grid_colors[grid_val]
        grid_group = data[data["FOI.interval"] == grid_val]
        grid_group = grid_group.sort_values(x)
        line = ax.plot(
            grid_group[x],
            grid_group[y],
            color=color,
            alpha=0.5,
            linewidth=2,
            marker="+",
        )
        handles.append(line[0])
        labels.append(grid_val)

    return handles, labels


def plot_interaction_curves(
    data: pd.DataFrame,
    data_groundtruth: pd.DataFrame = None,
    fig_title: str = None,
    plot_func: Callable = sns.lineplot,
    plot_hline: bool = True,
    show_legend: bool = True,
    legend_title: str = None,
    legend_cols: int = 5,
    legend_correction: float = 0.0,
    y_label: str = "Effect",
    sharey: bool = True,
    col_wraps: int = 3,
    **kwargs,
) -> sns.FacetGrid:
    """
    Plot interaction curves for the given data.

    The function uses seaborn's FacetGrid to create a grid of plots, one for each
    feature in the data.
    Each plot shows the interaction effect of the feature on the response variable.
    The function also allows for the inclusion of groundtruth data for comparison.

    Parameters
    ----------
    data : pd.DataFrame
        The data containing the interaction effects to be plotted.
    data_groundtruth : pd.DataFrame, optional
        The groundtruth data to be plotted for comparison, by default None.
    fig_title : str, optional
        The title of the figure, by default None.
    plot_func : Callable, optional
        The plotting function to use, by default sns.lineplot.
    plot_hline : bool, optional
        Whether to plot a horizontal line at y=0, by default True.
    show_legend : bool, optional
        Whether to show the legend, by default True.
    legend_title : str, optional
        The title for the legend, by default None.
    legend_cols : int, optional
        The number of columns in the legend, by default 5.
    legend_correction : float, optional
        Correction factor for the legend position, by default 0.0.
    y_label : str, optional
        The label for the y-axis, by default "Effect".
    sharey : bool, optional
        Whether to share the y-axis across all plots, by default True.
    col_wraps : int, optional
        The number of columns to wrap the plots, by default 3.
    **kwargs : dict, optional
        Additional keyword arguments to customize the plot. The following keys are used:
        - id_var : str, default "interval_centers"
            The name of the column in data that contains the interval centers.
        - value_var : str, default "effect"
            The name of the column in data that contains the effect values.
        - group_var : str, default "feature"
            The name of the column in data that contains the feature names.
        - flatten : bool, default True
            Whether to flatten the data for plotting.

    Returns
    -------
    sns.FacetGrid
        The FacetGrid object containing the plots.
    """
    default_dict = {
        "id_var": "interval_centers",
        "value_var": "effect",
        "group_var": "feature",
        "flatten": True,
    }
    for key, value in default_dict.items():
        if key not in kwargs:
            kwargs[key] = value

    if kwargs["flatten"]:
        data = data.melt(
            id_vars=kwargs["id_var"],
            var_name=kwargs["group_var"],
            value_name=kwargs["value_var"],
        )
        if data_groundtruth is not None:
            data_groundtruth = data_groundtruth.melt(
                id_vars=kwargs["id_var"],
                var_name=kwargs["group_var"],
                value_name=kwargs["value_var"],
            )

    # data["method"] = "our method"
    # if data_groundtruth is not None:
    #     data_groundtruth["method"] = "groundtruth"

    if data_groundtruth is not None:
        combined_data = pd.concat([data, data_groundtruth], axis=0, ignore_index=True)
    else:
        combined_data = data.copy()

    g = sns.FacetGrid(
        combined_data,
        col=kwargs["group_var"],
        col_wrap=col_wraps,
        sharey=sharey,
        sharex=False,
        height=3,
        aspect=1.5,
        palette=sns.color_palette("Dark2"),
    )

    # Map the plotting function
    all_handles = []
    all_labels = []

    # If plot_func returns handles and labels (like our modified plot_grid_lines)
    def wrapped_plot_func(data, **plot_kwargs):
        try:
            handles, labels = plot_func(data, **plot_kwargs)
            nonlocal all_handles, all_labels
            if not all_handles and handles:  # Only collect from first subplot
                all_handles = handles
                all_labels = labels
        except TypeError:
            plot_func(data, **plot_kwargs)

    g.map_dataframe(
        wrapped_plot_func,
        data=combined_data,
        x=kwargs["id_var"],
        y=kwargs["value_var"],
    )

    g.set_titles("with ${col_name}$")
    g.set_ylabels(y_label)
    for ax, title in zip(g.axes.flat, combined_data[kwargs["group_var"]].unique()):
        ax.set_xlabel(f"${title}$")
        ax.grid(True, alpha=0.5)
        if plot_hline:
            ax.axhline(y=0, color="black", linestyle="--", alpha=0.7)

    legend_top = 1 + legend_correction
    if show_legend:
        if all_handles:
            legend_top = (
                1.05 + (len(all_labels) / legend_cols) * 0.03 + legend_correction
            )
            if not fig_title:
                legend_top += 0.15
            g.fig.legend(
                handles=all_handles,
                labels=all_labels,
                title=legend_title if legend_title else "",
                bbox_to_anchor=(0.5, legend_top),
                loc="upper center",
                ncol=min(len(all_labels), legend_cols),
                frameon=False,
            )
        else:
            legend_top = 0.95 + legend_correction
            g.fig.legend(
                title=legend_title if legend_title else "",
                bbox_to_anchor=(0.5, legend_top),
                loc="upper center",
                ncol=2,
                frameon=False,
            )

    if fig_title:
        g.fig.suptitle(fig_title, y=legend_top + 0.05)
    else:
        g.fig.suptitle("", y=legend_top + 0.05)

    g.fig.tight_layout()

    return g


@dataclass
class MarginalPlotData:
    x_values: np.ndarray
    y_values: np.ndarray


@dataclass
class ContourPlotData:
    X0: np.ndarray
    X1: np.ndarray
    Y: np.ndarray


@dataclass
class InteractionPlotData:
    contour: ContourPlotData
    x0_marginal: MarginalPlotData
    x1_marginal: MarginalPlotData


def plot_full_interaction(
    plot_data: InteractionPlotData,
    feature_names: Tuple[str, str] = ("x_1", "x_2"),
    target_name: str = "y",
):
    """
    Plot the full interaction of two features with their marginal distributions.

    This function creates a contour plot of the interaction between two features
    along with their marginal effects. The contour plot shows the interaction effect,
    while the marginal plots show the marginal effects of each feature.

    Parameters
    ----------
    plot_data : InteractionPlotData
        The data to be plotted, including contour and marginal data.
    feature_names : Tuple[str, str], optional
        The names of the features to be plotted, by default ("x_1", "x_2").
    target_name : str, optional
        The name of the target variable to be plotted, by default "y".
    """
    fig = plt.figure(figsize=(10, 8))

    # Create a more complex GridSpec to accommodate the colorbar separately
    gs = GridSpec(2, 3, width_ratios=[1, 5, 0.3], height_ratios=[5, 1])

    # Main contour plot
    ax_contour = fig.add_subplot(gs[0, 1])
    contour = ax_contour.contourf(
        plot_data.contour.X0,
        plot_data.contour.X1,
        plot_data.contour.Y,
        cmap="magma",
        levels=35,
    )
    ax_contour.tick_params(
        axis="both", which="both", bottom=True, labelbottom=False, labelleft=False
    )

    # Add colorbar in a separate gridspec position
    cax = fig.add_subplot(gs[0, 2])
    cbar = fig.colorbar(contour, cax=cax)
    cbar.set_label(f"${target_name}$")

    # Create left plot
    ax_left = fig.add_subplot(gs[0, 0], sharey=ax_contour)
    ax_left.plot(
        plot_data.x1_marginal.y_values,
        plot_data.x1_marginal.x_values,
        "k-",
        linewidth=2,
    )
    ax_left.axvline(x=0, color="black", linestyle="--")
    ax_left.set_xlabel(f"${target_name}$")
    ax_left.set_ylabel(f"${feature_names[1]}$")
    ax_left.grid(True, alpha=0.3)

    # Create bottom plot
    ax_bottom = fig.add_subplot(gs[1, 1], sharex=ax_contour)
    ax_bottom.plot(
        plot_data.x0_marginal.x_values,
        plot_data.x0_marginal.y_values,
        "k-",
        linewidth=2,
    )
    ax_bottom.axhline(y=0, color="black", linestyle="--")
    ax_bottom.set_xlabel(f"${feature_names[0]}$")
    ax_bottom.set_ylabel(f"${target_name}$")
    ax_bottom.grid(True, alpha=0.3)

    # Hide the unused subplots
    fig.add_subplot(gs[1, 0]).set_visible(False)
    fig.add_subplot(gs[1, 2]).set_visible(False)

    fig.suptitle(
        f"Interaction between ${feature_names[0]}$ and ${feature_names[1]}$",
        fontsize=16,
    )

    plt.tight_layout()
    plt.show()
