"""
This module contains the REPIDExplainer class, which is used to explain regional
effects based on the effector package.
"""

import warnings
from typing import List, Literal

import effector
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator

from interaction_effects.feature_effects import (
    calculate_ice,
    calculate_le,
)

dark2_colors = sns.color_palette("Dark2")


class REPIDExplainer:
    """
    A class to explain the regional effects of a model using REPID.
    """

    def __init__(
        self,
        model: BaseEstimator,
        X: pd.DataFrame,
        feature_of_interest: str,
        effect_method: Literal["PDP", "ALE"] = "PDP",
        partitioner: effector.space_partitioning.Base | Literal["best"] = "best",
    ):
        self.X = X
        self.feature_of_interest = feature_of_interest
        self.model = model
        self.effect_method = effect_method
        self.partitioner = partitioner

        if self.effect_method == "PDP":
            self.effect_class = effector.RegionalPDP(
                X.values,
                model.predict,
                feature_names=X.columns.tolist(),
            )
        elif self.effect_method == "ALE":
            self.effect_class = effector.RegionalALE(
                X.values,
                model.predict,
                feature_names=X.columns.tolist(),
            )
        else:
            raise ValueError("`effect_method` must be either 'PDP' or 'ALE'")

    def fit(self, points_for_mean_heterogeneity: int = 20):
        """
        Fit the REPID explainer to the data.
        """
        foi_idx = self.X.columns.get_loc(self.feature_of_interest)
        self.effect_class.fit(
            features=foi_idx,
            points_for_mean_heterogeneity=points_for_mean_heterogeneity,
            space_partitioner=self.partitioner,
        )
        # extract tree
        self.tree = self.effect_class.tree[f"feature_{foi_idx}"]
        self.grid = np.linspace(
            self.effect_class.axis_limits[:, foi_idx][0],
            self.effect_class.axis_limits[:, foi_idx][1],
            points_for_mean_heterogeneity,
        )
        # add small epsilon to bounds to ensure all observations are included
        eps = 1e-10
        self.grid[-1] += eps
        self.grid[0] -= eps
        if self.effect_method == "PDP":
            self.heterogeneity = calculate_ice(
                self.model,
                self.X,
                feature=self.feature_of_interest,
                grid_points=self.grid,
            )
        elif self.effect_method == "ALE":
            self.heterogeneity = calculate_le(
                self.model,
                self.X,
                feature=self.feature_of_interest,
                grid_points=self.grid,
                scaled_by_width=False,  # from GADGET paper
            )

    def plot(
        self,
        node_level: int | Literal["leaf"] = "leaf",
        plot_heterogeneity: bool = False,
        colors: List[str] = dark2_colors,
        heterogeneity_color: str | None = None,
        heterogeneity_alpha: float = 0.05,
    ) -> plt.Axes:
        """
        Plot the regional effects for the specified node level.

        Parameters
        ----------
        node_level : int or str, optional
            The level of the nodes to be plotted. If "leaf", leaf nodes are plotted.
            If an integer, it specifies the level of the nodes to be plotted
            (default is "leaf").
        plot_heterogeneity : bool, optional
            Whether to plot the heterogeneity of the effects (default is False).
        colors : List[str], optional
            A list of colors to use for the plot. If not provided, the default
            dark2 color palette is used (default is dark2_colors).
        heterogeneity_color : str or None, optional
            The color to use for the heterogeneity lines. If None, the colors
            from the `colors` parameter are used (default is None).
        heterogeneity_alpha : float, optional
            The alpha value for the heterogeneity lines (default is 0.05).
        n_grid_points : int, optional
            The number of grid points to use for the plot (default is 20).
        grid_kind : str, optional
            The kind of grid points to use, either "equidistant" or "quantile"
            (default is "quantile").

        Returns
        -------
        matplotlib.axes.Axes
            The axes object containing the plot.
        """
        # get nodes to be plotted
        if node_level == "leaf":
            nodes = [
                node
                for node in self.tree.nodes
                if self.tree.get_children(node.name) == []
            ]
        else:
            nodes = [
                node for node in self.tree.nodes if node.info["level"] == node_level
            ]

        foi_idx = self.X.columns.get_loc(self.feature_of_interest)

        for i, node in enumerate(nodes):
            effect = self.effect_class.eval(
                feature=foi_idx,
                node_idx=node.idx,
                xs=self.grid,
                centering=True,
            )
            if plot_heterogeneity:
                if self.effect_method == "ALE":
                    warnings.warn(
                        "Heterogeneity can only be computed for PDP.",
                        stacklevel=1,
                    )
                elif self.effect_method == "PDP":
                    for j, ice_curve in enumerate(self.heterogeneity["ice"]):
                        if node.info["active_indices"][j]:
                            plt.plot(
                                self.heterogeneity["grid"],
                                ice_curve,
                                alpha=heterogeneity_alpha,
                                linewidth=0.5,
                                color=colors[i]
                                if heterogeneity_color is None
                                else heterogeneity_color,
                            )
            plt.plot(
                self.grid,
                effect,
                label=node.name,
                color=colors[i],
                linewidth=2,
            )
        plt.xlabel(f"${self.feature_of_interest}$")
        plt.ylabel("Effect")
        plt.grid(alpha=0.25)
        plt.legend(loc="best")
        sns.despine()

        return plt.gca()

    def quantify_interactions(self, interacting_features: List[str]) -> float:
        """
        Quantify the interaction effects of the specified interacting features
        based on the REPID splits.

        Parameters
        ----------
        interacting_features : List[str]
            A list of feature names for which to quantify the interaction with
            the feature of interest.

        Returns
        -------
        float
            The interaction quantification based on the REPID splits.
        """
        if not hasattr(self, "tree"):
            raise ValueError(
                "The explainer has not been fitted yet. Call `fit()` first."
            )
        repid_iq = 0
        root = self.tree.get_root()
        root_risk = self._get_node_risk(root)
        for node in self.tree.nodes:
            children = self.tree.get_children(node.name)
            if not children:
                continue  # skip leaf nodes
            if (
                children[0].info["foc_name"] not in interacting_features
                or children[1].info["foc_name"] not in interacting_features
            ):
                continue  # skip nodes not involving the interacting features
            repid_iq += (
                self._get_node_risk(node)
                - (self._get_node_risk(children[0]) + self._get_node_risk(children[1]))
            ) / root_risk

        return repid_iq

    def _get_node_risk(self, node: effector.tree.Node) -> float:
        """
        Get the risk of a node.

        Parameters
        ----------
        node : effector.tree.Node
            The node for which to compute the risk.

        Returns
        -------
        float
            The risk of the node, which is the mean of the target variable in the node.
        """
        active_indices = node.info["active_indices"].astype(bool)
        if self.effect_method == "PDP":
            regional_heterogeneity = self.heterogeneity["ice"][active_indices]
            regional_pdp = regional_heterogeneity.mean(axis=0)
            regional_pdp = regional_pdp - regional_pdp.mean()
            losses = np.sum((regional_heterogeneity - regional_pdp) ** 2, axis=0)
            risk = np.sum(losses)
        elif self.effect_method == "ALE":
            regional_heterogeneity = self.heterogeneity.LE[active_indices]
            with np.errstate(invalid='ignore'):  # Ignore NaN mean warning (expected)
                regional_mean_le = np.nanmean(regional_heterogeneity, axis=0)
            losses = np.nansum((regional_heterogeneity - regional_mean_le) ** 2, axis=0)
            risk = np.nansum(losses)

        return risk
