"""
This module contains functions to compute local effects on model predictions.
"""

import warnings
from dataclasses import dataclass
from typing import Dict, List, Literal

import numpy as np
import pandas as pd


@dataclass
class LocalEffects:
    """
    A class to hold the local effects of a feature on the model predictions.

    Attributes
    ----------
    grid : np.ndarray
        The grid points at which the local effects are calculated.
    ALE : np.ndarray
        The average local effect (ALE) for each grid point.
    LE : np.ndarray
        The local effects for each sample, stored in a 2D array of shape
        (n_samples, n_intervals).
    intervals : List[str]
        The intervals used for calculating local effects, represented as strings.
    interval_centers : np.ndarray
        The centers of the intervals used for calculating local effects.
    interval_widths : np.ndarray
        The widths of the intervals used for calculating local effects.
    feature : str
        The feature of interest (FOI) for which the local effects are calculated.
    """
    grid: np.ndarray
    ALE: np.ndarray
    LE: np.ndarray
    intervals: List[str]
    interval_centers: np.ndarray
    interval_widths: np.ndarray
    feature: str


def compute_grid_points(
    x: np.ndarray,
    n_grid_points: int,
    kind: Literal["equidistant", "quantile"] = "equidistant",
    add_eps_to_bounds: bool = True,
) -> np.ndarray:
    """
    Compute grid points for a given feature.

    Parameters
    ----------
    x : np.ndarray
        The feature values for which to compute grid points.
    n_grid_points : int
        The number of grid points to compute.
    kind : str, default="equidistant"
        The type of grid points to compute. Can be "equidistant" or "quantile".
    add_eps_to_bounds : bool, default=True
        Whether to add a small epsilon value to the bounds of the feature values.
        This is to ensure that all observations are included in the grid points.

    Returns
    -------
    np.ndarray
        The computed grid points.
    """
    if kind == "equidistant":
        grid_points = np.linspace(x.min(), x.max(), n_grid_points)
    elif kind == "quantile":
        grid_points = np.quantile(x, np.linspace(0, 1, n_grid_points))

    if add_eps_to_bounds:
        eps = 1e-10 * (x.max() - x.min())
        grid_points[-1] += eps
        grid_points[0] -= eps

    return grid_points


def calculate_ice(
    model,
    X: pd.DataFrame,
    feature: str,
    grid_points: np.ndarray,
    centered: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Calculate Individual Conditional Expectation (ICE) curves for a given feature.

    Parameters
    ----------
    model : object
        The model used for predictions.
    X : pd.DataFrame
        The input data for which to calculate ICE curves.
    feature : str
        The feature for which to calculate ICE curves.
    grid_points : np.ndarray
        The grid points at which to calculate ICE curves.
    centered : bool, default=True
        Whether to center the ICE curves by subtracting the mean over the grid points.

    Returns
    -------
    Dict[str, np.ndarray]
        A dictionary containing the grid points, the mean ICE curve (PDP), the ICE
        curves for each sample, and the feature name. ICE curves are stored in a 2D
        array of shape (n_samples, n_grid_points).
    """
    n_samples = X.shape[0]
    n_grid_points = len(grid_points)
    ice_curves = np.zeros(
        (n_samples, n_grid_points)
    )  # shape (n_samples, n_grid_points)

    for i, val in enumerate(grid_points):
        X_temp = X.copy()  # shape (n_samples, n_features)
        X_temp[feature] = val  # set the feature to the grid point value for all samples

        preds = model.predict(X_temp)  # shape (n_samples,)
        ice_curves[:, i] = preds  # store the predictions for the current grid point

    pdp_values = np.mean(ice_curves, axis=0)  # shape (n_grid_points,)

    if centered:
        # center ICE curves by subtracting the mean over the grid points
        row_means = ice_curves.mean(
            axis=1, keepdims=True
        )  # mean over grid point dimension
        ice_curves = ice_curves - row_means  # shape (n_samples, n_grid_points)

        pdp_values = np.mean(ice_curves, axis=0)  # shape (n_grid_points,)

    return {
        "grid": grid_points,
        "pdp": pdp_values,
        "ice": ice_curves,
        "feature": feature,
    }


def calculate_le(
    model,
    X: pd.DataFrame,
    feature: str,
    grid_points: np.ndarray,
    centered: bool = True,
    scaled_by_width: bool = True,
) -> LocalEffects:
    r"""
    Calculate the local effects from ALE of a feature on the model predictions.

    Local effects are estimated by
    $$
    \hat h(x_j, x_{-j}^{(i)}) = (\hat f(z_{k,j},x_{-j}^{(i)}) -
        \hat f(z_{k-1,j},x_{-j}^{(i)}) / (z_{k,j} - z_{k-1,j})
    $$,
    where $N_j(k) = (z_{k-1,j}, z_{k,j}]$ denotes the (kth) interval into which
    $x_j$ falls.

    Parameters
    ----------
    model : object
        The model used for predictions.
    X : pd.DataFrame
        The input data for which to calculate local effects.
    feature : str
        The feature for which to calculate local effects.
    grid_points : np.ndarray
        The grid points at which to calculate local effects.
    centered : bool, default=True
        Whether to center the local effects by subtracting the mean over grid points.
    scaled_by_width : bool, default=True
        Whether to scale (i.e., divide) the local effects by the width of the intervals.

    Returns
    -------
    LocalEffects
        A LocalEffect object with the grid points / interval centers and widhts, the
        average local effect (ALE), the local effects for each sample, and the feature
        name. Local effects are stored in a 2D array of shape (n_samples, n_intervals).
    """
    # Get the feature index
    j = X.columns.get_loc(feature)

    # Get the grid points for the feature
    z = grid_points

    # Get the number of intervals
    K = len(z) - 1

    # Initialize the local effects
    le = np.full((X.shape[0], K), np.nan)
    ale = np.full(K, np.nan)
    interval_centers = np.full(K, np.nan)
    bin_counts = np.full(K, np.nan)
    interval_widths = np.full(K, np.nan)
    intervals = []

    # Loop over the intervals
    for k in range(K):
        # subset of X_copy which falls into the interval
        mask = (X.iloc[:, j] > z[k]) & (X.iloc[:, j] <= z[k + 1])
        X_subset = X[mask]

        interval_centers[k] = (z[k] + z[k + 1]) / 2
        bin_counts[k] = np.sum(mask)
        interval_widths[k] = z[k + 1] - z[k]
        # rounded intervals for display
        intervals.append(
            f"({z[k]:.3f}, {z[k + 1]:.3f}]")

        if bin_counts[k] > 0:
            # Get the values of the other features
            X_upper = X_subset.copy()
            X_upper.iloc[:, j] = z[k + 1]
            # Get the predictions of the model
            pred_upper = model.predict(X_upper)

            # Get the predictions of the model for the previous interval
            X_lower = X_subset.copy()
            X_lower.iloc[:, j] = z[k]
            pred_lower = model.predict(X_lower)

            # Calculate the local effect
            effect = pred_upper - pred_lower
            if scaled_by_width:
                # Scale the local effect by the width of the interval
                le[mask, k] = effect / interval_widths[k]
            else:
                # Do not scale the local effect
                le[mask, k] = effect
            ale[k] = np.mean(effect)
        else:
            warnings.warn(
                f"Interval {k} is empty, no samples fall into the interval "
                f"({z[k]}, {z[k + 1]}].",
                UserWarning,
                stacklevel=1,
            )

    # Accumulate the local effects to get the ALE
    ale_accumulated = np.zeros(K + 1)
    ale_accumulated[1:] = np.cumsum(ale)

    # Center the local effects if required
    if centered:
        ale_accumulated -= np.mean(ale_accumulated)

    return LocalEffects(
        grid=grid_points,
        ALE=ale_accumulated,
        LE=le,
        interval_centers=interval_centers,
        interval_widths=interval_widths,
        feature=feature,
        intervals=intervals,
    )

def ale_2d(
    model,
    X: pd.DataFrame,
    j_col: str,
    k_col: str,
    grid_j: np.ndarray,
    grid_k: np.ndarray,
) -> np.ndarray:
    """
    Calculate 2D Accumulated Local Effects (ALE) for two features.
    """
    idx_j = X.columns.get_loc(j_col)
    idx_k = X.columns.get_loc(k_col)

    z_j = grid_j
    z_k = grid_k

    # Number of intervals
    K_j = len(grid_j) - 1
    K_k = len(grid_k) - 1

    # Initialize arrays
    ale_raw = np.zeros((K_j, K_k))  # Raw ALE values before accumulation
    bin_counts = np.zeros((K_j, K_k))  # Count of samples in each bin

    # Loop over 2D intervals
    for i in range(K_j):
        for j in range(K_k):
            # Find samples in this 2D interval
            mask = (
                (X.iloc[:, idx_j] > z_j[i])
                & (X.iloc[:, idx_j] <= z_j[i + 1])
                & (X.iloc[:, idx_k] > z_k[j])
                & (X.iloc[:, idx_k] <= z_k[j + 1])
            )

            bin_counts[i, j] = np.sum(mask)

            if bin_counts[i, j] > 0:
                X_subset = X[mask].copy()

                # Calculate second-order difference for 2D-ALE
                # f(z_i^j, z_l^k)
                X_upper_upper = X_subset.copy()
                X_upper_upper.iloc[:, idx_j] = z_j[i + 1]
                X_upper_upper.iloc[:, idx_k] = z_k[j + 1]
                pred_upper_upper = model.predict(X_upper_upper)

                # f(z_{i-1}^j, z_l^k)
                X_lower_upper = X_subset.copy()
                X_lower_upper.iloc[:, idx_j] = z_j[i]
                X_lower_upper.iloc[:, idx_k] = z_k[j + 1]
                pred_lower_upper = model.predict(X_lower_upper)

                # f(z_i^j, z_{l-1}^k)
                X_upper_lower = X_subset.copy()
                X_upper_lower.iloc[:, idx_j] = z_j[i + 1]
                X_upper_lower.iloc[:, idx_k] = z_k[j]
                pred_upper_lower = model.predict(X_upper_lower)

                # f(z_{i-1}^j, z_{l-1}^k)
                X_lower_lower = X_subset.copy()
                X_lower_lower.iloc[:, idx_j] = z_j[i]
                X_lower_lower.iloc[:, idx_k] = z_k[j]
                pred_lower_lower = model.predict(X_lower_lower)

                # Second-order difference
                second_order_diff = (
                    pred_upper_upper
                    - pred_lower_upper
                    - pred_upper_lower
                    + pred_lower_lower
                )

                # Store average local effect
                ale_raw[i, j] = np.mean(second_order_diff)
            else:
                # Handle empty intervals
                ale_raw[i, j] = 0.0

    # Step 1: Accumulate to get uncentered 2D-ALE (h_{j,k},ALE)
    h_ale = np.zeros((K_j + 1, K_k + 1))
    for i in range(1, K_j + 1):
        for j in range(1, K_k + 1):
            h_ale[i, j] = (
                h_ale[i - 1, j]
                + h_ale[i, j - 1]
                - h_ale[i - 1, j - 1]
                + ale_raw[i - 1, j - 1]
            )

    # Step 2: Calculate main effects from h_ale (following equation 12-13)
    # Main effect of j (first feature)
    main_effect_j = np.zeros(K_j + 1)
    for i in range(1, K_j + 1):
        # Calculate weighted average of differences across k dimension
        weights = []
        values = []
        for l in range(K_k):  # noqa
            count = bin_counts[i - 1, l]
            if count > 0:
                weights.append(count)
                values.append(h_ale[i, l + 1] - h_ale[i - 1, l + 1])

        if weights:
            main_effect_j[i] = main_effect_j[i - 1] + np.average(
                values, weights=weights
            )
        else:
            main_effect_j[i] = main_effect_j[i - 1]

    # Main effect of k (second feature)
    main_effect_k = np.zeros(K_k + 1)
    for j in range(1, K_k + 1):
        # Calculate weighted average of differences across j dimension
        weights = []
        values = []
        for i in range(K_j):
            count = bin_counts[i, j - 1]
            if count > 0:
                weights.append(count)
                values.append(h_ale[i + 1, j] - h_ale[i + 1, j - 1])

        if weights:
            main_effect_k[j] = main_effect_k[j - 1] + np.average(
                values, weights=weights
            )
        else:
            main_effect_k[j] = main_effect_k[j - 1]

    # Step 3: Subtract main effects to get g_{j,k},ALE
    g_ale = h_ale.copy()
    for i in range(K_j + 1):
        for j in range(K_k + 1):
            g_ale[i, j] = h_ale[i, j] - main_effect_j[i] - main_effect_k[j]

    # Step 4: Final centering to get f_{j,k},ALE (equation 14)
    ale_accumulated = g_ale - np.mean(g_ale)

    return ale_accumulated
