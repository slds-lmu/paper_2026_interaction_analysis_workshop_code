"""
This module contains helper functions for computing groundtruth effects, cumulative
integration, and harmonic mean of p-values.
"""

from typing import Callable, Dict, List

import numpy as np
import pandas as pd


def compute_groundtruth_effect(
    funcs: Dict[str, Callable],
    grids: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Compute the groundtruth interaction effects based on set of functions and grid.

    Parameters
    ----------
    funcs : Dict[str, Callable]
        A dictionary of functions to compute the groundtruth effects. Keys refer to the
        main effect and the interacting features.
    grids : Dict[str, np.ndarray]
        A dictionary of grid points for each feature. The keys should match the keys in
        the `funcs` dictionary.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the groundtruth effects per feature and interval center.
    """
    groundtruth_data = pd.DataFrame()

    for key in funcs.keys():
        df = pd.DataFrame(
            {
                "interacting_feature.value": grids[key],
                "interacting_feature.name": key,
            }
        )
        df["effect"] = df["interacting_feature.value"].apply(
            lambda x: funcs[key](x)  # noqa: B023
        )
        df["effect"] -= df["effect"].mean()

        groundtruth_data = pd.concat([groundtruth_data, df], axis=0)

    return groundtruth_data


def cumulative_integration(x, y, start_value=0.0):
    """
    Compute the cumulative integral of a function known only at discrete points
    using the trapezoidal rule.

    Parameters
    ----------
    x : list or array-like
        coordinates (must be in ascending order)
    y : list or array-like
        function values at x points
    start_value : float, optional
        initial value of the integral (default is 0.0)
        (this is the value of the integral at x[0])


    Returns
    -------
    list:
        Cumulative integral values where each value represents
        the integral from x[0] to x[i] for each i
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    n = len(x)
    cumulative_integrals = [start_value]

    for i in range(1, n):
        current_integral = cumulative_integrals[-1]

        dx = x[i] - x[i - 1]
        current_integral += 0.5 * (y[i - 1] + y[i]) * dx

        cumulative_integrals.append(current_integral)

    return cumulative_integrals


def harmonic_mean_pvalue(p_values: List[float] | np.ndarray) -> float:
    """
    Calculate the harmonic mean of a list of p-values.

    Parameters
    ----------
    p_values : List[float] or np.ndarray
        A list or array of p-values.

    Returns
    -------
    float
        The harmonic mean of the p-values, or NaN if the input is invalid.
        Returns NaN if any p-value is less than or equal to 0 or greater than or equal
        to 1.
    """
    if not p_values or any(p <= 0 or p >= 1 for p in p_values):
        return np.nan
    return len(p_values) / np.sum(1 / np.array(p_values))
