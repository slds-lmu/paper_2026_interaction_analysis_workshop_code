"""
This module contains functions to fit a statsmodels GAM on local effects and analyze
the results.
"""

import warnings
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.gam.generalized_additive_model import GLMGamResults

from interaction_effects.feature_effects import LocalEffects, compute_grid_points
from interaction_effects.helpers.gam_helpers import (
    get_partial_values,
    get_smooth_term_fitted_values,
)
from interaction_effects.helpers.general import cumulative_integration


def fit_single_smgam_on_local_effects(
    local_effects: LocalEffects,
    X: pd.DataFrame,
    dof: int = 10,
    degree: int = 3,
    alpha: float = 1e-5,
    include_intercept: bool = True,
) -> GLMGamResults:
    """
    Fit a single statsmodels Generalized Additive Model (GAM) on the local effects.

    This function is used to model the local effects of a feature on the target variable
    using a GAM. The local effects are provided as input, and the function fits a GAM
    using B-splines for all features except the feature of interest (FOI) without
    interaction terms.

    Parameters
    ----------
    local_effects : LocalEffects
        The local effects object containing the local effects data.
    X : pd.DataFrame
        The input data used to calculate local effects.
    dof : int, optional
        Degrees of freedom parameter of the GAM, by default 10
    degree : int, optional
        Degree parameter of the GAM, by default 3
    alpha : float, optional
        Alpha (penalization) parameter of the GAM, by default 1e-5
    include_intercept : bool, optional
        Whether to include the intercept in the GAM, by default True

    Returns
    -------
    GLMGamResults
        The fitted GAM results.
    """
    X_le = X.copy()
    X_le["LE"] = np.nansum(local_effects.LE, axis=1)
    feats = [col for col in X.columns if col != local_effects.feature]

    bs = BSplines(
        X_le[feats],
        df=[dof] * len(feats),
        degree=[degree] * len(feats),
        constraints="center",
        include_intercept=include_intercept,
        variable_names=feats + ["LE"],
    )
    gam = GLMGam.from_formula(
        "LE ~ 1",
        data=X_le,
        smoother=bs,
        alpha=alpha,
    )
    gam_res = gam.fit()

    return gam_res


def get_single_smgam_spline_data(
    gam_res: GLMGamResults,
    X: pd.DataFrame,
    n_points=20,
    grid_kind: Literal["quantile", "equidistant"] = "quantile",
):
    """
    Get the spline data for a single statsmodels GAM model.

    Parameters
    ----------
    gam_res : sm_gam.GLMGamResults
        The fitted GLMGam model results.
    X : pd.DataFrame
        The data used to fit the model.
    n_points : int, optional
        The number of points to use for the grid. Default is 20.
    grid_kind : Literal["quantile", "equidistant"], optional
        The type of grid to use for the partial effects. Default is "quantile".
    """
    spline_data = []
    feats = [
        gam_res.model.smoother.smoothers[i].variable_name
        for i in range(gam_res.model.smoother.k_variables)
    ]

    for i, feature in enumerate(feats):
        grid = compute_grid_points(
            X[feature].values, n_points, kind=grid_kind, add_eps_to_bounds=False
        )

        smooth_effect = get_partial_values(
            gam_res=gam_res,
            smooth_index=i,
            grid=grid,
            include_constant=False,
            return_se=False,
        )

        curves = pd.DataFrame(
            {"interacting_feature.value": grid, "effect": smooth_effect}
        )
        curves["interacting_feature.name"] = feature
        spline_data.append(curves)

    return pd.concat(spline_data)


def fit_smgams_on_local_effects(
    local_effects: LocalEffects,
    X: pd.DataFrame,
    categorical_features: List[str] | None = None,
    dof: int = 7,  # setting dof too high (overall dof > observations) prevents pvalues
    degree: int = 3,
    alpha: float = 1e-5,
    include_intercept: bool = True,
) -> List[GLMGamResults]:
    """
    Fit multiple statsmodels Generalized Additive Models (GAMs) on local effects.

    This function fits a GAM for each interval on the local effects. The local effects
    are provided as input, and the function fits a GAM using B-splines for all features
    except the feature of interest (FOI) without interaction terms.

    Parameters
    ----------
    local_effects : LocalEffects
        The local effects object containing the local effects data.
    X : pd.DataFrame
        The input data used to calculate local effects.
    categorical_features : List[str] | None, optional
        List of categorical features to be treated as such in the GAM, by default None.
    dof : int, optional
        Degrees of freedom parameter of the GAM, by default 7
    degree : int, optional
        Degree parameter of the GAM, by default 3
    alpha : float, optional
        Alpha (penalization) parameter of the GAM, by default 1e-5
    include_intercept : bool, optional
        Whether to include the intercept in the GAM, by default True

    Returns
    -------
    List[GLMGamResults]
        A list of fitted GAM results for each interval.
    """
    gam_res = []

    if categorical_features is None:
        categorical_features = []

    for i in range(len(local_effects.interval_centers)):
        X_le = X.copy()
        X_le[f"LE_{i}"] = local_effects.LE[:, i]
        X_le = X_le[X_le[f"LE_{i}"].notna()]

        formula_parts = [f"LE_{i} ~ 1"]

        # Handle categorical features - add them directly to the formula
        for cat_feat in categorical_features:
            formula_parts.append(f"C({cat_feat})")

        numerical_feats = [
            col
            for col in X.columns
            if col not in categorical_features and col != local_effects.feature
        ]

        if len(formula_parts) > 1:
            formula = " + ".join(formula_parts[1:])
            formula = f"LE_{i} ~ {formula}"
        else:
            formula = f"LE_{i} ~ 1"

        bs = BSplines(
            X_le[numerical_feats],
            df=[dof] * len(numerical_feats),
            degree=[degree] * len(numerical_feats),
            constraints="center",
            include_intercept=include_intercept,
            variable_names=numerical_feats + categorical_features + [f"LE_{i}"],
        )
        gam = GLMGam.from_formula(
            formula,
            data=X_le,
            smoother=bs,
            alpha=alpha,
        )
        res = gam.fit()
        gam_res.append(res)

    return gam_res


def get_smgams_spline_data(
    gam_res_list: List[GLMGamResults],
    X: pd.DataFrame,
    local_effects: LocalEffects,
    n_points=20,
    grid_kind="quantile",
):
    """
    Get the spline data for multiple statsmodels GAM models.

    This function retrieves the spline data for each GAM model fitted on the local
    effects. It uses the fitted GAM models to calculate the partial effects for each
    feature in the model.

    Parameters
    ----------
    gam_res_list : List[GLMGamResults]
        A list of fitted GLMGam model results.
    X : pd.DataFrame
        The data used to fit the models.
    local_effects : LocalEffects
        The local effects object containing the local effects data.
    n_points : int, optional
        The number of points to use for the grid for the partial effects. Default is 20.
    grid_kind : str, optional
        The type of grid to use for the partial effects. Default is "quantile".
    """
    spline_data = []
    for grid_idx, gam_res in enumerate(gam_res_list):
        X_interval = X.copy()
        mask = ~np.isnan(local_effects.LE[:, grid_idx])
        X_interval = X_interval[mask]
        curves = get_single_smgam_spline_data(
            gam_res=gam_res,
            X=X_interval,
            n_points=n_points,
            grid_kind=grid_kind,
        )
        curves["FOI.value"] = local_effects.interval_centers[grid_idx]
        spline_data.append(curves)

    return pd.concat(spline_data)


def integrate_splines(
    gam_res_list: List[GLMGamResults],
    interval_centers: List[float] | np.ndarray,
    X: pd.DataFrame,
    n_grid_points: int = 10,
    grid_kind: Literal["quantile", "equidistant"] = "quantile",
) -> pd.DataFrame:
    """
    Integrate the splines of multiple GAM models w.r.t. the feature of interest (FOI).

    Parameters
    ----------
    gam_res_list : List[GLMGamResults]
        A list of fitted GLMGam model results for each interval.
    local_effects : LocalEffects
        The local effects object containing the local effects data.
    X : pd.DataFrame
        The input data, needed to compute the grid points for the interacting feature.
    n_grid_points : int, optional
        The number of grid points for the interacting feature, by default 10.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the integrated spline effects.
    """
    # compute grid points along the interacting feature
    feats = [
        gam_res_list[0].model.smoother.smoothers[i].variable_name
        for i in range(gam_res_list[0].model.smoother.k_variables)
    ]
    integrated_splines = pd.DataFrame()

    def wrapped_get_partial_values(
        gam_res, smooth_index, grid, include_constant=False, return_se=False
    ):
        """
        Wrapper function to get partial values from GAM results.
        """
        try:
            return get_partial_values(
                gam_res=gam_res,
                smooth_index=smooth_index,
                grid=grid,
                include_constant=include_constant,
                return_se=return_se,
            )
        except NotImplementedError:
            res = np.empty_like(grid)
            res.fill(np.nan)
            return res

    for feat_idx, feature in enumerate(feats):
        grid = compute_grid_points(X[feature].values, n_grid_points, kind=grid_kind)[
            1:-1
        ]  # exclude the first and last grid point to avoid extrapolation
        for x_k in grid:
            ys = np.concatenate(
                [
                    wrapped_get_partial_values(
                        gam_res_list[i], smooth_index=feat_idx, grid=[x_k]
                    )
                    for i in range(len(interval_centers))
                ]
            )
            # filter out NaN values and corresponding x_k values
            xs = np.array([x for x, y in zip(interval_centers, ys) if not np.isnan(y)])
            ys = np.array([y for y in ys if not np.isnan(y)])
            ys_integrated = cumulative_integration(xs, ys, start_value=0)
            integrated_splines = pd.concat(
                [
                    integrated_splines,
                    pd.DataFrame(
                        {
                            "interacting_feature.value": [x_k] * len(xs),
                            "effect": ys_integrated,
                            "interacting_feature.name": [feature] * len(xs),
                            "FOI.value": xs,
                        }
                    ),
                ]
            )

    return integrated_splines


def center_splines_wrt_FOI(splines: pd.DataFrame):
    """
    Center the spline effects with respect to the feature of interest (FOI).

    Parameters
    ----------
    splines : pd.DataFrame
        A DataFrame containing the spline effects, with columns:
        - 'interacting_feature.value': values of the feature
        - 'effect': spline effect values
        - 'interacting_feature.name': name of the interacting feature

    Returns
    -------
    pd.DataFrame
        A DataFrame with the centered spline effects.
    """
    for interacting_feature in splines["interacting_feature.name"].unique():
        subset_mask = splines["interacting_feature.name"] == interacting_feature
        subset = splines[subset_mask]
        for feature_values in subset["interacting_feature.value"].unique():
            mask = (subset_mask) & (
                splines["interacting_feature.value"] == feature_values
            )
            splines.loc[mask, "effect"] = (
                splines.loc[mask, "effect"] - splines.loc[mask, "effect"].mean()
            )

    return splines


def center_splines_wrt_interacting_feature(
    splines: pd.DataFrame,
) -> pd.DataFrame:
    """
    Center the spline effects with respect to the interacting feature.

    Parameters
    ----------
    splines : pd.DataFrame
        A DataFrame containing the spline effects, with columns:
        - 'FOI.value': values of the feature of interest (FOI)
        - 'effect': spline effect values
        - 'interacting_feature.name': name of the interacting feature

    Returns
    -------
    pd.DataFrame
        A DataFrame with the centered spline effects.
    """
    for interacting_feature in splines["interacting_feature.name"].unique():
        subset_mask = splines["interacting_feature.name"] == interacting_feature
        subset = splines[subset_mask]
        for feature_values in subset["FOI.value"].unique():
            mask = (subset_mask) & (splines["FOI.value"] == feature_values)
            splines.loc[mask, "effect"] = (
                splines.loc[mask, "effect"] - splines.loc[mask, "effect"].mean()
            )

    return splines


def center_splines_wrt_joint(
    splines: pd.DataFrame,
) -> pd.DataFrame:
    """
    Center the spline effects with respect to the joint effect.

    Parameters
    ----------
    splines : pd.DataFrame
        A DataFrame containing the spline effects, with columns:
        - 'effect': spline effect values
        - 'interacting_feature.name': name of the interacting feature

    Returns
    -------
    pd.DataFrame
        A DataFrame with the centered spline effects.
    """
    for interacting_feature in splines["interacting_feature.name"].unique():
        mask = splines["interacting_feature.name"] == interacting_feature
        splines.loc[mask, "effect"] = (
            splines.loc[mask, "effect"] - splines.loc[mask, "effect"].mean()
        )

    return splines


def fit_smoother_on_splines(
    splines,
    effect_col: str = "effect",
    return_smoothers: bool = False,
    dof: int = 12,
    degree: int = 3,
    include_intercept: bool = True,
    alpha: float = 0.05,
    grid_kind: Literal["quantile", "equidistant"] = "quantile",
    n_grid_points: int = 20,
) -> pd.DataFrame | Tuple[pd.DataFrame, GLMGamResults]:
    """
    Fit a univariate (!) smoother on the spline data.

    This function fits a B-spline smoother to the spline data for each feature.
    It returns a DataFrame containing the smoothed effects.

    Parameters
    ----------
    splines : pd.DataFrame
        A DataFrame containing the spline effects, with columns:
        - 'interacting_feature.value': values of the feature
        - 'effect': spline effect values
        - 'interacting_feature.name': name of the interacting feature.
    effect_col : str, optional
        The name of the column containing the effect values, by default "effect".
    return_smoothers : bool, optional
        Whether to return the fitted smoothers, by default False.
    dof : int, optional
        Degrees of freedom parameter of the GAM, by default 12.
    degree : int, optional
        Degree parameter of the GAM, by default 3.
    include_intercept : bool, optional
        Whether to include the intercept in the GAM, by default True.
    alpha : float, optional
        Alpha (penalization) parameter of the GAM, by default 0.05.
    grid_kind : Literal["quantile", "equidistant"], optional
        The type of grid to use for the partial effects, by default "quantile".
    n_grid_points : int, optional
        The number of grid points for the interacting feature, by default 20.

    Returns
    -------
    pd.DataFrame | Tuple[pd.DataFrame, GLMGamResults]
        A DataFrame containing the smoothed spline effects, or a tuple of the DataFrame
        and the fitted GLMGamResults if `return_smoothers` is True.
    """
    smoothed_spline = pd.DataFrame()
    gam_list = []

    for feature in splines["interacting_feature.name"].unique():
        subset = splines[splines["interacting_feature.name"] == feature]

        data = pd.DataFrame(
            {
                "effect": subset[effect_col].values,
                feature: subset["interacting_feature.value"].values,
            }
        )

        bs = BSplines(
            data[feature],
            df=[dof],
            degree=[degree],
            constraints="center",
            include_intercept=include_intercept,
            variable_names=[feature, "effect"],
        )
        try:
            gam = GLMGam.from_formula(
                "effect ~ 1",
                data=data,
                smoother=bs,
                alpha=alpha,
            )
            gam_res = gam.fit()
            gam_list.append(gam_res)

            # remove first and last grid point to avoid extrapolation
            grid_plot = compute_grid_points(
                data[feature], n_grid_points, kind=grid_kind
            )[1:-1]
            smooth_effect = get_partial_values(
                gam_res=gam_res,
                smooth_index=0,  # since univariate smoothers
                grid=grid_plot,
                include_constant=False,
                return_se=False,
            )

            smooth_effect = pd.DataFrame(
                {
                    "interacting_feature.value": grid_plot,
                    "effect": smooth_effect,
                    "interacting_feature.name": feature,
                }
            )

            smoothed_spline = pd.concat([smoothed_spline, smooth_effect], axis=0)
            smoothed_spline = smoothed_spline.reset_index(drop=True)

        except Exception as e:
            warnings.warn(
                f"Fitting smoother for feature '{feature}' failed: {e}. "
                "Returning empty DataFrame for this feature.",
                stacklevel=1,
            )
            gam_list.append(None)
            grid_plot = compute_grid_points(
                data[feature], n_grid_points, kind=grid_kind
            )[1:-1]
            smooth_effect = pd.DataFrame(
                {
                    "interacting_feature.value": grid_plot,
                    "effect": [np.nan] * len(grid_plot),
                    "interacting_feature.name": feature,
                }
            )

    if return_smoothers:
        return smoothed_spline, gam_list
    else:
        return smoothed_spline


def get_spline_ratios(
    splines: pd.DataFrame,
    reference_point: Literal["first"] | float = "first",
    gam_res: List[GLMGamResults] = None,
) -> pd.DataFrame:
    """
    Compute the ratio of spline effects for each feature and grid point.

    This function calculates the ratio of the spline effects at each grid point
    relative to the reference point for each feature.

    Parameters
    ----------
    splines : pd.DataFrame
        A DataFrame containing the spline effects, with columns:
        - 'interacting_feature.value': values of the feature
        - 'effect': spline effect values
        - 'interacting_feature.name': name of the interacting feature
        - 'FOI.value': grid points for the interacting feature.
    reference_point : Literal["first"] | float, optional
        The reference point for the ratio calculation. If "first", the first value of
        the spline effect for each feature is used as the reference. If a float, it
        specifies a specific value to use as the reference point.
    gam_res : List[GLMGamResults], optional
        A list of fitted GLMGamResults, sorted by the FOI value. Only needed if
        `reference_point` is not "first" to get the partial values at the reference
        point.

    Returns
    -------
    pd.DataFrame
        A DataFrame with the same structure as `splines`, but with an additional column
        'ratio' that contains the ratio of the spline effects.
    """
    splines = splines.copy()
    splines["ratio"] = np.nan
    splines = splines.sort_values(
        ["FOI.value", "interacting_feature.name", "interacting_feature.value"]
    )

    for foi_idx, foi_value in enumerate(splines["FOI.value"].unique()):
        for feature in splines["interacting_feature.name"].unique():
            mask = (splines["FOI.value"] == foi_value) & (
                splines["interacting_feature.name"] == feature
            )
            subset_effect = splines.loc[mask, "effect"]
            if reference_point == "first":
                reference_value = subset_effect.values[0]
            else:
                if gam_res is None:
                    raise ValueError(
                        "gam_res must be provided if reference_point is not 'first'."
                    )
                feats = [
                    gam_res[foi_idx].model.smoother.smoothers[i].variable_name
                    for i in range(gam_res[foi_idx].model.smoother.k_variables)
                ]
                try:
                    reference_value = get_partial_values(
                        gam_res=gam_res[foi_idx],
                        smooth_index=feats.index(feature),
                        grid=np.array([reference_point]),
                    )[0]
                except Exception as e:
                    splines.loc[mask, "ratio"] = np.nan
                    warnings.warn(
                        f"Could not compute reference value for feature '{feature}' "
                        f"at reference point '{reference_point}': {e}. ",
                        stacklevel=1,
                    )
                    continue
            splines.loc[mask, "ratio"] = subset_effect.values / reference_value

    return splines


def smooth_term_variance_contributions(
    gam_res: GLMGamResults,
    X: pd.DataFrame,
    y: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    Calculate variance explained by each smooth term using fitted values decomposition.

    Parameters
    ----------
    gam_res : GLMGamResults
        The fitted GLMGam model results.
    X : pd.DataFrame
        The original feature data.
    y : np.ndarray
        The target variable.
    Returns
    -------
    Dict[str, Dict[str, float]]
        Dictionary with variance contributions for each smooth term.
        Contains both absolute variance and proportion of total variance.
    """

    # Calculate total variance in the response
    total_var = np.var(y, ddof=1)

    # Dictionary to store results
    contributions = {}

    # Process each smooth term
    smoother = gam_res.model.smoother
    features = gam_res.model.smoother.variable_names[:-1]  # exclude response variable
    n_smooths = len(smoother.smoothers)

    for smooth_idx in range(n_smooths):
        # Get the feature name
        feature_name = features[smooth_idx]

        # Get the feature data
        feature_data = X[feature_name].values

        # Get fitted values for this smooth term
        smooth_fitted = get_smooth_term_fitted_values(gam_res, smooth_idx, feature_data)

        # Calculate variance contribution
        smooth_var = np.var(smooth_fitted, ddof=1)
        smooth_var_prop = smooth_var / total_var

        # Store results
        contributions[feature_name] = {
            "variance_absolute": smooth_var,
            "variance_proportion": smooth_var_prop,
            "variance_percentage": smooth_var_prop * 100,
        }

    return contributions
