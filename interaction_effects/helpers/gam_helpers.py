"""
This module provides helper functions for working with Generalized Additive Models
(GAMs) from the `statsmodels` library.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from statsmodels.gam.generalized_additive_model import GLMGamResults


def get_partial_values(
    gam_res: GLMGamResults,
    smooth_index: int,
    grid: np.ndarray,
    include_constant: bool = False,
    return_se: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """
    Get the partial values for a given smooth index and grid of values.

    Parameters
    ----------
    gam_res : sm_gam.GLMGamResults
        The fitted GLMGam model results.
    smooth_index : int
        The index of the smooth term to get the partial values for.
    grid : np.ndarray
        Grid of values where the smooth term should be evaluated.
    include_constant : bool, optional
        If True, then the estimated intercept is added to the prediction
        and its standard errors. Default is False.
    return_se : bool, optional
        If True, then the standard errors of the partial values are returned as well.
        Default is False.

    Returns
    -------
    np.ndarray | Tuple[np.ndarray, np.ndarray]
        The partial values for the smooth term at the specified grid points.
        If return_se is True, a tuple (partial values, standard errors) is returned.
    """
    # Get the smoother object for this smooth term
    smoother = gam_res.model.smoother
    smooth_term = smoother.smoothers[smooth_index]

    # Create basis functions for the evaluation points
    # We need to transform the eval_points into the appropriate basis representation
    # This requires accessing the underlying basis expansion method of the smooth term
    eval_basis = smooth_term.transform(grid)

    # Get parameter indices for this smooth term
    mask = smoother.mask[smooth_index]
    start_idx = gam_res.model.k_exog_linear
    idx = start_idx + np.nonzero(mask)[0]

    # Handle the constant term if requested
    const_idx = gam_res.model.data.const_idx
    if include_constant and const_idx is not None:
        # Create a design matrix with a column of ones for the intercept
        # and the basis functions for the evaluation points
        ones = np.ones((len(grid), 1))
        design_matrix = np.hstack((ones, eval_basis))
        param_indices = np.concatenate(([const_idx], idx))
    else:
        design_matrix = eval_basis
        param_indices = idx

    # Calculate the partial prediction
    params_subset = gam_res.params.iloc[param_indices]
    linpred = np.dot(design_matrix, params_subset)

    # Calculate the standard errors if requested
    if return_se:
        partial_cov_params = gam_res.cov_params(column=param_indices)
        var = (design_matrix * np.dot(partial_cov_params, design_matrix.T).T).sum(1)
        se = np.sqrt(var)

        return linpred, se

    return linpred


def test_feature_significance(
    gam_res: GLMGamResults, feature_prefix: str
) -> Tuple[float, float]:
    """
    Test significance of the spline term for a feature in a GAM.

    This function performs an F-test to check if the coefficients of the spline terms
    for a specific feature are significantly different from zero. It constructs a
    restriction matrix to test the null hypothesis that all coefficients for the feature
    are equal to zero.

    Parameters
    ----------
    gam_res : GLMGamResults
        The fitted GLMGam model results.
    feature_prefix : str
        The prefix of the feature for which to test significance (e.g., "x3_s").
    """
    # Get parameter names that match the feature
    param_names = gam_res.params.index
    feature_params = [name for name in param_names if name.startswith(feature_prefix)]

    if not feature_params:
        return None, None

    # Get indices of these parameters
    param_indices = [list(param_names).index(name) for name in feature_params]

    # Create restriction matrix (test that all coefficients = 0)
    k = len(param_indices)
    R = np.zeros((k, len(gam_res.params)))
    for i, idx in enumerate(param_indices):
        R[i, idx] = 1

    # Perform F-test
    f_stat, p_value = gam_res.f_test(R).fvalue, gam_res.f_test(R).pvalue

    return f_stat, p_value


def get_ftest_pvalues(
    gam_list: List[GLMGamResults], intervals: List[str]
) -> pd.DataFrame:
    """
    Extract F-test p-values for each feature from the GAM results.

    Parameters
    ----------
    gam_list : List[GLMGamResults]
        List of fitted GLMGam model results.
    intervals : List[str]
        List of intervals corresponding to each GAM result.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the F-statistic and p-value for each feature
        across the GAM results.
    """
    results = pd.DataFrame()
    for i, gam_res in enumerate(gam_list):
        features = [
            gam_res.model.smoother.smoothers[i].variable_name
            for i in range(gam_res.model.smoother.k_variables)
        ]
        for feature in features:
            f_stat, p_val = test_feature_significance(gam_res, feature + "_s")
            results = pd.concat(
                [
                    results,
                    pd.DataFrame(
                        {
                            "interacting_feature.name": [feature],
                            "f_stat": [f_stat],
                            "p_value": [p_val],
                            "FOI.interval": [intervals[i]],
                        }
                    ),
                ],
                ignore_index=True,
            )

    return results


def get_smooth_term_fitted_values(
    gam_res: GLMGamResults, smooth_index: int, X: np.ndarray
) -> np.ndarray:
    """
    Get fitted values for a specific smooth term using the original data points.

    Parameters
    ----------
    gam_res : GLMGamResults
        The fitted GLMGam model results.
    smooth_index : int
        The index of the smooth term.
    X : np.ndarray
        The original data points for this feature.

    Returns
    -------
    np.ndarray
        Fitted values for this smooth term at the original data points.
    """
    # Get the smoother object for this smooth term
    smoother = gam_res.model.smoother
    smooth_term = smoother.smoothers[smooth_index]

    # Create basis functions for the original data points
    eval_basis = smooth_term.transform(X)

    # Get parameter indices for this smooth term
    mask = smoother.mask[smooth_index]
    start_idx = gam_res.model.k_exog_linear
    idx = start_idx + np.nonzero(mask)[0]

    # Get the coefficients for this smooth term
    params_subset = gam_res.params.iloc[idx]

    # Calculate fitted values (partial predictions)
    fitted_values = np.dot(eval_basis, params_subset)

    return fitted_values
