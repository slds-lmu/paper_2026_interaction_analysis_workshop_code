"""
This module contains functions to fit linear models on local effects.
"""

from typing import List

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import OLS

from interaction_effects.feature_effects import LocalEffects


def fit_single_lm_on_local_effects(local_effects: LocalEffects, X: pd.DataFrame) -> OLS:
    """
    Fit a single linear model on the local effects.

    This function is used to model the local effects of a feature on the target variable
    using a linear model. The local effects are provided as input, and the function fits
    a linear model using all features except the feature of interest (FOI) without
    interaction terms.

    Parameters
    ----------
    local_effects : LocalEffects
        The local effects object containing the local effects data.
    X : pd.DataFrame
        The input data used to calculate local effects.

    Returns
    -------
    OLS
        The fitted linear model.
    """
    feats = [col for col in X.columns if col != local_effects.feature]
    X_le = X.copy()
    X_le["LE"] = np.nansum(local_effects.LE, axis=1)

    # Fit a linear model excluding the feature of interest
    formula = f"LE ~ {'+'.join(feats)}"
    model = smf.ols(formula, data=X_le).fit()

    return model


def fit_lm_on_local_effects_per_interval(
    local_effects: LocalEffects, X: pd.DataFrame
) -> List[OLS]:
    """
    Fit a linear model on the local effects for each interval.

    This function is used to model the local effects of a feature on the target variable
    using a linear model. The local effects are provided as input, and the function fits
    a linear model for each interval of the feature of interest (FOI) using all other
    features without interaction terms.

    Parameters
    ----------
    local_effects : LocalEffects
        The local effects object containing the local effects data.
    X : pd.DataFrame
        The input data used to calculate local effects.

    Returns
    -------
    List[OLS]
        A list of fitted linear models for each interval.
    """
    n_intervals = len(local_effects.interval_centers)
    models = []

    for i in range(n_intervals):
        feats = [col for col in X.columns if col not in [local_effects.feature]]
        X_le = X.copy()
        X_le[f"LE_{i}"] = local_effects.LE[:, i]
        X_le = X_le[X_le[f"LE_{i}"].notna()]

        # Fit a linear model excluding the feature of interest
        formula = f"LE_{i} ~ {'+'.join(feats)}"
        model = smf.ols(formula, data=X_le).fit()

        models.append(model)

    return models
