"""
This module defines helper functions for working with linear models.
"""

from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

from interaction_effects.helpers.general import cumulative_integration


def get_coefficient_data(models: List[OLS]) -> Dict[str, List[float]]:
    """
    Get the coefficients from a list of fitted linear models.

    Parameters
    ----------
    models : List[OLS]
        A list of fitted linear models.

    Returns
    -------
    Dict[str, List[float]]
        A dictionary containing the coefficients of the models
        with the feature names as keys and the coefficients as values.
    """
    coefficients = [model.params for model in models]
    coef_data = pd.DataFrame(coefficients).to_dict(orient="list")

    return coef_data


def cumulate_coefficients(
    coefficients: Dict[str, np.ndarray],
    interval_centers: List[float],
    center: bool = True,
) -> pd.DataFrame:
    interaction_data = pd.DataFrame({"interval_centers": interval_centers})
    for feature in coefficients.keys():
        y = cumulative_integration(interval_centers, coefficients[feature])
        if center:
            y = y - np.mean(y)
        interaction_data[feature] = y

    return interaction_data
