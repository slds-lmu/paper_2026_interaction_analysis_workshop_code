"""
This module provides functions to evaluate machine learning models.
"""

from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


def evaluate_model(
    model: BaseEstimator,
    datasets: Dict[str, Tuple[pd.DataFrame, pd.Series]],
    metrics: Dict[str, Callable[[pd.Series, pd.Series], float]],
) -> Dict[str, List[float]]:
    """
    Evaluate model on multiple datasets using specified metrics.

    Parameters
    ----------
    model : BaseEstimator
        Trained model.
    datasets : Dict[str, Tuple[pd.DataFrame, pd.Series]]
        Dictionary where keys are dataset names and values are tuples of (X, y).
    metrics : Dict[str, Callable[[pd.Series, pd.Series], float]]
        Dictionary where keys are metric names and values are functions that take
        true and predicted values and return a float.

    Returns
    -------
    Dict[str, List[float]]
        Dictionary containing model evaluation metrics.
    """
    metric_dict = {}

    for dataset_name, (X, y_true) in datasets.items():
        y_pred = model.predict(X)

        for metric_name, metric_func in metrics.items():
            key = f"{metric_name}_{dataset_name}"
            metric_dict[key] = [metric_func(y_true, y_pred)]

    return metric_dict


def empty_metric_dict(
    datasets: Dict[str, Tuple[pd.DataFrame, pd.Series]],
    metrics: Dict[str, Callable[[pd.Series, pd.Series], float]],
) -> Dict[str, List[float]]:
    """
    Return empty dictionary with keys for model evaluation metrics.
    """
    metric_dict = {}

    for dataset_name, _ in datasets.items():
        for metric_name, _ in metrics.items():
            key = f"{metric_name}_{dataset_name}"
            metric_dict[key] = [np.nan]

    return metric_dict
