"""
This module contains classes for defining specific groundtruths.
"""

from typing import Callable, List, Tuple

import numpy as np
import pandas as pd

from interaction_effects.data_generation import DistributionType, Groundtruth


class Formula:
    formula: Callable
    string: str

    def __init__(self, formula: Callable, string: str = None):
        """
        Parameters
        ----------
        formula : Callable
            A callable that takes a 2D array of shape (n_samples, n_features) and
            returns a 1D array of shape (n_samples,).
        string : str, optional
            A string representation of the formula.
        """
        self.formula = formula
        self.string = string if string is not None else "<no string representation>"


class FormulaGroundtruth(Groundtruth):
    """
    A groundtruth with a formula specified by the user.
    """

    def __init__(
        self,
        formula: Formula | Callable,
        marginal_distributions: List[Tuple[DistributionType, Tuple]],
        correlation_matrix: np.ndarray,
        feature_names: List[str] = None,
        name: str = None,
    ):
        """
        Parameters
        ----------
        formula : Formula or Callable
            A formula object with callable or a callable that defines the groundtruth.
            The callable should take a 2D array of shape (n_samples, n_features) and
            return a 1D array of shape (n_samples,).
        marginal_distributions : List[Tuple[DistributionType, Tuple]]
            List of tuples specifying the marginal distributions of the features.
        correlation_matrix : np.ndarray
            Correlation matrix of the features.
        feature_names : List[str], optional
            List of feature names. If None, feature names will be generated as
            x_1, x_2, ..., x_n.
        name : str, optional
            Name of the dataset. If None, the name will be set to the class name.
        """
        super().__init__(
            marginal_distributions, correlation_matrix, feature_names, name
        )
        if isinstance(formula, Formula):
            self.formula = formula.string
            self._formula_callable = formula.formula
        else:
            self.formula = "<no string representation>"
            self._formula_callable = formula

    def predict(self, X) -> np.ndarray:
        """
        Returns target value (y) of the groundtruth for each sample in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_features,)
            The input samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The target values.
        """
        if isinstance(X, pd.DataFrame):
            X = X.values

        # if only a single sample, add new axis
        if X.ndim == 1:
            X = X[np.newaxis, :]

        return self._formula_callable(X)


class LinearInteractionGroundtruth(Groundtruth):
    """
    A groundtruth with linear interactions specified by the formula:
    ```
    g(x) = 0.2 * x1 - 8 * x2 + np.where(x3 == 1, 16 * x2, 0) + 8 * x1 * x2
    ```
    and optionally additional noise features.
    """

    def predict(self, X) -> np.ndarray:
        """
        Returns target value (y) of the groundtruth for each sample in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The target values.
        """
        if isinstance(X, pd.DataFrame):
            X = X.values

        return (
            0.2 * X[:, 0]
            - 8 * X[:, 1]
            + np.where(X[:, 2] == 1, 16 * X[:, 1], 0)
            + 8 * X[:, 0] * X[:, 1]
        )


class NonlinearInteractionGroundtruth(Groundtruth):
    """
    A groundtruth with nonlinear interactions specified by the formula:
    ```
    g(x) = x1 + x2 + x3 + x4 + x5 + x6 +
    \tx1*x2 + x1*x3**2 + x1 * np.exp(x4) + x1*np.log(x5 + 1 + 0) + x1*np.sin(np.pi * x6)
    ```
    and optionally additional noise features.
    """

    def predict(self, X) -> np.ndarray:
        """
        Returns target value (y) of the groundtruth for each sample in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The target values.
        """
        if isinstance(X, pd.DataFrame):
            X = X.values

        return (
            X[:, 0]
            + X[:, 1]
            + X[:, 2]
            + X[:, 3]
            + X[:, 4]
            + X[:, 5]
            + X[:, 0] * X[:, 1]
            + X[:, 0] * X[:, 2] ** 2
            + X[:, 0] * np.exp(X[:, 3])
            + X[:, 0] * np.log(X[:, 4] + 1 + 1e-10)
            + X[:, 0] * np.sin(np.pi * X[:, 5])
        )
