"""
This module defines functions for hyperparameter optimization and model training.
"""

import ast
import os
from itertools import combinations
from pathlib import Path

import optuna
import pandas as pd
from pygam import LinearGAM, s, te
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.svm import SVR
from xgboost import XGBRegressor

from interaction_effects.data_generation import generate_data
from interaction_effects.experiments.configs.base_config import ExperimentRun


def map_modelname_to_estimator(
    model_name: str, interaction_constraints: str
) -> BaseEstimator:
    if model_name == "XGBoost-full":
        return XGBRegressor(random_state=42)
    if model_name == "XGBoost-specified":
        return XGBRegressor(
            interaction_constraints=interaction_constraints,
            random_state=42,
        )
    if model_name == "SVM":
        return SVR(kernel="rbf")
    if model_name == "RandomForest":
        return RandomForestRegressor(random_state=42)
    if model_name == "GAM-specified":
        return GAM(interaction_constraints=interaction_constraints)
    raise NotImplementedError(f"Base estimator {model_name} not implemented.")


def suggested_hps_for_model(model: BaseEstimator, trial: optuna.trial.Trial) -> dict:
    if isinstance(model, XGBRegressor):
        return _suggest_hps_xgboost(trial)
    if isinstance(model, SVR):
        return _suggest_hps_svm(trial)
    if isinstance(model, GAM):
        return _suggest_hps_gam(trial)
    raise NotImplementedError(f"HPO for model {model} not implemented.")


def _suggest_hps_xgboost(trial: optuna.trial.Trial):
    # using the values from https://www.jmlr.org/papers/v20/18-444.html
    hyperparams = {
        "n_estimators": trial.suggest_int("n_estimators", 920, 4550),
        "max_depth": trial.suggest_int("max_depth", 5, 14),
        "learning_rate": trial.suggest_float("learning_rate", 0.002, 0.355, log=True),
        "subsample": trial.suggest_float("subsample", 0.545, 0.958),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1.295, 6.984, log=True
        ),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.419, 0.864),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.335, 0.886),
        "lambda": trial.suggest_float("lambda", 0.008, 29.755, log=True),
        "alpha": trial.suggest_float("alpha", 0.002, 6.105, log=True),
    }

    return hyperparams


def _suggest_hps_svm(trial: optuna.trial.Trial):
    # using the values from https://www.jmlr.org/papers/v20/18-444.html
    hyperparams = {
        "C": trial.suggest_float("C", 0.002, 920, log=True),
        "gamma": trial.suggest_float("gamma", 0.003, 18, log=True),
    }

    return hyperparams


def _suggest_hps_gam(trial: optuna.trial.Trial):
    hyperparams = {
        "n_bases": trial.suggest_int("n_bases", 5, 50),
        "lam": trial.suggest_float("lam", 1e-3, 1e3, log=True),
    }

    return hyperparams


def _objective(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    trial: optuna.trial.Trial,
) -> float:
    """
    Objective function for hyperparameter optimization.
    """
    hyperparams = suggested_hps_for_model(model, trial)
    model.set_params(**hyperparams)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    # tune w.r.t. mean squared error
    score = mean_squared_error(y_val, y_pred)

    return score


def optimize(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int,
    study_name: str,
    storage_name: Path,
) -> optuna.study.Study:
    """
    Optimize hyperparameters of a model using Optuna.

    Parameters
    ----------
    model : BaseEstimator
        Model to optimize.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.
    X_val : pd.DataFrame
        Validation features.
    y_val : pd.Series
        Validation labels.
    n_trials : int
        Number of trials.
    study_name : str
        Name of the optuna study.
    storage_name : Path
        Optuna storage name.

    Returns
    -------
    optuna.study.Study
        Optuna optimization study.
    """
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    sampler = optuna.samplers.TPESampler(seed=42)

    study = optuna.create_study(
        sampler=sampler,
        storage=storage_name,
        study_name=study_name,
        direction="minimize",
        load_if_exists=False,
    )

    def objective(trial: optuna.trial.Trial):
        return _objective(model, X_train, y_train, X_val, y_val, trial)

    study.optimize(objective, n_trials=n_trials, catch=(RuntimeError,))

    return study


def initialize_model(
    run: ExperimentRun,
    experiment_dir: Path,
) -> BaseEstimator:
    """Initialize model with hyperparameters (tuned or default).

    This function initializes a model with hyperparameters. If the role is
    "main" (not "baseline"), the function will either load the best hyperparameters
    from a tuning study (if exists) or run a new tuning study (if the study does not
    exist). The function will then set the hyperparameters of the model and return it.
    For "baseline" models or perfect (=groundtruth) models, it will use the default
    hyperparameters of the estimator.

    Parameters
    ----------
    run : ExperimentRun
        The experiment run configuration containing model name, role, groundtruth,
        training size, and SNR.
    experiment_dir : Path
        Directory to save tuning studies and results.

    Returns
    -------
    BaseEstimator
        Initialized model.
    """
    if run.model == "Perfect":
        return run.groundtruth

    model: BaseEstimator = map_modelname_to_estimator(
        run.model, interaction_constraints=run.interaction_constraints
    )

    # for baseline and perfect models, use default hyperparameters
    if run.role == "baseline":
        return model

    # for main models, either load best hyperparameters or run tuning study
    elif run.role == "main":
        os.makedirs(experiment_dir / "tuning_studies", exist_ok=True)
        study_name = f"study_{run.model}"
        storage_name = f"sqlite:///{experiment_dir}/tuning_studies/{run.model}.db"
        try:
            model_params = optuna.load_study(
                study_name=study_name,
                storage=storage_name,
            ).best_params
        except KeyError as e:
            if str(e) == "'Record does not exist.'":
                X_tuning_train, y_tuning_train, X_tuning_val, y_tuning_val = (
                    generate_data(
                        groundtruth=run.groundtruth,
                        n_train=run.n_train,
                        n_test=run.n_val,
                        snr=run.snr,
                        seed=999,
                    )
                )
                model_params = optimize(
                    model=model,
                    X_train=X_tuning_train,
                    y_train=y_tuning_train,
                    X_val=X_tuning_val,
                    y_val=y_tuning_val,
                    n_trials=run.tuning_trials,
                    study_name=study_name,
                    storage_name=storage_name,
                ).best_params
            else:
                raise

        model.set_params(**model_params)

        return model


class GAM(BaseEstimator, RegressorMixin):
    """
    GAM from pyGAM compatible with sklearn API that automatically creates spline terms
    for all main effects and specified interaction groups.

    Parameters
    ----------
    interaction_constraints : str or list, default=None
        Interaction constraints similar to XGBoost format.
        Can be:
        - None: Only main effects (no interactions)
        - String: e.g., '[[0, 2], [1, 3, 4], [5, 6]]'
        - List: e.g., [[0, 2], [1, 3, 4], [5, 6]]
        Each sublist defines a group of features that can interact with each other.
        All pairwise and higher-order interactions within each group will be created.
    n_bases : int, default=25
        Total number of basis functions to target for each term.
        For k-way interactions, uses n_bases^(1/k) splines per feature.
    lam : float, default=0.6
        Smoothing parameter.
    max_iter : int, default=1000
        Maximum number of iterations for the solver.

    Example
    -------
    ```python
    # Only main effects
    gam = GAM()

    # Features 0,2 can interact; features 1,3,4 can interact; features 5,6 can interact
    gam = GAM(interactions='[[0, 2], [1, 3, 4], [5, 6]]')

    # Same as above using list format
    gam = GAM(interactions=[[0, 2], [1, 3, 4], [5, 6]])

    gam.fit(X_train, y_train)
    predictions = gam.predict(X_test)
    ```
    """

    def __init__(
        self,
        interaction_constraints=None,
        n_bases: int = 25,
        lam: float = 0.6,
        max_iter: int = 1000,
    ):
        if n_bases < 4:
            raise ValueError("n_bases must be >= 4")

        self.interaction_constraints = interaction_constraints
        self.n_bases = n_bases
        self.lam = lam
        self.max_iter = max_iter
        self._is_fitted__ = False

    def _parse_interactions(self, interaction_constraints):
        """Parse interaction constraints from string or list format."""
        if interaction_constraints is None:
            return []

        if isinstance(interaction_constraints, str):
            try:
                # Parse string representation of list
                parsed = ast.literal_eval(interaction_constraints)
                if not isinstance(parsed, list):
                    raise ValueError(
                        "Interactions string must represent a list of lists"
                    )
                return parsed
            except (ValueError, SyntaxError) as e:
                raise ValueError("Invalid interactions string format.") from e

        elif isinstance(interaction_constraints, list):
            return interaction_constraints

        else:
            raise ValueError(
                "interaction_constraints must be None, a string, or a list"
            )

    def _validate_interactions(self, interaction_groups, n_features):
        """Validate that interaction groups are properly formatted and within bounds."""
        for i, group in enumerate(interaction_groups):
            if not isinstance(group, (list, tuple)):
                raise ValueError(f"Interaction group {i} must be a list or tuple")

            if len(group) < 2:
                raise ValueError(
                    f"Interaction group {i} must contain at least 2 features"
                )

            for feature_idx in group:
                if not isinstance(feature_idx, int):
                    raise ValueError(
                        "Feature indices must be integers, "
                        f"got {type(feature_idx)} in group {i}"
                    )

                if feature_idx < 0 or feature_idx >= n_features:
                    raise ValueError(
                        f"Feature index {feature_idx} in group {i} is out of bounds "
                        f"for {n_features} features"
                    )

    def _get_n_splines(self, order: int) -> int:
        """
        Calculate number of splines per feature for a given interaction order.

        Uses the order-th root of n_bases to maintain consistent total basis
        functions across different interaction orders.
        """
        return max(4, round(self.n_bases ** (1 / order)))

    def _generate_terms(self, n_features: int):
        """Generate spline terms for all features and their interactions."""
        interaction_groups = self._parse_interactions(self.interaction_constraints)
        self._validate_interactions(interaction_groups, n_features)

        gam_term = None
        added_terms = set()  # To track added interaction terms

        # Add main effects (spline terms for each feature)
        n_splines_main = self._get_n_splines(1)
        for feature in range(n_features):
            term = s(feature, n_splines=n_splines_main, lam=self.lam)
            gam_term = term if gam_term is None else gam_term + term

        # Add interaction terms for each group
        for group in interaction_groups:
            # Generate all possible interactions within this group
            max_order = len(group)

            for order in range(2, max_order + 1):
                n_splines_interaction = self._get_n_splines(order)

                # Generate all combinations of 'order' features from this group
                for feature_subset in combinations(group, order):
                    term_key = tuple(sorted(feature_subset))

                    # Only add if this interaction hasn't been added before
                    if term_key not in added_terms:
                        term = te(
                            *feature_subset,
                            n_splines=n_splines_interaction,
                            lam=self.lam,
                        )
                        gam_term = term if gam_term is None else gam_term + term
                        added_terms.add(term_key)

        return gam_term

    def fit(self, X, y):
        """
        Fit the GAM model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data
        y : array-like of shape (n_samples,)
            Target values

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        n_features = X.shape[1]
        terms = self._generate_terms(n_features)
        self.model = LinearGAM(terms, max_iter=self.max_iter)
        self.model.fit(X, y)
        self._is_fitted__ = True

        return self

    def predict(self, X):
        """
        Make predictions using the fitted GAM model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y : array-like of shape (n_samples,)
            The predicted values.
        """
        if not self._is_fitted__:
            raise ValueError("Model must be fitted before making predictions.")
        return self.model.predict(X)

    def __sklearn_is_fitted__(self):
        """Required for sklearn compatibility."""
        return self._is_fitted__
