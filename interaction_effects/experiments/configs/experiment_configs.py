"""
This module defines the specific experiment setting configurations I-IV for the
simulation experiments.
"""

from typing import Dict, Literal

import numpy as np

from interaction_effects.experiments.configs.base_config import ExperimentConfig
from interaction_effects.groundtruths import Formula, FormulaGroundtruth

ExperimentType = Literal[
    "twoway_indep",
    "twoway_corr",
    "higher_order_simple",
    "higher_order_complex",
]


def mixed_2way_func(X: np.ndarray) -> np.ndarray:
    return (
        3 * X[:, 0]
        + X[:, 1]
        + X[:, 2]
        + X[:, 3]
        + X[:, 4]
        + X[:, 5]
        + X[:, 0] * X[:, 1]
        + X[:, 0] * np.exp(X[:, 2])
        + X[:, 0] ** 2 * X[:, 3]
        + X[:, 0] ** 2 * np.log(np.abs(X[:, 4]) + 1 + 1e-10)
        + np.sin(np.pi * X[:, 0] * X[:, 5])
    )


mixed_2way_formula = Formula(
    formula=mixed_2way_func,
    string=(
        "3x_1 + x_2 + x_3 + x_4 + x_5 + x_6 + x_1 x_2 + x_1 exp(x_3) + x_1^2 x_4 "
        "+ x_1^2 \\log(|x_5| + 1 + 1e-10) + sin(\\pi x_1 x_6)"
    ),
)



def higher_order_simple_func(X: np.ndarray) -> np.ndarray:
    return mixed_2way_func(X) + X[:, 0] * X[:, 1] * X[:, 2]


higher_order_simple_formula = Formula(
    formula=higher_order_simple_func,
    string=(mixed_2way_formula.string + " + x_1 x_2 x_3"),
)


def higher_order_complex_func(X: np.ndarray) -> np.ndarray:
    return (
        mixed_2way_func(X)
        + X[:, 0] * X[:, 1] * X[:, 2]
        + np.cos(np.pi * X[:, 0] * X[:, 1] * X[:, 3])
        + X[:, 0] ** 2 * X[:, 4] * X[:, 5] ** 2
    )


higher_order_complex_formula = Formula(
    formula=higher_order_complex_func,
    string=(
        mixed_2way_formula.string
        + " + x_1 x_2 x_3 + cos(\\pi x_1 x_2 x_4) + x_1^2 x_5 x_6^2"
    ),
)


# experiment setting I
TWOWAY_INDEP_CONFIG = ExperimentConfig(
    name="twoway_indep",
    models=[
        "Perfect",
        "GAM-specified",
        "XGBoost-specified",
        "XGBoost-full",
        "SVM",
    ],
    models_baseline=["RandomForest"],
    groundtruth=FormulaGroundtruth(
        formula=mixed_2way_formula,
        marginal_distributions=[("uniform", (-1, 1))] * 9,
        correlation_matrix=None,
        feature_names=[f"x_{i}" for i in range(1, 10)],
    ),
    interaction_constraints="[[0,1],[0,2],[0,3],[0,4],[0,5]]",
    n_train=1000,
    n_val=1000,
    n_test=10000,
    snr=5.0,
    tuning_trials=200,
    repetitions=30,
)



# experiment setting II
TWOWAY_CORR_CONFIG = ExperimentConfig(
    name="twoway_corr",
    models=[
        "Perfect",
        "GAM-specified",
        "XGBoost-specified",
        "XGBoost-full",
        "SVM",
    ],
    models_baseline=["RandomForest"],
    groundtruth=FormulaGroundtruth(
        formula=mixed_2way_formula,
        marginal_distributions=[("uniform", (-1, 1))] * 9,
        correlation_matrix=np.array(  # correlations almost preserved
            [
                [1.00, 0.30, 0.55, 0.85, 0.00, 0.00, 0.85, 0.00, 0.00],
                [0.30, 1.00, 0.20, 0.30, 0.00, 0.00, 0.30, 0.00, 0.00],
                [0.55, 0.20, 1.00, 0.50, 0.00, 0.00, 0.50, 0.00, 0.00],
                [0.85, 0.30, 0.50, 1.00, 0.00, 0.00, 0.80, 0.00, 0.00],
                [0.00, 0.00, 0.00, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00],
                [0.00, 0.00, 0.00, 0.00, 0.00, 1.00, 0.00, 0.00, 0.00],
                [0.85, 0.30, 0.50, 0.80, 0.00, 0.00, 1.00, 0.00, 0.00],
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00, 0.00],
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00],
            ]
        ),
        feature_names=[f"x_{i}" for i in range(1, 10)],
    ),
    interaction_constraints="[[0,1],[0,2],[0,3],[0,4],[0,5]]",
    n_train=1000,
    n_test=10000,
    n_val=1000,
    snr=5.0,
    tuning_trials=200,
    repetitions=30,
)


# experiment setting III
HIGHER_ORDER_SIMPLE_CONFIG = ExperimentConfig(
    name="higher_order_simple",
    models=[
        "Perfect",
        "GAM-specified",
        "XGBoost-specified",
        "XGBoost-full",
        "SVM",
    ],
    models_baseline=["RandomForest"],
    groundtruth=FormulaGroundtruth(
        formula=higher_order_simple_formula,
        marginal_distributions=[("uniform", (-1, 1))] * 9,
        correlation_matrix=None,
        feature_names=[f"x_{i}" for i in range(1, 10)],
    ),
    interaction_constraints="[[0,1,2],[0,3],[0,4],[0,5]]",
    n_train=1000,
    n_test=10000,
    n_val=1000,
    snr=5.0,
    tuning_trials=200,
    repetitions=30,
)


# experiment setting IV
HIGHER_ORDER_COMPLEX_CONFIG = ExperimentConfig(
    name="higher_order_complex",
    models=[
        "Perfect",
        "GAM-specified",
        "XGBoost-specified",
        "XGBoost-full",
        "SVM",
    ],
    models_baseline=["RandomForest"],
    groundtruth=FormulaGroundtruth(
        formula=higher_order_complex_formula,
        marginal_distributions=[("uniform", (-1, 1))] * 9,
        correlation_matrix=None,
        feature_names=[f"x_{i}" for i in range(1, 10)],
    ),
    interaction_constraints="[[0,1,2],[0,1,3],[0,4,5]]",
    n_train=1000,
    n_test=10000,
    n_val=1000,
    snr=5.0,
    tuning_trials=200,
    repetitions=30,
)


# dictionary to map experiment names to their configurations
EXPERIMENT_DICT: Dict[ExperimentType, ExperimentConfig] = {
    "twoway_indep": TWOWAY_INDEP_CONFIG,
    "twoway_corr": TWOWAY_CORR_CONFIG,
    "higher_order_simple": HIGHER_ORDER_SIMPLE_CONFIG,
    "higher_order_complex": HIGHER_ORDER_COMPLEX_CONFIG,
}
