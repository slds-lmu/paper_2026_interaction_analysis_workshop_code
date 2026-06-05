"""
This module defines the base configuration classes and types for the simulation
experiments.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal

from interaction_effects.groundtruths import Groundtruth

ModelType = Literal[
    "Perfect",
    "GAM-specified",
    "XGBoost-specified",
    "XGBoost-full",
    "SVM",
    "RandomForest",
]


@dataclass
class ExperimentConfig:
    name: str
    models: List[ModelType]
    models_baseline: List[ModelType]
    groundtruth: Groundtruth
    interaction_constraints: str
    n_train: int
    n_val: int
    n_test: int
    snr: float
    tuning_trials: int
    repetitions: int


@dataclass
class ExperimentRun:
    experiment_name: str
    model: ModelType
    role: Literal["baseline", "main"]
    groundtruth: Groundtruth
    interaction_constraints: str
    n_train: int
    n_val: int
    n_test: int
    snr: float
    tuning_trials: int
    repetitions: int


def experiment_config_to_dict(config: ExperimentConfig) -> Dict[str, Any]:
    """
    Convert an ExperimentConfig instance to a dictionary.

    Parameters
    ----------
    config : ExperimentConfig
        The experiment configuration to convert.

    Returns
    -------
    Dict
        A dictionary representation of the experiment configuration.
    """
    return {
        "name": config.name,
        "models": config.models,
        "models_baseline": config.models_baseline,
        "groundtruth": config.groundtruth.to_dict(),
        "interaction_constraints": config.interaction_constraints,
        "n_train": config.n_train,
        "n_val": config.n_val,
        "n_test": config.n_test,
        "snr": config.snr,
        "tuning_trials": config.tuning_trials,
        "repetitions": config.repetitions,
    }


def experiment_config_to_runs(config: ExperimentConfig)-> List[ExperimentRun]:
    """
    Convert an ExperimentConfig instance to a list of ExperimentRun instances.

    Parameters
    ----------
    config : ExperimentConfig
        The experiment configuration to convert.

    Returns
    -------
    List[ExperimentRun]
        A list of ExperimentRun instances derived from the configuration.
    """
    runs = []
    for model in config.models:
        runs.append(
            ExperimentRun(
                experiment_name=config.name,
                model=model,
                role="main",
                groundtruth=config.groundtruth,
                interaction_constraints=config.interaction_constraints,
                n_train=config.n_train,
                n_val=config.n_val,
                n_test=config.n_test,
                snr=config.snr,
                tuning_trials=config.tuning_trials,
                repetitions=config.repetitions,
            )
        )
    for model in config.models_baseline:
        runs.append(
            ExperimentRun(
                experiment_name=config.name,
                model=model,
                role="baseline",
                groundtruth=config.groundtruth,
                interaction_constraints=config.interaction_constraints,
                n_train=config.n_train,
                n_val=config.n_val,
                n_test=config.n_test,
                snr=config.snr,
                tuning_trials=config.tuning_trials,
                repetitions=config.repetitions,
            )
        )
    return runs
