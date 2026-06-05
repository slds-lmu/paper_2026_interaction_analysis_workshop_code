"""
This module defines functions for saving results to a database.
"""

from pathlib import Path
from time import sleep
from typing import Dict, Literal

import joblib
import pandas as pd
from sqlalchemy import Engine

from interaction_effects.experiments.configs.base_config import ExperimentRun


def save_results(
    results: Dict[str, float],
    result_type: Literal[
        "model_results",
        "interaction_significance",
        "interaction_categorization",
        "goodness_of_fit",
    ],
    conn: Engine,
    run: ExperimentRun,
    repetition: int,
    number_of_entries: int = 1,
    max_retries: int = 10,
    retry_delay: float = 0.1,
) -> bool:
    """
    Save model results to database.

    Parameters
    ----------
    results : Dict[str, float]
        Dictionary of results.
    result_type : str
        Type of results to save.
    conn : Engine
        SQLAlchemy engine for results database.
    run : ExperimentRun
        The experiment run configuration.
    repetition : int
        The repetition number of the experiment run.
    number_of_entries: int, optional
        Number of entries to save, by default 1
    max_retries : int, optional
        Maximum number of retries, by default 10
    retry_delay : float, optional
        Delay between retries, by default 0.1

    Returns
    -------
    bool
        True if results were saved successfully.
    """
    df_result = pd.DataFrame(
        {
            "experiment_name": [run.experiment_name] * number_of_entries,
            "model": [run.model] * number_of_entries,
            "repetition": [repetition] * number_of_entries,
        }
        | results
    )

    for attempt in range(max_retries):
        try:
            df_result.to_sql(
                result_type,
                con=conn,
                if_exists="append",
            )
            return True
        except Exception as e:
            if attempt == max_retries - 1:
                raise Exception(
                    f"Failed to save results after {max_retries} attempts."
                ) from e
            sleep(retry_delay * (2**attempt))  # Exponential backoff


def dump_explainer(explainer, name: str, experiment_dir: Path):
    """
    Dump explainer to disk.

    Parameters
    ----------
    explainer : object
        The explainer object to save.
    name : str
        Name of the explainer, used for the filename.
    experiment_dir : Path
        Directory where the explainer will be saved.
    """
    safe_components = {}
    for attribute in explainer.__dict__.keys():
        if not attribute.startswith("_"):
            safe_components[attribute] = explainer.__dict__[attribute]
    joblib.dump(
        safe_components, f"{experiment_dir}/explainer/{name}.joblib"
    )
