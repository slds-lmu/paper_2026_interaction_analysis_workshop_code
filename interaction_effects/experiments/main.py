"""
Entry point for running simulation experiments.

This script sets up the experiment environment, configures logging, and runs the
specified experiment runs in parallel. The experiment configuration is specified
as a command-line argument.

Example usage:
```
poetry run run_experiment --experiment twoway_indep
```
This runs the `twoway_indep` experiment as specified in the `EXPERIMENT_DICT`.
The results are saved in a directory named after the experiment under the `results`
directory. The logging output is saved in a `logs` subdirectory within the experiment
directory.
"""

import argparse
import json
import logging
import os
from multiprocessing import Pool, cpu_count
from pathlib import Path

from interaction_effects.experiments.configs.base_config import (
    experiment_config_to_dict,
    experiment_config_to_runs,
)
from interaction_effects.experiments.configs.experiment_configs import EXPERIMENT_DICT
from interaction_effects.experiments.logging import (
    configure_worker_logger,
    setup_logger,
)
from interaction_effects.experiments.run_experiment import run_experiment

# parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--experiment", required=True)
parser.add_argument("--output_dir", default="results")
args = parser.parse_args()


def main():
    # create output directory for experiment
    experiment_dir = Path(args.output_dir) / args.experiment
    if not experiment_dir.exists():
        os.makedirs(experiment_dir)
    else:
        raise FileExistsError(
            f"Experiment directory {experiment_dir} already exists. "
            "Please use a different experiment name or delete the existing directory."
        )

    # create logging directory and setup logger
    logging_dir = experiment_dir / "logs"
    os.makedirs(logging_dir, exist_ok=True)
    log_queue, log_listener = setup_logger(logging_dir / "experiment.log")

    # get experiment config
    experiment_config = EXPERIMENT_DICT.get(args.experiment)

    # log experiment details
    with open(logging_dir / "config.json", "w") as f:
        json.dump(experiment_config_to_dict(experiment_config), f, indent=4)

    logging.info("Setup complete. Starting experiments...")

    # parallelize runs within the experiment
    experiment_runs = experiment_config_to_runs(experiment_config)
    num_processes = min(len(experiment_runs), cpu_count())

    # run experiments
    with Pool(
        processes=num_processes,
        initializer=configure_worker_logger,
        initargs=(log_queue,),
    ) as pool:
        pool.starmap(
            run_experiment,
            [(run, experiment_dir) for run in experiment_runs],
        )

    log_listener.stop()


if __name__ == "__main__":
    main()
