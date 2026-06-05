"""
This module contains the main function to run a single experiment run.

It generates data, initializes and trains a model, evaluates it, and computes
interaction effects using various explainers.
It also saves the results and the explainer.
"""

import logging
import os
import traceback
from pathlib import Path

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sqlalchemy import create_engine

from interaction_effects.data_generation import generate_data
from interaction_effects.experiments.configs.base_config import ExperimentRun
from interaction_effects.experiments.model_eval import empty_metric_dict, evaluate_model
from interaction_effects.experiments.model_training import initialize_model
from interaction_effects.experiments.saving import dump_explainer, save_results
from interaction_effects.explainer import SailsExplainer


def run_experiment(run: ExperimentRun, experiment_dir: Path = None):
    """
    Run a single experiment run.

    Parameters
    ----------
    run : ExperimentRun
        The experiment run to execute.
    experiment_dir : Path, optional
        Directory to save results.
    """
    logging.info(f"Starting experiment {run.experiment_name} with model {run.model}.")

    try:
        # generate data
        for rep in range(1, run.repetitions + 1):
            logging.info(f"Repetition {rep} for model {run.model}.")

            # Generate data
            X_train, y_train, X_test, y_test = generate_data(
                groundtruth=run.groundtruth,
                n_train=run.n_train,
                n_test=run.n_test,
                snr=run.snr,
                seed=rep,
                output_format="pandas",
            )

            # initialize ML model
            model = initialize_model(run, experiment_dir)

            # try to train and evaluate model
            try:
                model.fit(X_train, y_train)
                model_metrics = evaluate_model(
                    model,
                    datasets={
                        "train": (X_train, y_train),
                        "test": (X_test, y_test),
                    },
                    metrics={
                        "MAE": mean_absolute_error,
                        "MSE": mean_squared_error,
                        "R2": r2_score,
                    },
                )
            except Exception as e:
                model_metrics = empty_metric_dict(
                    datasets={
                        "train": (X_train, y_train),
                        "test": (X_test, y_test),
                    },
                    metrics={
                        "MAE": mean_absolute_error,
                        "MSE": mean_squared_error,
                        "R2": r2_score,
                    },
                )
                logging.warning(
                    f"Training of model {run.model} (repetition: {rep}) "
                    f"failed with error:\n{e}"
                )

            # save model results
            os.makedirs(experiment_dir / "results", exist_ok=True)
            engine_model_results = create_engine(
                f"sqlite:///{experiment_dir}/results/model_evaluation.db"
            )
            save_results(
                model_metrics,
                result_type="model_results",
                conn=engine_model_results,
                run=run,
                repetition=rep,
            )

            # only continue for models where role is not "baseline"
            if run.role == "baseline":
                continue

            # initialize explainers
            n_grid_points = 20
            feature_of_interest = "x_1"
            our_explainer = SailsExplainer(
                model=model,
                X=X_train,
                feature_of_interest=feature_of_interest,
            )

            engine_interaction_results = create_engine(
                f"sqlite:///{experiment_dir}/results/interaction_results.db"
            )

            try:
                our_explainer.fit(n_grid_points=n_grid_points, grid_kind="quantile")
            except Exception as e:
                logging.warning(
                    f"Fitting of SailsExplainer failed for model {run.model}"
                    f" (repetition: {rep}) with error:\n{e}"
                )
                continue

            # store goodness-of-fit measures
            gof = our_explainer.compute_fit_measures()
            save_results(
                {k: list(v.values()) for k, v in gof.to_dict().items()},
                result_type="goodness_of_fit",
                conn=engine_interaction_results,
                run=run,
                repetition=rep,
                number_of_entries=len(gof),
            )

            # compute & store interaction significance
            _, global_significance = our_explainer.compute_interaction_significance(
                correction_strategy="all",
                correction_method="fdr_bh",
                return_result=True,
            )
            save_results(
                {k: list(v.values()) for k, v in global_significance.to_dict().items()},
                result_type="interaction_significance",
                conn=engine_interaction_results,
                run=run,
                repetition=rep,
                number_of_entries=len(global_significance),
            )

            # compute & store interaction categorization (with confidence)
            reference_point = -0.8
            var_threshold = 0.01
            categorization = our_explainer.compute_interaction_categorization(
                ratio_reference_point=reference_point,
                ratio_filter=True,
                ratio_filter_threshold=var_threshold,
                return_result=True,
            )
            save_results(
                {k: list(v.values()) for k, v in categorization.to_dict().items()},
                result_type="interaction_categorization",
                conn=engine_interaction_results,
                run=run,
                repetition=rep,
                number_of_entries=len(categorization),
            )

            # compute integrated splines (stored as part of the explainer object)
            try:
                our_explainer.compute_integrated_splines()
            except Exception as e:
                logging.warning(
                    f"Computation of integrated splines failed for model {run.model}"
                    f" (repetition: {rep}) with error:\n{e}"
                )

            # store interaction explainers
            os.makedirs(experiment_dir / "explainer", exist_ok=True)
            dump_explainer(
                our_explainer,
                f"explainer_{run.model}_{rep}",
                experiment_dir,
            )

    except Exception as e:
        logging.error(f"An error occurred during the experiment: {e}")
        logging.error(f"Traceback: {traceback.format_exc()}")
