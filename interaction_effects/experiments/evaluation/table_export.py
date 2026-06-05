"""
This module defines functions to format results simulation results tables.
"""

from typing import Literal

import pandas as pd


def format_results_table(
    df_results: pd.DataFrame,
    metric: Literal["MSE", "MAE", "R2"],
    return_type: Literal["pandas", "latex_str"] = "pandas",
) -> pd.DataFrame | str:
    """
    Format the results table for the given metric.

    Parameters
    ----------
    df_results : pd.DataFrame
        DataFrame containing the results of the experiments.
    metric : Literal["MSE", "MAE", "R2"]
        The metric to format.
    return_type : Literal["pandas", "latex_str"], optional
        The type of return value, either a pandas DataFrame or a LaTeX string,

    Returns
    -------
    pd.DataFrame | str
        The formatted results table as a pandas DataFrame or a LaTeX string.
    """
    df_grouped = (
        df_results.groupby(["experiment_name", "model"], observed=True)
        .agg({f"{metric}_train": ["mean", "std"], f"{metric}_test": ["mean", "std"]})
        .round(4)
        .assign(
            R2_train=lambda x: x[f"{metric}_train"]["mean"].astype(str)
            + " ± "
            + x[f"{metric}_train"]["std"].astype(str),
            R2_test=lambda x: x[f"{metric}_test"]["mean"].astype(str)
            + " ± "
            + x[f"{metric}_test"]["std"].astype(str),
        )
        .droplevel(1, axis=1)
    )
    df_reshaped = (
        df_grouped.loc[:, ~df_grouped.columns.duplicated()]
        .reset_index()
        .pivot(
            columns="experiment_name",
            index=["model"],
            values=[f"{metric}_train", f"{metric}_test"],
        )
        .reorder_levels([1, 0], axis=1)
        .reindex(
            columns=[
                (exp, set)
                for exp in df_results["experiment_name"].unique()
                for set in [f"{metric}_train", f"{metric}_test"]
            ]
        )
    )

    if return_type == "latex_str":
        return df_reshaped.to_latex(
            float_format="%.4f",
            escape=False,
            column_format="l" + "c" * (len(df_reshaped.columns) - 1),
            caption=f"Results table for {metric} metric.",
            label=f"tab:results_{metric.lower()}",
        )
    elif return_type == "pandas":
        return df_reshaped


def format_mean_std(grouped_data: pd.DataFrame) -> pd.DataFrame:
    """
    Format grouped DataFrame to show 'mean ± std' in scientific notation.

    Parameters
    ----------
    grouped_data : pd.DataFrame
        DataFrame grouped by (experiment and) model, with multi-level columns for mean
        and std.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with formatted strings for each metric.
    """
    formatted_data = {}

    # Get the column names
    metrics = grouped_data.columns.get_level_values(0).unique()

    for metric in metrics:
        mean_col = (metric, "mean")
        std_col = (metric, "std")

        formatted_values = []
        for i in range(len(grouped_data)):
            mean_val = grouped_data.iloc[i][mean_col]
            std_val = grouped_data.iloc[i][std_col]
            formatted_str = f"{mean_val:.2e} ± {std_val:.2e}"
            formatted_values.append(formatted_str)

        formatted_data[metric] = formatted_values

    result_df = pd.DataFrame(formatted_data, index=grouped_data.index)

    return result_df
