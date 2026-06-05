"""
Helper module to load raw simulation results.
"""

import sqlite3
from typing import Literal

import pandas as pd


def get_raw_interaction_results(
    experiment: str,
    table: Literal[
        "interaction_significance",
        "interaction_categorization",
    ],
) -> pd.DataFrame:
    conn = sqlite3.connect(f"../results/{experiment}/results/interaction_results.db")
    df_results = pd.read_sql_query(f"SELECT * FROM {table}", conn)
    conn.close()
    df_results["model"] = pd.Categorical(
        df_results["model"],
        categories=[
            "Perfect",
            "GAM-specified",
            "XGBoost-specified",
            "XGBoost-full",
            "SVM",
        ],
        ordered=True,
    )
    df_results = df_results.sort_values(by=["model", "repetition"]).drop(
        columns=["index", "experiment_name"]
    )

    return df_results
