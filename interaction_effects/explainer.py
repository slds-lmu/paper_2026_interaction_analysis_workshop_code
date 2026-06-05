"""
This module contains the `SailsExplainer`, which implements our proposed
framework based on GAMs as surrogate models for local effects, and provides methods to
explain interaction effects (categorization, quantification, significance).
"""

from typing import List, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from statsmodels.stats.multitest import multipletests

from interaction_effects.ale_gam import (
    center_splines_wrt_FOI,
    center_splines_wrt_interacting_feature,
    center_splines_wrt_joint,
    fit_smgams_on_local_effects,
    fit_smoother_on_splines,
    get_smgams_spline_data,
    get_spline_ratios,
    integrate_splines,
)
from interaction_effects.feature_effects import (
    LocalEffects,
    calculate_le,
    compute_grid_points,
)
from interaction_effects.helpers.gam_helpers import get_ftest_pvalues
from interaction_effects.helpers.general import harmonic_mean_pvalue


class SailsExplainer:
    """
    Wrapper for all methods related to explaining interaction effects in a model
    based on local effects and a GAM as surrogate model.
    """

    X: pd.DataFrame
    model: BaseEstimator
    feature_of_interest: str
    categorical_features: List[str] | None
    n_grid_points: int
    grid_kind: Literal["equidistant", "quantile"]
    fitted: bool
    local_effects: LocalEffects
    local_effect_splines: pd.DataFrame
    local_effect_splines_integrated: pd.DataFrame
    smoothed_differentiated_effect: pd.DataFrame
    smoothed_spline_ratios: pd.DataFrame
    interaction_categorization: pd.DataFrame
    local_interaction_significance: pd.DataFrame
    global_interaction_significance: pd.DataFrame

    def __init__(self, model: BaseEstimator, X: pd.DataFrame, feature_of_interest: str):
        self.model = model
        self.X = X
        self.feature_of_interest = feature_of_interest
        self.fitted = False

    def fit(
        self,
        n_grid_points: int = 20,
        grid_kind: Literal["equidistant", "quantile"] = "quantile",
        categorical_features: List[str] | None = None,
        dof: int = 7,
        degree: int = 3,
        alpha: float = 0.00001,
        include_intercept: bool = True,
    ):
        """
        Fit the explainer by computing local effects and fitting GAMs on them.

        Parameters
        ----------
        n_grid_points : int, default=20
            The number of grid points to compute for the feature of interest.
        grid_kind : str, default="quantile"
            The type of grid points to compute. Can be "equidistant" or "quantile".
        categorical_features : List[str] | None, default=None
            A list of categorical features to be treated as such in the GAM.
            If None, all features are treated as continuous.
        dof : int, default=7
            The degrees of freedom for the GAM.
        degree : int, default=3
            The degree of the splines used in the GAM.
        alpha : float, default=0.00001
            The regularization parameter for the GAM.
        include_intercept : bool, default=True
            Whether to include an intercept in the GAM.
        """
        self.categorical_features = categorical_features
        self.n_grid_points = n_grid_points
        self.grid_kind = grid_kind

        # compute grid points for the feature of interest
        grid_points = compute_grid_points(
            self.X[self.feature_of_interest].values,
            n_grid_points=n_grid_points,
            kind=grid_kind,
            add_eps_to_bounds=True,
        )

        # compute local effects for the feature of interest
        self.local_effects = calculate_le(
            model=self.model,
            X=self.X,
            feature=self.feature_of_interest,
            grid_points=grid_points,
            centered=True,
            scaled_by_width=True,
        )

        # fit surrogates on local effects and store spline data
        self._surrogates = fit_smgams_on_local_effects(
            self.local_effects,
            self.X,
            categorical_features=categorical_features,
            dof=dof,
            degree=degree,
            alpha=alpha,
            include_intercept=include_intercept,
        )
        self.local_effect_splines = get_smgams_spline_data(
            self._surrogates,
            self.X,
            self.local_effects,
            n_points=n_grid_points,
            grid_kind=grid_kind,
        )
        self.fitted = True

    def compute_interaction_categorization(
        self,
        ratio_reference_point: Literal["first"] | float = "first",
        ratio_filter: bool = True,
        ratio_filter_threshold: float = 0.05,
        return_result: bool = False,
        **smoother_params,
    ) -> None | pd.DataFrame:
        """
        Compute the interaction categorization based on the local effect splines.

        This method computes the interaction categorization by fitting a smoother
        on the local effect splines and their ratios. From that, it derives the
        interaction categorization based on the fit of the smoothes.

        Parameters
        ----------
        ratio_reference_point : Literal["first"] | float, default="first"
            The reference point for the ratio computation. Can be "first" to use the
            first value of the interacting feature or a specific float value.
            This is used to compute the ratios of the local effect splines.
        ratio_filter : bool, default=True
            Whether to filter the local effect splines based on variance.
            If True, only splines with a relative variance above the threshold
            `ratio_filter_threshold` are considered.
        ratio_filter_threshold : float, default=0.05
            The threshold for filtering the local effect splines based on variance.
            The threshold is computed as a fraction of the variance
            of the spline divided by the variance of all local effects.
        return_result : bool, default=False
            Whether to return the resulting DataFrame with interaction categorization.
        **smoother_params : dict
            Parameters to pass to the smoother fitting function, such as:
            - dof: int, default=12
                Degrees of freedom for the smoother.
            - degree: int, default=3
                Degree of the splines used in the smoother.
            - include_intercept: bool, default=True
                Whether to include an intercept in the smoother.
            - alpha: float, default=0.05
                Significance level for the smoother.

        Returns
        -------
        pd.DataFrame | None
            A DataFrame containing the interaction categorization if `return_result` is
            True.
        """
        if not self.fitted:
            raise ValueError(
                "Explainer must be fitted before computing interaction categorization."
            )

        categorization = pd.DataFrame(
            {
                "interacting_feature.name": list(
                    self.local_effect_splines["interacting_feature.name"].unique()
                )
            }
        )

        # default smoother parameters
        smoother_params = {
            "dof": smoother_params.get("dof", 12),
            "degree": smoother_params.get("degree", 3),
            "include_intercept": smoother_params.get("include_intercept", True),
            "alpha": smoother_params.get("alpha", 0.05),
        }

        # smoothen differentiated effect
        self.smoothed_differentiated_effect, self._smoothers_differentiated_effect = (
            fit_smoother_on_splines(
                self.local_effect_splines,
                effect_col="effect",
                return_smoothers=True,
                grid_kind=self.grid_kind,
                n_grid_points=self.n_grid_points,
                **smoother_params,
            )
        )

        # get goodness-of-fit for the smoothed differentiated effect
        categorization["linear_interaction.confidence"] = [
            smoother.pseudo_rsquared()
            for smoother in self._smoothers_differentiated_effect
        ]

        # compute spline ratios
        self._local_effect_spline_ratios = self._compute_spline_ratios(
            reference_point=ratio_reference_point,
            filter=ratio_filter,
            filter_threshold=ratio_filter_threshold,
        )

        # smoothen spline ratios
        self.smoothed_spline_ratios, self._smoothers_spline_ratios = (
            fit_smoother_on_splines(
                self._local_effect_spline_ratios,
                effect_col="ratio",
                return_smoothers=True,
                grid_kind=self.grid_kind,
                n_grid_points=self.n_grid_points,
                **smoother_params,
            )
        )

        # get goodness-of-fit for the smoothed spline ratios
        df_temp = pd.DataFrame(
            {
                "interacting_feature.name": list(
                    self._local_effect_spline_ratios[
                        "interacting_feature.name"
                    ].unique()
                ),
                "product_separability.confidence": [
                    np.nan if smoother is None else smoother.pseudo_rsquared()
                    for smoother in self._smoothers_spline_ratios
                ],
            }
        )
        categorization = categorization.merge(
            right=df_temp,
            how="left",
            on="interacting_feature.name",
        )

        self.interaction_categorization = categorization

        if return_result:
            return self.interaction_categorization

    def _compute_spline_ratios(
        self,
        reference_point: Literal["first"] | float = "first",
        filter: bool = True,
        filter_threshold: float = 0.05,
    ) -> pd.DataFrame:
        """
        Compute the ratios of the local effect splines.

        This method computes the ratios for each spline and optionally
        filters them based on variance.

        Parameters
        ----------
        reference_point : Literal["first"] | float, default="first"
            The reference point for the ratio computation. Can be "first" to use the
            first value of the interacting feature or a specific float value.
        filter : bool, default=True
            Whether to filter the splines based on variance.
        filter_threshold : float, default=0.05
            The threshold for filtering the splines based on variance.
            The threshold is computed as a fraction of the variance
            of the spline divided by the variance of all local effects.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the spline ratios.
        """
        spline_ratios = get_spline_ratios(
            self.local_effect_splines,
            reference_point=reference_point,
            gam_res=self._surrogates,
        )

        if filter:
            grouped = (
                spline_ratios.groupby(["interacting_feature.name", "FOI.value"])
                .aggregate({"effect": "var"})
                .reset_index()
            )
            grouped["rel_variance"] = grouped["effect"] / np.nanvar(
                self.local_effects.LE
            )
            spline_ratios = spline_ratios.merge(
                right=grouped[
                    ["interacting_feature.name", "FOI.value", "rel_variance"]
                ],
                how="left",
                on=["interacting_feature.name", "FOI.value"],
            )
            spline_ratios = spline_ratios.loc[
                spline_ratios["rel_variance"] > filter_threshold
            ]

        return spline_ratios

    def compute_integrated_splines(
        self,
        n_grid_points: int = 20,
        grid_kind: Literal["equidistant", "quantile"] = "quantile",
        center: bool = True,
        return_result: bool = False,
    ) -> pd.DataFrame | None:
        """
        Compute the integrated splines for the local effects.

        This method computes the integrated splines for the local effects
        and returns a DataFrame with the results. A grid according to the
        marginal distribution of the interacting feature is used for
        accumulation.

        Parameters
        ----------
        n_grid_points : int, default=10
            The number of grid points for the interacting feature for integration.
        grid_kind : str, default="quantile"
            The type of grid points for the interacting feature (marginal) to use
            for integration. Can be "equidistant" or "quantile".
        center : bool, default=True
            Whether to center the integrated splines around zero. This is done
            by subtracting the mean of the integrated splines.
            If True, the splines are centered with respect to the feature of interest,
            the interacting feature, and the joint effect.
        return_result : bool, default=False
            Whether to return the resulting DataFrame with integrated splines.

        Returns
        -------
        pd.DataFrame | None
            A DataFrame containing the integrated splines if return_result is True.
        """
        if not self.fitted:
            raise ValueError(
                "Explainer must be fitted before computing integrated splines."
            )

        self.local_effect_splines_integrated = integrate_splines(
            self._surrogates,
            self.local_effects.interval_centers,
            self.X,
            n_grid_points=n_grid_points,
            grid_kind=grid_kind,
        )

        if center:
            self.local_effect_splines_integrated = center_splines_wrt_FOI(
                self.local_effect_splines_integrated
            )
            self.local_effect_splines_integrated = (
                center_splines_wrt_interacting_feature(
                    self.local_effect_splines_integrated
                )
            )
            self.local_effect_splines_integrated = center_splines_wrt_joint(
                self.local_effect_splines_integrated
            )

        if return_result:
            return self.local_effect_splines_integrated

    def compute_interaction_significance(
        self,
        correction_strategy: Literal["all", "feature", "intervals"] | None = "all",
        correction_method: str = "fdr_bh",
        return_result: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame] | None:
        """
        Compute the significance of the interaction effects based on
        test statistics of the GAM coefficients.

        This method computes the local and global significance of the interaction
        effects based on the F-test p-values of the GAM coefficients. It can also
        apply a correction method to the p-values. Aggregation of the local
        significance is done using the harmonic mean p-value method.

        Parameters
        ----------
        correction_strategy : Literal["all", "feature", "intervals"] | None,
            default="all"
            The strategy for correcting the p-values. Options are:
            - "all": Correct all p-values globally.
            - "feature": Correct p-values for each feature separately.
            - "intervals": Correct p-values for each interval separately.
            If None, no correction is applied. The choice of correction strategy
            depends on the use case.
        correction_method : None | str, default="fdr_bh"
            The method to use for correcting the p-values. Options are "fdr_bh",
            "bonferroni", etc. See `statsmodels.stats.multitest.multipletests`.
        return_result : bool, default=False
            Whether to return the resulting DataFrames with local and global interaction
            significance.

        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame] | None
            A tuple containing two DataFrames:
            - Local interaction significance with p-values for each feature and interval
            - Global interaction significance with aggregated p-values for each feature
            If return_result is False, returns None.
        """
        self.local_interaction_significance = get_ftest_pvalues(
            self._surrogates, self.local_effects.intervals
        )
        self.global_interaction_significance = (
            self.local_interaction_significance.groupby("interacting_feature.name")
            .agg(
                {
                    "p_value": lambda x: harmonic_mean_pvalue(x.tolist()),
                }
            )
            .reset_index()
        )

        if correction_strategy in ["all", "feature"]:
            self.global_interaction_significance["p_value"] = multipletests(
                self.global_interaction_significance["p_value"],
                method=correction_method,
            )[1]
            if correction_strategy == "feature":
                self.local_interaction_significance["p_value"] = (
                    self.local_interaction_significance.groupby("FOI.interval")[
                        "p_value"
                    ].transform(lambda x: multipletests(x, method=correction_method)[1])
                )
            elif correction_strategy == "all":
                self.local_interaction_significance["p_value"] = multipletests(
                    self.local_interaction_significance["p_value"],
                    method=correction_method,
                )[1]
        elif correction_strategy == "intervals":
            self.local_interaction_significance["p_value"] = (
                self.local_interaction_significance.groupby("interacting_feature.name")[
                    "p_value"
                ].transform(lambda x: multipletests(x, method=correction_method)[1])
            )
            # harmonic mean p-value aggregation already corrects for intervals

        if return_result:
            return (
                self.local_interaction_significance,
                self.global_interaction_significance,
            )

    def compute_fit_measures(self) -> pd.DataFrame:
        """
        Compute goodness-of-fit measures for the fitted surrogate GAMs
        using pseudo R-squared.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the fit measures for each surrogate GAM.
        """
        self.fit_measures = [gam.pseudo_rsquared() for gam in self._surrogates]
        df_fit_measures = pd.DataFrame(
            {
                "FOI.value": self.local_effects.interval_centers,
                "FOI.interval": self.local_effects.intervals,
                "pseudo_r_squared": self.fit_measures,
            }
        )

        return df_fit_measures
