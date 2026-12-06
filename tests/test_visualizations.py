"""Synthetic unit tests for waste_val.visualizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from waste_val.experimental_stats import IncompatibleComparisonError, UnresolvedMeasurementError
from waste_val.visualizations import (
    plot_correlation_heatmap,
    plot_grouped_boxplot,
    plot_histogram_distribution,
    plot_missingness_bar,
    plot_process_condition_vs_outcome,
    plot_scatter_relationship,
)


def _synthetic_df() -> pd.DataFrame:
    return pd.DataFrame({
        "process": ["HTL"] * 12,
        "basis": ["wt% dry"] * 12,
        "family": ["Wood"] * 6 + ["FoodWaste"] * 6,
        "temp_C": [260, 280, 300, 320, 340, 350, 250, 270, 290, 310, 330, 350],
        "yield_wt_pct": [22.0, 28.0, 34.0, 36.0, 31.0, 27.0, 30.0, 38.0, 45.0, 47.0, 42.0, np.nan],
        "char_wt_pct": [35.0, 29.0, 22.0, 18.0, 15.0, 14.0, 24.0, 19.0, 14.0, 11.0, 10.0, 9.0],
        "anomaly": [False] * 10 + [True, False],
    })


def test_all_reusable_plots_generate_nonempty_pngs(tmp_path: Path) -> None:
    df = _synthetic_df()
    outputs = [
        plot_missingness_bar(
            df,
            title="Synthetic Missingness",
            provenance_note="[Synthetic Test]",
            output_path=tmp_path / "miss.png",
        ),
        plot_histogram_distribution(
            df,
            column="yield_wt_pct",
            unit="wt% dry",
            title="Synthetic Yield Distribution",
            provenance_note="[Synthetic Test]",
            output_path=tmp_path / "hist.png",
        ),
        plot_grouped_boxplot(
            df,
            group_col="family",
            target_col="yield_wt_pct",
            unit="wt% dry",
            title="Synthetic Group Boxplot",
            provenance_note="[Synthetic Test]",
            process_col="process",
            yield_basis_col="basis",
            anomaly_col="anomaly",
            output_path=tmp_path / "box.png",
        ),
        plot_correlation_heatmap(
            df,
            columns=["temp_C", "yield_wt_pct", "char_wt_pct"],
            title="Synthetic Correlation",
            provenance_note="[Synthetic Test]",
            min_pairwise_n=5,
            output_path=tmp_path / "corr.png",
        ),
        plot_scatter_relationship(
            df,
            x_col="temp_C",
            y_col="yield_wt_pct",
            x_unit="degC",
            y_unit="wt% dry",
            title="Synthetic Scatter",
            provenance_note="[Synthetic Test]",
            hue_col="family",
            anomaly_col="anomaly",
            output_path=tmp_path / "scatter.png",
        ),
        plot_process_condition_vs_outcome(
            df,
            condition_col="temp_C",
            outcome_col="char_wt_pct",
            condition_unit="degC",
            outcome_unit="wt% dry",
            title="Synthetic Process Curve",
            provenance_note="[Synthetic Test]",
            series_col="family",
            anomaly_col="anomaly",
            output_path=tmp_path / "curve.png",
        ),
    ]
    for p in outputs:
        assert isinstance(p, Path)
        assert p.exists() and p.stat().st_size > 1000


def test_plot_safeguards_reject_incompatible_groups_and_unresolved_units(tmp_path: Path) -> None:
    df = _synthetic_df()
    df.loc[0, "basis"] = "wt% daf"

    with pytest.raises(IncompatibleComparisonError):
        plot_grouped_boxplot(
            df,
            group_col="family",
            target_col="yield_wt_pct",
            unit="wt%",
            title="Should Fail",
            provenance_note="[Test]",
            process_col="process",
            yield_basis_col="basis",
            output_path=tmp_path / "fail.png",
        )

    with pytest.raises(UnresolvedMeasurementError):
        plot_histogram_distribution(
            df,
            column="yield_wt_pct",
            unit="unresolved",
            title="Should Fail",
            provenance_note="[Test]",
            output_path=tmp_path / "fail_hist.png",
        )
