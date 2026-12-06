"""Synthetic unit tests for waste_val.experimental_stats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from waste_val.experimental_stats import (
    IncompatibleComparisonError,
    UnresolvedMeasurementError,
    analyze_provenance_breakdown,
    coerce_numeric_strict,
    compare_groups,
    compute_correlations,
    compute_descriptive_stats,
    summarize_missingness,
)


def test_descriptive_stats_never_treats_missing_or_whitespace_as_zero() -> None:
    df = pd.DataFrame({
        "yield_wt_pct": [20.0, 40.0, np.nan, "  ", "-", 60.0],
    })
    num_s, skipped, ws = coerce_numeric_strict(df["yield_wt_pct"])
    assert ws == 1
    assert skipped == 1
    assert int(num_s.notna().sum()) == 3

    stats = compute_descriptive_stats(df, columns=["yield_wt_pct"], units={"yield_wt_pct": "wt%"})[0]
    assert stats.total_rows == 6
    assert stats.valid_count == 3
    assert stats.missing_count == 3
    assert stats.whitespace_only_count == 1
    assert stats.non_numeric_skipped_count == 1
    # Mean of [20, 40, 60] must be 40.0, NOT 20.0 (which zero-filling would produce)
    assert stats.mean == 40.0
    assert stats.median == 40.0
    assert stats.min_val == 20.0
    assert stats.max_val == 60.0
    assert stats.q25 == 30.0
    assert stats.q75 == 50.0
    assert stats.iqr == 20.0


def test_missingness_summary() -> None:
    df = pd.DataFrame({
        "a": [1.0, np.nan, 3.0, 4.0],
        "b": ["x", "  ", None, "y"],
    })
    miss = summarize_missingness(df).set_index("column")
    assert miss.loc["a", "missing_count"] == 1
    assert miss.loc["a", "missing_pct"] == 25.0
    assert miss.loc["b", "whitespace_only_count"] == 1


def test_correlations_respect_min_pairwise_n_and_warnings() -> None:
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        "sparse": [1.0, 2.0, np.nan, np.nan, np.nan, np.nan],
    })
    corr = compute_correlations(df, columns=["x", "y", "sparse"], method="pearson", min_pairwise_n=5)
    assert corr.correlation_matrix["x"]["y"] == 1.0
    assert corr.pairwise_n["x"]["y"] == 6
    assert corr.correlation_matrix["x"]["sparse"] is None
    assert corr.pairwise_n["x"]["sparse"] == 2
    assert any("Correlation does not imply causation" in w for w in corr.warnings)


def test_group_comparison_rejects_incompatible_process_basis_and_unresolved_units() -> None:
    df_mixed_proc = pd.DataFrame({
        "process": ["HTL", "HTC", "HTL"],
        "basis": ["wt% dry", "wt% dry", "wt% dry"],
        "family": ["Wood", "Wood", "Straw"],
        "yield": [30.0, 40.0, 25.0],
    })
    with pytest.raises(IncompatibleComparisonError):
        compare_groups(
            df_mixed_proc,
            group_col="family",
            target_col="yield",
            unit="wt% dry",
            process_col="process",
            yield_basis_col="basis",
        )

    df_mixed_basis = pd.DataFrame({
        "process": ["HTL", "HTL", "HTL"],
        "basis": ["wt% dry", "wt% daf", "wt% dry"],
        "family": ["Wood", "Wood", "Straw"],
        "yield": [30.0, 40.0, 25.0],
    })
    with pytest.raises(IncompatibleComparisonError):
        compare_groups(
            df_mixed_basis,
            group_col="family",
            target_col="yield",
            unit="wt%",
            process_col="process",
            yield_basis_col="basis",
        )

    with pytest.raises(UnresolvedMeasurementError):
        compare_groups(df_mixed_proc, group_col="family", target_col="yield", unit="unresolved")

    # Compatible stratified subset succeeds
    df_compat = df_mixed_basis[df_mixed_basis["basis"] == "wt% dry"]
    rep = compare_groups(
        df_compat,
        group_col="family",
        target_col="yield",
        unit="wt% dry",
        process_col="process",
        yield_basis_col="basis",
    )
    assert rep.process_scope == "HTL"
    assert rep.yield_basis_scope == "wt% dry"
    assert len(rep.groups) == 2


def test_provenance_breakdown() -> None:
    df = pd.DataFrame({
        "Ref": ["This work", "This work", "Smith 2021", "Lee 2022", np.nan],
    })
    prov = analyze_provenance_breakdown(df, ref_col="Ref", primary_marker="This work")
    assert prov["total_rows"] == 5
    assert prov["primary_experimental"] == 2
    assert prov["literature_derived"] == 2
    assert prov["missing_reference"] == 1
    assert prov["unique_references"] == 3
