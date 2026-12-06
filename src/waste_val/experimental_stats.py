"""Reusable scientific statistical analysis for waste valorisation datasets.

Enforces unit/process compatibility, preserves missing values (never converting
NaN or whitespace to zero), flags author-imputed or anomalous entries, and
records provenance and experimental-versus-literature breakdowns.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd


class IncompatibleComparisonError(ValueError):
    """Raised when attempting to pool or compare incompatible processes or yield bases."""


class UnresolvedMeasurementError(ValueError):
    """Raised when quantitative comparison is requested on fields with unresolved units/bases."""


@dataclass(frozen=True)
class VariableStats:
    """Descriptive statistics computed strictly over valid non-missing observations."""

    variable: str
    unit: str | None
    total_rows: int
    valid_count: int
    missing_count: int
    missing_pct: float
    whitespace_only_count: int
    non_numeric_skipped_count: int
    mean: float | None
    std: float | None
    min_val: float | None
    q25: float | None
    median: float | None
    q75: float | None
    max_val: float | None
    iqr: float | None


@dataclass(frozen=True)
class CorrelationReport:
    """Pairwise correlation result with sample-size matrix and scientific caveats."""

    method: str
    variables: list[str]
    correlation_matrix: dict[str, dict[str, float | None]]
    pairwise_n: dict[str, dict[str, int]]
    min_pairwise_n: int
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GroupStats:
    """Descriptive summary for one scientifically comparable group."""

    group_label: str
    valid_count: int
    missing_count: int
    mean: float | None
    std: float | None
    median: float | None
    q25: float | None
    q75: float | None
    min_val: float | None
    max_val: float | None


@dataclass(frozen=True)
class GroupComparisonReport:
    """Group-wise comparison verified to share compatible process and yield basis."""

    group_column: str
    target_column: str
    unit: str
    process_scope: str
    yield_basis_scope: str
    groups: list[GroupStats]
    warnings: list[str] = field(default_factory=list)


def coerce_numeric_strict(series: pd.Series) -> tuple[pd.Series, int, int]:
    """Coerce values to numeric in memory without ever converting NaN/blank to zero.

    Returns ``(numeric_series, non_numeric_skipped_count, whitespace_only_count)``.
    """
    raw = series.tolist()
    ws_count = sum(1 for v in raw if isinstance(v, str) and v.strip() == "")
    # Replace whitespace-only strings with NaN in memory before numeric coercion
    cleaned = [np.nan if (isinstance(v, str) and v.strip() == "") else v for v in raw]
    cleaned_series = pd.Series(cleaned, index=series.index)
    numeric = pd.to_numeric(cleaned_series, errors="coerce")
    non_null_non_ws = int(cleaned_series.notna().sum())
    numeric_valid = int(numeric.notna().sum())
    non_numeric_skipped = max(0, non_null_non_ws - numeric_valid)
    return numeric, non_numeric_skipped, ws_count


def summarize_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missingness and whitespace counts without modifying df."""
    total_rows = len(df)
    records = []
    for col in df.columns:
        series = df[col]
        ws_count = sum(1 for v in series.tolist() if isinstance(v, str) and v.strip() == "")
        missing = int(series.isna().sum())
        records.append({
            "column": str(col),
            "total_rows": total_rows,
            "valid_count": total_rows - missing,
            "missing_count": missing,
            "missing_pct": round((missing / total_rows * 100.0) if total_rows else 0.0, 2),
            "whitespace_only_count": ws_count,
        })
    return pd.DataFrame(records)


def compute_descriptive_stats(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    units: dict[str, str | None] | None = None,
) -> list[VariableStats]:
    """Compute descriptive statistics over valid non-null numeric observations."""
    target_cols = columns if columns is not None else list(df.columns)
    units_map = units or {}
    results: list[VariableStats] = []
    total_rows = int(len(df))

    for col in target_cols:
        if col not in df.columns:
            continue
        num_s, skipped, ws_count = coerce_numeric_strict(df[col])
        valid = num_s.dropna()
        valid_n = int(len(valid))
        missing_n = total_rows - valid_n
        missing_pct = round((missing_n / total_rows * 100.0) if total_rows else 0.0, 2)

        if valid_n == 0:
            results.append(
                VariableStats(
                    variable=str(col),
                    unit=units_map.get(col),
                    total_rows=total_rows,
                    valid_count=0,
                    missing_count=missing_n,
                    missing_pct=missing_pct,
                    whitespace_only_count=ws_count,
                    non_numeric_skipped_count=skipped,
                    mean=None,
                    std=None,
                    min_val=None,
                    q25=None,
                    median=None,
                    q75=None,
                    max_val=None,
                    iqr=None,
                )
            )
            continue

        q25 = float(valid.quantile(0.25))
        q50 = float(valid.quantile(0.50))
        q75 = float(valid.quantile(0.75))
        results.append(
            VariableStats(
                variable=str(col),
                unit=units_map.get(col),
                total_rows=total_rows,
                valid_count=valid_n,
                missing_count=missing_n,
                missing_pct=missing_pct,
                whitespace_only_count=ws_count,
                non_numeric_skipped_count=skipped,
                mean=round(float(valid.mean()), 4),
                std=round(float(valid.std(ddof=1)), 4) if valid_n >= 2 else None,
                min_val=round(float(valid.min()), 4),
                q25=round(q25, 4),
                median=round(q50, 4),
                q75=round(q75, 4),
                max_val=round(float(valid.max()), 4),
                iqr=round(q75 - q25, 4),
            )
        )
    return results


def compute_correlations(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "pearson",
    min_pairwise_n: int = 10,
    extra_warnings: list[str] | None = None,
) -> CorrelationReport:
    """Compute pairwise correlations with explicit sample-size gating and warnings."""
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError(f"Unsupported correlation method: {method}")

    cols = [c for c in columns if c in df.columns]
    numeric_df = pd.DataFrame({c: coerce_numeric_strict(df[c])[0] for c in cols}, index=df.index)

    corr_raw = numeric_df.corr(method=method, min_periods=min_pairwise_n)
    corr_dict: dict[str, dict[str, float | None]] = {}
    pair_n: dict[str, dict[str, int]] = {}
    insufficient_pairs: list[str] = []

    for c1 in cols:
        corr_dict[c1] = {}
        pair_n[c1] = {}
        for c2 in cols:
            both = numeric_df[[c1, c2]].dropna()
            n_ij = int(len(both))
            pair_n[c1][c2] = n_ij
            val = corr_raw.loc[c1, c2]
            if pd.isna(val):
                corr_dict[c1][c2] = None
                if c1 < c2 and n_ij < min_pairwise_n:
                    insufficient_pairs.append(f"{c1} vs {c2} (n={n_ij} < {min_pairwise_n})")
            else:
                corr_dict[c1][c2] = round(float(val), 4)

    warnings = [
        "Correlation does not imply causation.",
        f"Pairwise deletion applied; pairs with n < {min_pairwise_n} are masked as null.",
    ]
    if insufficient_pairs:
        warnings.append(
            f"{len(insufficient_pairs)} variable pair(s) excluded due to insufficient pairwise n: "
            + ", ".join(insufficient_pairs[:5])
        )
    if extra_warnings:
        warnings.extend(extra_warnings)

    return CorrelationReport(
        method=method,
        variables=cols,
        correlation_matrix=corr_dict,
        pairwise_n=pair_n,
        min_pairwise_n=min_pairwise_n,
        warnings=warnings,
    )


def compare_groups(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    unit: str | None,
    process_col: str | None = None,
    yield_basis_col: str | None = None,
    require_single_process: bool = True,
    require_single_basis: bool = True,
    extra_warnings: list[str] | None = None,
) -> GroupComparisonReport:
    """Compare target_col across groups after verifying unit and basis compatibility."""
    if not unit or unit.strip().lower() in {"unknown", "unresolved"}:
        raise UnresolvedMeasurementError(
            f"Cannot perform quantitative comparison on '{target_col}': measurement unit/basis is unresolved."
        )
    if group_col not in df.columns or target_col not in df.columns:
        raise KeyError(f"Columns '{group_col}' and/or '{target_col}' not found in dataframe.")

    process_scope = "Unstratified"
    if process_col and process_col in df.columns:
        unique_proc = sorted(df[process_col].dropna().astype(str).unique().tolist())
        if require_single_process and len(unique_proc) > 1:
            raise IncompatibleComparisonError(
                f"Refusing to pool multiple process types ({unique_proc}) in '{process_col}'. Filter to one process first."
            )
        process_scope = unique_proc[0] if unique_proc else "Missing process label"

    basis_scope = unit
    if yield_basis_col and yield_basis_col in df.columns:
        unique_bases = sorted(df[yield_basis_col].dropna().astype(str).unique().tolist())
        if require_single_basis and len(unique_bases) > 1:
            raise IncompatibleComparisonError(
                f"Refusing to pool multiple yield bases ({unique_bases[:5]}...) in '{yield_basis_col}'. "
                "Filter to a single compatible yield_basis first."
            )
        basis_scope = unique_bases[0] if unique_bases else "Missing yield_basis"

    numeric_target, skipped, ws_count = coerce_numeric_strict(df[target_col])
    working = pd.DataFrame({
        "group": df[group_col].astype("object"),
        "target": numeric_target,
    })

    groups: list[GroupStats] = []
    for grp_val, sub in working.groupby("group", dropna=True):
        valid = sub["target"].dropna()
        valid_n = int(len(valid))
        miss_n = int(len(sub) - valid_n)
        if valid_n == 0:
            groups.append(
                GroupStats(
                    group_label=str(grp_val),
                    valid_count=0,
                    missing_count=miss_n,
                    mean=None,
                    std=None,
                    median=None,
                    q25=None,
                    q75=None,
                    min_val=None,
                    max_val=None,
                )
            )
            continue
        q25 = float(valid.quantile(0.25))
        q50 = float(valid.quantile(0.50))
        q75 = float(valid.quantile(0.75))
        groups.append(
            GroupStats(
                group_label=str(grp_val),
                valid_count=valid_n,
                missing_count=miss_n,
                mean=round(float(valid.mean()), 4),
                std=round(float(valid.std(ddof=1)), 4) if valid_n >= 2 else None,
                median=round(q50, 4),
                q25=round(q25, 4),
                q75=round(q75, 4),
                min_val=round(float(valid.min()), 4),
                max_val=round(float(valid.max()), 4),
            )
        )

    warnings = list(extra_warnings or [])
    if skipped or ws_count:
        warnings.append(
            f"Target '{target_col}' had {ws_count} whitespace-only and {skipped} non-numeric cell(s) excluded (not zero-filled)."
        )

    return GroupComparisonReport(
        group_column=group_col,
        target_column=target_col,
        unit=unit,
        process_scope=process_scope,
        yield_basis_scope=basis_scope,
        groups=groups,
        warnings=warnings,
    )


def analyze_provenance_breakdown(
    df: pd.DataFrame,
    ref_col: str | None = None,
    primary_marker: str = "This work",
) -> dict[str, Any]:
    """Break down experimental vs. literature-derived record counts."""
    total = int(len(df))
    if not ref_col or ref_col not in df.columns:
        return {"total_rows": total, "primary_experimental": None, "literature_derived": None, "unique_references": None}

    refs = df[ref_col]
    primary_n = int((refs == primary_marker).sum())
    missing_ref = int(refs.isna().sum())
    lit_n = total - primary_n - missing_ref
    return {
        "total_rows": total,
        "primary_experimental": primary_n,
        "literature_derived": lit_n,
        "missing_reference": missing_ref,
        "unique_references": int(refs.nunique(dropna=True)),
    }


def analyze_dataset_1(dataset_dir: Path) -> dict[str, Any]:
    """Stratified scientific analysis for Dataset 1 (Biomass Hydrothermal Conversion)."""
    df = pd.read_csv(dataset_dir / "master_dataset.csv", low_memory=False)
    subtype_counts = df["process_subtype"].value_counts(dropna=False).to_dict()
    basis_counts = df["yield_basis"].value_counts(dropna=False).head(15).to_dict()

    imputed_flags = {
        c: int(df[c].sum())
        for c in df.columns
        if c.endswith("_imputed") and df[c].dtype == bool and int(df[c].sum()) > 0
    }

    # Strictly stratify to a single process_subtype AND a single yield_basis
    htl_dry = df[(df["process_subtype"] == "HTL") & (df["yield_basis"] == "wt% of dry feedstock")]
    htc_dry = df[(df["process_subtype"] == "HTC") & (df["yield_basis"] == "wt% of dry feedstock")]

    htl_units = {
        "C_feed_wt_pct": "wt% (dry)",
        "H_feed_wt_pct": "wt% (dry)",
        "O_feed_wt_pct": "wt% (dry)",
        "Lignin_feed_wt_pct": "wt% (dry)",
        "Cellulose_feed_wt_pct": "wt% (dry)",
        "T_reaction_C": "degC",
        "t_residence_min": "min",
        "Yield_biooil_wt_pct": "wt% of dry feedstock",
        "Yield_char_wt_pct": "wt% of dry feedstock",
        "HHV_biooil_MJ_per_kg": "MJ/kg",
    }
    htl_stats = compute_descriptive_stats(htl_dry, columns=list(htl_units.keys()), units=htl_units)
    htc_stats = compute_descriptive_stats(
        htc_dry,
        columns=["T_reaction_C", "t_residence_min", "Lignin_feed_wt_pct", "Yield_char_wt_pct", "HHV_char_MJ_per_kg"],
        units={
            "T_reaction_C": "degC",
            "t_residence_min": "min",
            "Lignin_feed_wt_pct": "wt% (dry)",
            "Yield_char_wt_pct": "wt% of dry feedstock",
            "HHV_char_MJ_per_kg": "MJ/kg",
        },
    )

    htl_corr = compute_correlations(
        htl_dry,
        columns=["T_reaction_C", "t_residence_min", "Lignin_feed_wt_pct", "C_feed_wt_pct", "Yield_biooil_wt_pct", "Yield_char_wt_pct"],
        method="spearman",
        min_pairwise_n=20,
        extra_warnings=[
            "Computed strictly on stratified subset: process_subtype=='HTL' AND yield_basis=='wt% of dry feedstock'.",
            f"Note author pre-imputation flags exist in full dataset: {imputed_flags}.",
        ],
    )

    family_cmp = compare_groups(
        htl_dry,
        group_col="Family_std",
        target_col="Yield_biooil_wt_pct",
        unit="wt% of dry feedstock",
        process_col="process_subtype",
        yield_basis_col="yield_basis",
        extra_warnings=["Stratified strictly to HTL + 'wt% of dry feedstock'."],
    )

    return {
        "dataset_id": "01_biomass_hydrothermal_conversion",
        "provenance": {
            "origin": "100% literature-derived",
            "unique_dois": int(df["DOI"].nunique(dropna=True)),
            "year_range": [int(df["year"].min()), int(df["year"].max())],
            "process_subtype_counts": subtype_counts,
            "unique_yield_basis_count": int(df["yield_basis"].nunique(dropna=True)),
            "top_yield_bases": basis_counts,
        },
        "author_imputed_counts": imputed_flags,
        "stratified_subsets": {
            "htl_dry_feedstock_n": int(len(htl_dry)),
            "htc_dry_feedstock_n": int(len(htc_dry)),
        },
        "htl_dry_descriptive_stats": [asdict(s) for s in htl_stats],
        "htc_dry_descriptive_stats": [asdict(s) for s in htc_stats],
        "htl_dry_spearman_correlations": asdict(htl_corr),
        "htl_dry_biooil_by_family": asdict(family_cmp),
        "frames": {"htl_dry": htl_dry, "htc_dry": htc_dry, "full": df},
    }


def analyze_dataset_2(dataset_dir: Path) -> dict[str, Any]:
    """Guarded analysis for Dataset 2 (Food Waste HTL) excluding unresolved yields from pooling."""
    wb_path = next(dataset_dir.glob("HTLYieldData*.xlsx"))
    df_res = pd.read_excel(wb_path, sheet_name="Resume", engine="openpyxl")
    df_rec = pd.read_excel(wb_path, sheet_name="Recycle", header=1, engine="openpyxl")

    prov = analyze_provenance_breakdown(df_res, ref_col="Ref", primary_marker="This work")
    prov["resource_counts"] = df_res["Resource"].value_counts(dropna=False).to_dict()
    prov["method_code_counts"] = df_res["Method"].value_counts(dropna=False).to_dict()

    missingness = summarize_missingness(df_res).to_dict(orient="records")

    # Only report descriptive ranges on operational temperature (C) and missingness;
    # explicitly exclude Biocrude/Oil/Char/Gas/WaterPhase from quantitative cross-study yield comparisons
    # until unit/basis & Method 1 vs 2 definitions are resolved.
    excluded_yield_cols = ["Biocrude", "Oil", "Char", "Gas", "WaterPhase"]
    op_stats = compute_descriptive_stats(
        df_res,
        columns=["Temperature", "HoldingTime", "HeatingRate", "DryMatter", "Polarity"],
        units={
            "Temperature": "degC (assumed from 200-400 range; header unlabelled)",
            "HoldingTime": "unresolved unit (min suspected)",
            "HeatingRate": "unresolved unit",
            "DryMatter": "unresolved unit",
            "Polarity": "dimensionless",
        },
    )

    closure = (df_res["Biocrude"] + df_res["Gas"] + df_res["WaterPhase"]).dropna()

    return {
        "dataset_id": "02_food_waste_hydrothermal_conversion",
        "provenance": prov,
        "missingness_resume": missingness,
        "excluded_unresolved_yield_columns": excluded_yield_cols,
        "exclusion_rationale": (
            "Yield columns ('Biocrude', 'Oil', 'Char', 'Gas', 'WaterPhase') are excluded from quantitative yield "
            "comparisons and correlation claims because workbook headers omit units and dry vs daf basis, "
            "Method codes (1 vs 2) lack documentation, Recycle sheet uses 0-1 fractions under '%w', and "
            f"mass-balance sums (Biocrude+Gas+WaterPhase) span {closure.min():.2f} to {closure.max():.2f}."
        ),
        "operational_audit_stats": [asdict(s) for s in op_stats],
        "recycle_row_count": int(df_rec["cycle nb"].notna().sum()) if "cycle nb" in df_rec.columns else int(len(df_rec)),
        "frames": {"resume": df_res, "recycle": df_rec},
    }


def analyze_dataset_3(dataset_dir: Path) -> dict[str, Any]:
    """Regime & kinetic summary for Dataset 3 (Food Waste Fermentation SBR) preserving non-independence."""
    wb_path = next(dataset_dir.glob("*.xlsx"))

    # Parse steady-state Outcome concentrations (gCOD/L) from 'Outcome' sheet
    df_out_raw = pd.read_excel(wb_path, sheet_name="Outcome", header=None, engine="openpyxl")
    # Rows 3..15 hold concentration (gCOD/L) avg ± sd for HH/LO, LH/LO, LH/HO
    regime_summary: list[dict[str, Any]] = []
    # Columns: 0=compound; HH/LO(1,3,4); LH/LO(7,9,10); LH/HO(13,15,16)
    for r_idx in range(3, 16):
        compound = df_out_raw.iloc[r_idx, 0]
        if pd.isna(compound):
            continue
        for regime, c_avg, c_sd, c_n in [("HH/LO", 1, 3, 4), ("LH/LO", 7, 9, 10), ("LH/HO", 13, 15, 16)]:
            avg_v = df_out_raw.iloc[r_idx, c_avg]
            sd_v = df_out_raw.iloc[r_idx, c_sd]
            n_v = df_out_raw.iloc[r_idx, c_n]
            regime_summary.append({
                "regime": regime,
                "compound": str(compound).strip(),
                "unit": "gCOD/L",
                "mean": round(float(avg_v), 4) if pd.notna(avg_v) else None,
                "sd": round(float(sd_v), 4) if pd.notna(sd_v) else None,
                "n_samples": int(n_v) if pd.notna(n_v) else None,
            })

    # Parse kinetic sheets (intra-cycle time-series in gCOD/L)
    kinetics_frames: dict[str, pd.DataFrame] = {}
    kinetics_stats: dict[str, list[dict[str, Any]]] = {}
    for regime, sh in [("HH/LO", "Kinetics - HHLO"), ("LH/LO", "Kinetics - LHLO"), ("LH/HO", "Kinetics - LHHO")]:
        df_k = pd.read_excel(wb_path, sheet_name=sh, header=1, engine="openpyxl").dropna(how="all")
        df_k["Regime"] = regime
        kinetics_frames[regime] = df_k
        cols = [c for c in ["pH", "Lactic acid (gCOD/L)", "Ethanol (gCOD/L)", "C2 (gCOD/L)", "C4 (gCOD/L)", "C6 (gCOD/L)"] if c in df_k.columns]
        units = {c: ("pH" if c == "pH" else "gCOD/L") for c in cols}
        kinetics_stats[regime] = [asdict(s) for s in compute_descriptive_stats(df_k, columns=cols, units=units)]

    return {
        "dataset_id": "03_food_waste_fermentation",
        "provenance": {
            "origin": "100% primary experimental (University of Bath lab-scale duplicate SBRs)",
            "independent_operating_conditions": 3,
            "regimes": ["HH/LO", "LH/LO", "LH/HO"],
            "design_note": "Repeated measurements across duplicate reactors are NOT independent experiments.",
        },
        "steady_state_outcome_gCOD_L": regime_summary,
        "kinetics_descriptive_stats": kinetics_stats,
        "frames": {"kinetics": kinetics_frames, "outcome_raw": df_out_raw},
    }


def _extract_gasification_runs_summary(dataset_dir: Path) -> pd.DataFrame:
    """Extract verified per-run gasification summary rows from Results/Flow/MaterialBalance sheets."""
    rows: list[dict[str, Any]] = []

    # Read 800 C Results summary (6 experimental runs)
    wb_800 = openpyxl.load_workbook(dataset_dir / "Results @800 C.xlsx", read_only=True, data_only=True)
    ws_800_syngas = list(wb_800["Syn Gas Yield-Tar-Solid Residue"].iter_rows(values_only=True))
    ws_800_h2 = list(wb_800["Hydrogen Yield"].iter_rows(values_only=True))
    wb_800.close()

    # Rows 1..4 in Syn Gas Yield-Tar-Solid Residue: Steam Rate, Syn Gas Yield (m3/Kg), Tar (gm), Solid Residue (gm)
    sr_800 = ws_800_syngas[0][2:8]
    sy_800 = ws_800_syngas[1][2:8]
    tar_800 = ws_800_syngas[2][2:8]
    char_800 = ws_800_syngas[3][2:8]
    h2_800 = ws_800_h2[3][2:8]

    for sr, sy, h2y, tar_g, char_g in zip(sr_800, sy_800, h2_800, tar_800, char_800):
        is_anom = sr == 0.5  # FWG8-10 SR0.5 (30) 17.3.20 has -257.379 gm dilute liquid in Material Balance @800 C
        rows.append({
            "temperature_C": 800,
            "steam_rate_ml_min": float(sr),
            "gas_yield_m3_kg": float(sy) if sy is not None else np.nan,
            "h2_yield_m3_kg": float(h2y) if h2y is not None else np.nan,
            "tar_g": float(tar_g) if tar_g is not None else np.nan,
            "char_g": float(char_g) if char_g is not None else np.nan,
            "anomaly_flag": is_anom,
            "anomaly_note": "Material Balance @800 C SR0.5 records -257.379 g dilute liquid / -258.194 g water" if is_anom else "",
        })

    # Read 700 C individual run sheets from FWG Gas Flow Rate@700 C.xlsx for complete run coverage
    wb_700_gf = openpyxl.load_workbook(dataset_dir / "FWG Gas Flow Rate@700 C.xlsx", read_only=True, data_only=True)
    for sh in wb_700_gf.sheetnames:
        if sh == "Combined Gas Yield":
            continue
        ws_rows = list(wb_700_gf[sh].iter_rows(min_row=1, max_row=6, values_only=True))
        header_info = str(ws_rows[0][2] or "")
        # Extract steam rate from sheet name (e.g. 'FWG SR 0.46 5.10.19')
        parts = sh.split()
        sr_val = None
        for p in parts:
            cleaned = p.replace("R1", "").replace("R2", "").replace("R", "")
            try:
                sr_val = float(cleaned)
                break
            except ValueError:
                continue
        # Cell r4c4 = biomass weight (gm), r4c7/8 = gas yield (m3/kg)
        biomass_g = None
        gas_yield = None
        if len(ws_rows) >= 4:
            for idx, v in enumerate(ws_rows[3]):
                if isinstance(v, (int, float)) and v > 5:
                    biomass_g = float(v)
                    break
            for idx, v in enumerate(ws_rows[3]):
                if isinstance(v, str) and "m3/kg" in v.lower() and idx > 0:
                    cand = ws_rows[3][idx - 1]
                    if isinstance(cand, (int, float)):
                        gas_yield = float(cand)
                        break
        is_anom = (biomass_g is not None and biomass_g > 100) or ("0.115 18.10.19" in sh) or ("0.75 14.1.20" in sh)
        note = ""
        if biomass_g is not None and biomass_g > 100:
            note = f"Anomalous biomass weight entry ({biomass_g} g vs ~30.13 g in Material Balance)"
        elif "0.75 14.1.20" in sh:
            note = "Material Balance @700 C records 130.133 g vs 30.133 g in Gas Flow Rate"
        elif "0.115 18.10.19" in sh:
            note = "Sheet header notes SR: 0.23 ml/min while tab name says SR 0.115"
        rows.append({
            "temperature_C": 700,
            "steam_rate_ml_min": sr_val if sr_val is not None else np.nan,
            "gas_yield_m3_kg": gas_yield if gas_yield is not None else np.nan,
            "h2_yield_m3_kg": np.nan,
            "tar_g": np.nan,
            "char_g": np.nan,
            "anomaly_flag": is_anom,
            "anomaly_note": note,
            "sheet_name": sh,
            "biomass_g_in_flow_sheet": biomass_g,
        })
    wb_700_gf.close()

    return pd.DataFrame(rows)


def analyze_dataset_4(dataset_dir: Path) -> dict[str, Any]:
    """Parametric and anomaly-flagged analysis for Dataset 4 (Food Waste Gasification)."""
    df_runs = _extract_gasification_runs_summary(dataset_dir)
    units = {
        "steam_rate_ml_min": "mL/min",
        "gas_yield_m3_kg": "m3/kg biomass",
        "h2_yield_m3_kg": "m3/kg biomass",
    }
    stats_all = compute_descriptive_stats(
        df_runs,
        columns=["steam_rate_ml_min", "gas_yield_m3_kg", "h2_yield_m3_kg"],
        units=units,
    )
    temp_cmp = compare_groups(
        df_runs,
        group_col="temperature_C",
        target_col="gas_yield_m3_kg",
        unit="m3/kg biomass",
        extra_warnings=[
            "Single kitchen food waste batch (no feedstock variation); CC BY NC 3.0 non-commercial license.",
            f"{int(df_runs['anomaly_flag'].sum())} run(s) carry preserved raw measurement/entry anomalies (retained, not removed).",
        ],
    )
    anomalies = df_runs[df_runs["anomaly_flag"]].to_dict(orient="records")

    return {
        "dataset_id": "04_food_waste_gasification",
        "license": "CC BY NC 3.0",
        "provenance": {
            "origin": "100% primary experimental steam gasification (BSS 8-10 kitchen food waste)",
            "temperatures_C": [700, 800],
            "run_rows_extracted": int(len(df_runs)),
        },
        "descriptive_stats": [asdict(s) for s in stats_all],
        "gas_yield_by_temperature": asdict(temp_cmp),
        "flagged_anomalies": anomalies,
        "frames": {"runs": df_runs},
    }


def analyze_dataset_5(dataset_dir: Path) -> dict[str, Any]:
    """Separate analysis for BIO4AFRICA primary experimental HTC & combined ML database."""
    hc_path = dataset_dir / "Hydrochar Characterization.xlsx"
    ml_path = dataset_dir / "Machine learning database.xlsx"

    # 1. Primary experimental IHE Delft assay sheet
    df_hc = pd.read_excel(hc_path, sheet_name="Process parameters, Mass yield,", header=5, engine="openpyxl").dropna(how="all")
    hc_units = {
        "Temperature (°C)": "degC",
        "Residence time (h)": "h",
        "Biomass loading (%)": "%",
        "Stirring rate (rpm)": "rpm",
        "Mass yield (%)": "%",
        "BET Surface area (m2/g)": "m2/g",
    }
    hc_stats = compute_descriptive_stats(df_hc, columns=list(hc_units.keys()), units=hc_units)

    # 2. Combined experimental + literature ML database (MAIN & linked)
    df_main = pd.read_excel(ml_path, sheet_name="Database (MAIN)", engine="openpyxl")
    df_linked = pd.read_excel(ml_path, sheet_name="Database_linked", engine="openpyxl")
    empty_linked_cols = [str(c) for c in df_linked.columns if df_linked[c].isna().all()]

    main_units = {
        "T": "degC",
        "RT": "min",
        "BW": "biomass-to-water ratio",
        "C_B": "wt%",
        "O_B": "wt%",
        "Ash_B": "wt%",
        "C_h": "wt%",
        "Ash_h": "wt%",
        "Yield_h": "wt%",
    }
    main_stats = compute_descriptive_stats(df_main, columns=list(main_units.keys()), units=main_units)

    # Report raw Feedstock type labels as-is (highlighting trailing whitespace variants without altering source)
    raw_feedstock_counts = df_main["Feedstock type"].value_counts(dropna=False).to_dict()
    whitespace_yield_count = sum(1 for v in df_main["Yield_h"].tolist() if isinstance(v, str) and v.strip() == "")

    main_corr = compute_correlations(
        df_main,
        columns=["T", "RT", "BW", "C_B", "O_B", "Ash_B", "C_h", "Ash_h", "Yield_h"],
        method="spearman",
        min_pairwise_n=30,
        extra_warnings=[
            "Database (MAIN) combines IHE experimental + literature HTC records (464 unique feedstock-condition tuples in 502 rows).",
            f"Yield_h contains {whitespace_yield_count} whitespace-only cell(s) excluded as NaN (never 0).",
        ],
    )

    feedstock_cmp = compare_groups(
        df_main,
        group_col="Feedstock type",
        target_col="Yield_h",
        unit="wt% hydrochar yield",
        extra_warnings=[
            "Raw Feedstock type labels preserved unmodified (note trailing-space duplicates like 'Food waste ' vs 'Food waste').",
        ],
    )

    return {
        "dataset_id": "05_bio4africa_hydrochar_characterisation",
        "provenance": {
            "hydrochar_characterization_xlsx": "100% primary experimental (IHE Delft BIO4AFRICA, n=60 samples)",
            "machine_learning_database_xlsx": "Combined IHE experimental + literature-derived HTC records (n=502 rows)",
        },
        "data_hygiene_flags": {
            "yield_h_whitespace_only_cells": whitespace_yield_count,
            "raw_feedstock_type_counts": raw_feedstock_counts,
            "empty_columns_in_database_linked": empty_linked_cols,
            "exact_duplicate_rows_in_main": int(df_main.duplicated().sum()),
        },
        "experimental_hc_stats": [asdict(s) for s in hc_stats],
        "combined_main_stats": [asdict(s) for s in main_stats],
        "combined_main_spearman_correlations": asdict(main_corr),
        "combined_main_yield_by_raw_feedstock_type": asdict(feedstock_cmp),
        "frames": {"hc": df_hc, "main": df_main},
    }


def run_all_experimental_analyses(
    datasets_root: Path = Path("data/datasets"),
    reports_root: Path = Path("reports/analysis"),
) -> dict[str, Any]:
    """Run safeguarded analyses across all five datasets and persist JSON/MD summaries."""
    reports_root.mkdir(parents=True, exist_ok=True)
    results = {
        "ds1": analyze_dataset_1(datasets_root / "01_biomass_hydrothermal_conversion"),
        "ds2": analyze_dataset_2(datasets_root / "02_food_waste_hydrothermal_conversion"),
        "ds3": analyze_dataset_3(datasets_root / "03_food_waste_fermentation"),
        "ds4": analyze_dataset_4(datasets_root / "04_food_waste_gasification"),
        "ds5": analyze_dataset_5(datasets_root / "05_bio4africa_hydrochar_characterisation"),
    }

    # Strip non-serializable DataFrames before saving JSON summary
    serializable = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "datasets": {
            k: {kk: vv for kk, vv in v.items() if kk != "frames"}
            for k, v in results.items()
        },
    }
    json_path = reports_root / "experimental_analysis_summary.json"
    json_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return results
