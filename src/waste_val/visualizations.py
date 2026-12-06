"""Reusable, provenance-annotated scientific plotting utilities.

Uses Matplotlib and Seaborn with a headless-safe Agg backend, preserves missing
values (never substituting zero), and enforces compatibility checks before
generating comparative plots.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

# Ensure Matplotlib uses a writable cache directory in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_waste_val"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from waste_val.experimental_stats import (
    IncompatibleComparisonError,
    UnresolvedMeasurementError,
    coerce_numeric_strict,
    summarize_missingness,
)

sns.set_theme(style="whitegrid", context="notebook")


def _apply_scientific_annotations(
    fig: plt.Figure,
    ax: plt.Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    sample_note: str,
    provenance_note: str,
) -> None:
    """Apply consistent title, axis labels, sample count, and provenance footer."""
    ax.set_title(f"{title}\n({sample_note})", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    fig.text(
        0.5,
        0.01,
        provenance_note,
        ha="center",
        va="bottom",
        fontsize=8,
        color="#444444",
        style="italic",
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))


def _save_or_return(fig: plt.Figure, output_path: Path | None) -> Path | plt.Figure:
    """Save figure to PNG if output_path is provided and close to free memory."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path
    return fig


def plot_missingness_bar(
    df: pd.DataFrame,
    title: str,
    provenance_note: str,
    output_path: Path | None = None,
    top_n: int = 25,
) -> Path | plt.Figure:
    """Plot per-column missingness percentages (NaN + whitespace-only tracked)."""
    miss_df = summarize_missingness(df)
    miss_df["effective_missing_pct"] = (
        (miss_df["missing_count"] + miss_df["whitespace_only_count"]) / miss_df["total_rows"].replace(0, np.nan) * 100.0
    ).fillna(0.0)
    miss_df = miss_df.sort_values("effective_missing_pct", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.32 * len(miss_df) + 1.5)))
    sns.barplot(data=miss_df, x="effective_missing_pct", y="column", color="#d95f02", ax=ax)
    ax.set_xlim(0, 105)
    for bar, (_, row) in zip(ax.patches, miss_df.iterrows()):
        ax.text(
            min(bar.get_width() + 1.2, 101),
            bar.get_y() + bar.get_height() / 2,
            f"{row['effective_missing_pct']:.1f}% (n_valid={int(row['valid_count'])})",
            va="center",
            fontsize=8,
        )
    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title=title,
        xlabel="Missing or Whitespace-Only Cells (%)",
        ylabel="Dataset Column",
        sample_note=f"Total rows={len(df)}, top {len(miss_df)} columns by missingness",
        provenance_note=provenance_note,
    )
    return _save_or_return(fig, output_path)


def plot_histogram_distribution(
    df: pd.DataFrame,
    column: str,
    unit: str,
    title: str,
    provenance_note: str,
    output_path: Path | None = None,
    bins: int = 25,
) -> Path | plt.Figure:
    """Plot histogram and summary markers over valid non-missing observations."""
    if not unit or unit.strip().lower() in {"unknown", "unresolved"}:
        raise UnresolvedMeasurementError(f"Cannot plot distribution for '{column}' without a verified unit.")
    num_s, skipped, ws = coerce_numeric_strict(df[column])
    valid = num_s.dropna()
    if valid.empty:
        raise ValueError(f"No valid numeric observations in column '{column}' to plot.")

    fig, ax = plt.subplots(figsize=(8, 5))
    use_kde = len(valid) >= 8 and float(valid.std(ddof=1)) > 0
    sns.histplot(valid, bins=bins, kde=use_kde, color="#1b9e77", edgecolor="white", ax=ax)
    mean_v = float(valid.mean())
    med_v = float(valid.median())
    ax.axvline(mean_v, color="#d95f02", linestyle="--", linewidth=1.8, label=f"Mean = {mean_v:.2f} {unit}")
    ax.axvline(med_v, color="#7570b3", linestyle="-.", linewidth=1.8, label=f"Median = {med_v:.2f} {unit}")
    ax.legend(loc="best", frameon=True)

    extra = f"; excluded {ws} whitespace, {skipped} non-numeric" if (ws or skipped) else ""
    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title=title,
        xlabel=f"{column} ({unit})",
        ylabel="Observation Count",
        sample_note=f"n_valid={len(valid)}, missing={len(df) - len(valid)}{extra}",
        provenance_note=provenance_note,
    )
    return _save_or_return(fig, output_path)


def plot_grouped_boxplot(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    unit: str,
    title: str,
    provenance_note: str,
    output_path: Path | None = None,
    process_col: str | None = None,
    yield_basis_col: str | None = None,
    anomaly_col: str | None = None,
    top_k_groups: int = 10,
) -> Path | plt.Figure:
    """Plot box plot across scientifically comparable groups after compatibility checks."""
    if not unit or unit.strip().lower() in {"unknown", "unresolved"}:
        raise UnresolvedMeasurementError(f"Cannot compare '{target_col}' without verified measurement unit.")
    if process_col and process_col in df.columns and df[process_col].dropna().nunique() > 1:
        raise IncompatibleComparisonError(f"Refusing boxplot across mixed process types in '{process_col}'.")
    if yield_basis_col and yield_basis_col in df.columns and df[yield_basis_col].dropna().nunique() > 1:
        raise IncompatibleComparisonError(f"Refusing boxplot across mixed yield bases in '{yield_basis_col}'.")

    num_target, _, _ = coerce_numeric_strict(df[target_col])
    plot_df = pd.DataFrame({
        "group": df[group_col].astype("object"),
        "target": num_target,
    })
    if anomaly_col and anomaly_col in df.columns:
        plot_df["anomaly"] = df[anomaly_col].fillna(False).astype(bool)
    else:
        plot_df["anomaly"] = False

    plot_df = plot_df.dropna(subset=["group", "target"])
    if plot_df.empty:
        raise ValueError(f"No valid paired observations for '{group_col}' and '{target_col}'.")

    top_groups = plot_df["group"].value_counts().head(top_k_groups).index.tolist()
    plot_df = plot_df[plot_df["group"].isin(top_groups)].copy()
    plot_df["group_str"] = plot_df["group"].astype(str)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.boxplot(data=plot_df, x="group_str", y="target", color="#a6cee3", showfliers=False, ax=ax)

    normal_df = plot_df[~plot_df["anomaly"]]
    anom_df = plot_df[plot_df["anomaly"]]
    if not normal_df.empty:
        sns.stripplot(
            data=normal_df,
            x="group_str",
            y="target",
            color="#1f78b4",
            alpha=0.55,
            size=4.5,
            jitter=0.2,
            label="Valid observation",
            ax=ax,
        )
    if not anom_df.empty:
        sns.stripplot(
            data=anom_df,
            x="group_str",
            y="target",
            color="#e31a1c",
            marker="X",
            size=9,
            jitter=0.1,
            label="Flagged anomaly (preserved unmodified)",
            ax=ax,
        )
    if not normal_df.empty or not anom_df.empty:
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="best", frameon=True)

    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title=title,
        xlabel=group_col,
        ylabel=f"{target_col} ({unit})",
        sample_note=f"n_valid={len(plot_df)} across {plot_df['group_str'].nunique()} group(s)",
        provenance_note=provenance_note,
    )
    return _save_or_return(fig, output_path)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: list[str],
    title: str,
    provenance_note: str,
    output_path: Path | None = None,
    method: str = "spearman",
    min_pairwise_n: int = 10,
) -> Path | plt.Figure:
    """Plot lower-triangle correlation heatmap with pairwise sample-size gating."""
    cols = [c for c in columns if c in df.columns]
    num_df = pd.DataFrame({c: coerce_numeric_strict(df[c])[0] for c in cols}, index=df.index)
    corr = num_df.corr(method=method, min_periods=min_pairwise_n)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(max(7.0, 0.9 * len(cols) + 2), max(5.5, 0.75 * len(cols) + 2)))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.5,
        cbar_kws={"label": f"{method.title()} r"},
        ax=ax,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title=title,
        xlabel="Variables",
        ylabel="Variables",
        sample_note=f"Method={method.title()}, min_pairwise_n={min_pairwise_n}, max_rows={len(df)}",
        provenance_note=f"{provenance_note} | Caveat: Correlation does not imply causation.",
    )
    return _save_or_return(fig, output_path)


def plot_scatter_relationship(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_unit: str,
    y_unit: str,
    title: str,
    provenance_note: str,
    output_path: Path | None = None,
    hue_col: str | None = None,
    anomaly_col: str | None = None,
) -> Path | plt.Figure:
    """Plot scatter relationship with optional grouping hue and flagged anomaly overlay."""
    if not x_unit or not y_unit:
        raise UnresolvedMeasurementError("Both x_unit and y_unit must be explicitly specified.")
    x_num, _, _ = coerce_numeric_strict(df[x_col])
    y_num, _, _ = coerce_numeric_strict(df[y_col])

    work = pd.DataFrame({"x": x_num, "y": y_num})
    if hue_col and hue_col in df.columns:
        work["hue"] = df[hue_col].astype("object").fillna("Missing")
    if anomaly_col and anomaly_col in df.columns:
        work["anomaly"] = df[anomaly_col].fillna(False).astype(bool)
    else:
        work["anomaly"] = False

    work = work.dropna(subset=["x", "y"])
    if work.empty:
        raise ValueError(f"No valid (x, y) pairs for '{x_col}' vs '{y_col}'.")

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    normal = work[~work["anomaly"]]
    anom = work[work["anomaly"]]

    if "hue" in work.columns:
        sns.scatterplot(data=normal, x="x", y="y", hue="hue", alpha=0.75, s=55, ax=ax)
    else:
        sns.scatterplot(data=normal, x="x", y="y", color="#1f78b4", alpha=0.75, s=55, label="Observation", ax=ax)

    if not anom.empty:
        ax.scatter(
            anom["x"],
            anom["y"],
            color="#e31a1c",
            marker="X",
            s=110,
            zorder=5,
            label="Flagged anomaly (preserved unmodified)",
        )
    ax.legend(loc="best", frameon=True)

    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title=title,
        xlabel=f"{x_col} ({x_unit})",
        ylabel=f"{y_col} ({y_unit})",
        sample_note=f"n_valid={len(work)}, flagged_anomalies={int(work['anomaly'].sum())}",
        provenance_note=provenance_note,
    )
    return _save_or_return(fig, output_path)


def plot_process_condition_vs_outcome(
    df: pd.DataFrame,
    condition_col: str,
    outcome_col: str,
    condition_unit: str,
    outcome_unit: str,
    title: str,
    provenance_note: str,
    output_path: Path | None = None,
    series_col: str | None = None,
    anomaly_col: str | None = None,
) -> Path | plt.Figure:
    """Plot process condition vs measured outcome (line/markers by series + anomaly markers)."""
    if not condition_unit or not outcome_unit:
        raise UnresolvedMeasurementError("Condition and outcome units must be explicitly specified.")
    c_num, _, _ = coerce_numeric_strict(df[condition_col])
    o_num, _, _ = coerce_numeric_strict(df[outcome_col])

    work = pd.DataFrame({"cond": c_num, "out": o_num})
    if series_col and series_col in df.columns:
        work["series"] = df[series_col].astype(str)
    else:
        work["series"] = "All runs"
    if anomaly_col and anomaly_col in df.columns:
        work["anomaly"] = df[anomaly_col].fillna(False).astype(bool)
    else:
        work["anomaly"] = False

    work = work.dropna(subset=["cond", "out"]).sort_values("cond")
    if work.empty:
        raise ValueError(f"No valid pairs for '{condition_col}' vs '{outcome_col}'.")

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for s_label, sub in work[~work["anomaly"]].groupby("series"):
        # Aggregate repeated condition values only for visual trend line; keep all points visible
        ax.scatter(sub["cond"], sub["out"], s=50, alpha=0.8, label=f"{s_label} (n={len(sub)})")
        if sub["cond"].nunique() >= 2:
            trend = sub.groupby("cond", as_index=False)["out"].mean()
            ax.plot(trend["cond"], trend["out"], linestyle="--", alpha=0.65)

    anom = work[work["anomaly"]]
    if not anom.empty:
        ax.scatter(
            anom["cond"],
            anom["out"],
            color="#e31a1c",
            marker="X",
            s=115,
            zorder=6,
            label=f"Flagged anomaly (n={len(anom)}, preserved unmodified)",
        )
    ax.legend(loc="best", frameon=True)

    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title=title,
        xlabel=f"{condition_col} ({condition_unit})",
        ylabel=f"{outcome_col} ({outcome_unit})",
        sample_note=f"n_valid={len(work)}, series={work['series'].nunique()}",
        provenance_note=provenance_note,
    )
    return _save_or_return(fig, output_path)


def generate_all_dataset_plots(
    analysis_results: dict[str, Any],
    reports_root: Path = Path("reports/analysis"),
) -> dict[str, list[str]]:
    """Generate safeguarded scientific visualisations for all five datasets."""
    generated: dict[str, list[str]] = {}

    # 1. Dataset 1: Biomass Hydrothermal Conversion (strictly stratified HTL + dry feedstock)
    ds1_dir = reports_root / "01_biomass_hydrothermal_conversion"
    htl_dry = analysis_results["ds1"]["frames"]["htl_dry"]
    ds1_plots = [
        str(plot_histogram_distribution(
            htl_dry,
            column="Yield_biooil_wt_pct",
            unit="wt% of dry feedstock",
            title="HTL Bio-oil Yield Distribution (Dry Feedstock Basis Only)",
            provenance_note="[Experimental Data / Literature Compilation] Stratified to process_subtype=='HTL' & yield_basis=='wt% of dry feedstock'.",
            output_path=ds1_dir / "htl_dry_biooil_distribution.png",
        )),
        str(plot_grouped_boxplot(
            htl_dry,
            group_col="Family_std",
            target_col="Yield_biooil_wt_pct",
            unit="wt% of dry feedstock",
            title="HTL Bio-oil Yield Across Biomass Families (Dry Feedstock Basis)",
            provenance_note="[Experimental Data / Literature Compilation] Stratified to HTL + dry feedstock; excludes HTC/solvothermal/daf runs.",
            output_path=ds1_dir / "htl_dry_biooil_by_family_boxplot.png",
            process_col="process_subtype",
            yield_basis_col="yield_basis",
        )),
        str(plot_scatter_relationship(
            htl_dry,
            x_col="T_reaction_C",
            y_col="Yield_biooil_wt_pct",
            x_unit="degC",
            y_unit="wt% of dry feedstock",
            title="Reaction Temperature vs HTL Bio-oil Yield (Author-Imputed Lignin Flagged)",
            provenance_note="[Experimental Data / Literature Compilation] Color indicates upstream author Lignin_imputed flag.",
            hue_col="Lignin_imputed",
            output_path=ds1_dir / "htl_dry_temperature_vs_biooil.png",
        )),
        str(plot_correlation_heatmap(
            htl_dry,
            columns=["T_reaction_C", "t_residence_min", "Lignin_feed_wt_pct", "C_feed_wt_pct", "Yield_biooil_wt_pct", "Yield_char_wt_pct"],
            title="Spearman Correlations: HTL (Dry Feedstock Basis)",
            provenance_note="[Experimental Data / Literature Compilation] HTL + wt% of dry feedstock only.",
            min_pairwise_n=20,
            output_path=ds1_dir / "htl_dry_correlation_heatmap.png",
        )),
    ]
    generated["01_biomass_hydrothermal_conversion"] = ds1_plots

    # 2. Dataset 2: Food Waste Hydrothermal Conversion (audit & provenance plots only; yield plots excluded)
    ds2_dir = reports_root / "02_food_waste_hydrothermal_conversion"
    df_res = analysis_results["ds2"]["frames"]["resume"]
    p2_miss = str(plot_missingness_bar(
        df_res,
        title="Dataset 2 (Resume Sheet) Missingness Audit",
        provenance_note="[Experimental Data + Literature] Yield columns excluded from cross-study comparison due to unresolved units/Method.",
        output_path=ds2_dir / "resume_missingness.png",
    ))
    # Provenance & Method breakdown bar plot
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    prov_series = df_res["Ref"].apply(lambda v: "This work (Primary)" if v == "This work" else "Literature-derived")
    ct = pd.crosstab(prov_series, df_res["Method"].astype(str))
    ct.plot(kind="bar", ax=ax, color=["#1b9e77", "#7570b3"])
    ax.legend(title="Undocumented Method Code", frameon=True)
    plt.setp(ax.get_xticklabels(), rotation=0)
    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title="Dataset 2 Origin vs Undocumented Method Code Breakdown",
        xlabel="Record Provenance Category",
        ylabel="Record Count",
        sample_note=f"Total rows={len(df_res)} (Primary=60, Literature=183)",
        provenance_note="[Experimental Data + Literature] Partially verified: yield comparisons suspended pending Method 1 vs 2 & unit resolution.",
    )
    p2_prov = str(_save_or_return(fig, ds2_dir / "provenance_and_method_breakdown.png"))
    generated["02_food_waste_hydrothermal_conversion"] = [p2_miss, p2_prov]

    # 3. Dataset 3: Food Waste Fermentation (steady-state regime outcomes + repeated-measures kinetics)
    ds3_dir = reports_root / "03_food_waste_fermentation"
    steady_df = pd.DataFrame(analysis_results["ds3"]["steady_state_outcome_gCOD_L"])
    focus_compounds = ["Lactic acid", "Ethanol", "C2", "C3", "C4", "C6"]
    steady_sub = steady_df[steady_df["compound"].isin(focus_compounds)].copy()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.barplot(data=steady_sub, x="compound", y="mean", hue="regime", palette="Set2", ax=ax)
    ax.legend(title="Operating Regime (Duplicate Reactors)", frameon=True)
    _apply_scientific_annotations(
        fig=fig,
        ax=ax,
        title="Steady-State Fermentation Product Concentrations Across 3 Regimes",
        xlabel="Fermentation Product",
        ylabel="Concentration (gCOD/L)",
        sample_note="3 independent operating conditions (HH/LO, LH/LO, LH/HO) in duplicate SBRs",
        provenance_note="[Experimental Data] De Groof et al. (2020) Bath Archive. Repeated cycle samples are not independent experiments.",
    )
    p3_steady = str(_save_or_return(fig, ds3_dir / "steady_state_outcomes_by_regime.png"))

    kin_frames = pd.concat(analysis_results["ds3"]["frames"]["kinetics"].values(), ignore_index=True)
    p3_kin = str(plot_process_condition_vs_outcome(
        kin_frames,
        condition_col="Time (hours) - after feed",
        outcome_col="Ethanol (gCOD/L)",
        condition_unit="hours after feed",
        outcome_unit="gCOD/L",
        series_col="Regime",
        title="Intra-Cycle Ethanol Kinetics (Repeated Measures Across 3 Regimes)",
        provenance_note="[Experimental Data] Time-series cycle trajectories from duplicate reactors; not independent i.i.d. points.",
        output_path=ds3_dir / "kinetics_ethanol_trajectories.png",
    ))
    generated["03_food_waste_fermentation"] = [p3_steady, p3_kin]

    # 4. Dataset 4: Food Waste Gasification (explicitly identifying flagged anomalies)
    ds4_dir = reports_root / "04_food_waste_gasification"
    df_runs4 = analysis_results["ds4"]["frames"]["runs"]
    ds4_plots = [
        str(plot_process_condition_vs_outcome(
            df_runs4,
            condition_col="steam_rate_ml_min",
            outcome_col="gas_yield_m3_kg",
            condition_unit="mL/min",
            outcome_unit="m3/kg biomass",
            series_col="temperature_C",
            anomaly_col="anomaly_flag",
            title="Steam Rate vs Syngas Yield (700 C & 800 C; Anomalous Runs Flagged)",
            provenance_note="[Experimental Data] CC BY NC 3.0. Single kitchen FW batch; red X marks preserved anomalous runs.",
            output_path=ds4_dir / "steam_rate_vs_gas_yield_with_anomalies.png",
        )),
        str(plot_grouped_boxplot(
            df_runs4,
            group_col="temperature_C",
            target_col="gas_yield_m3_kg",
            unit="m3/kg biomass",
            anomaly_col="anomaly_flag",
            title="Syngas Yield by Gasification Temperature (Anomalies Highlighted)",
            provenance_note="[Experimental Data] CC BY NC 3.0. Preserves raw anomalies (e.g., 130.13g entry & -257.38g @800C liquid balance).",
            output_path=ds4_dir / "temperature_vs_gas_yield_boxplot.png",
        )),
    ]
    generated["04_food_waste_gasification"] = ds4_plots

    # 5. Dataset 5: BIO4AFRICA Hydrochar Characterisation (experimental & combined separated)
    ds5_dir = reports_root / "05_bio4africa_hydrochar_characterisation"
    df_hc = analysis_results["ds5"]["frames"]["hc"]
    df_main = analysis_results["ds5"]["frames"]["main"]
    ds5_plots = [
        str(plot_scatter_relationship(
            df_hc,
            x_col="Temperature (°C)",
            y_col="Mass yield (%)",
            x_unit="degC",
            y_unit="wt%",
            title="BIO4AFRICA Experimental HTC: Temperature vs Hydrochar Mass Yield",
            provenance_note="[Experimental Data] IHE Delft batch unit (Hydrochar Characterization.xlsx); '-' & NaN excluded without zero-fill.",
            output_path=ds5_dir / "hc_experimental_mass_yield_vs_temp.png",
        )),
        str(plot_histogram_distribution(
            df_main,
            column="Yield_h",
            unit="wt%",
            title="BIO4AFRICA Combined Database (MAIN): Hydrochar Yield Distribution",
            provenance_note="[Experimental Data + Literature] Combines IHE + literature HTC runs; 4 whitespace cells in Yield_h excluded as NaN.",
            output_path=ds5_dir / "ml_main_yield_distribution.png",
        )),
        str(plot_correlation_heatmap(
            df_main,
            columns=["T", "RT", "BW", "C_B", "O_B", "Ash_B", "C_h", "Ash_h", "Yield_h"],
            title="Spearman Correlations: BIO4AFRICA Database (MAIN)",
            provenance_note="[Experimental Data + Literature] Repeated feedstock descriptors present across T/RT runs.",
            min_pairwise_n=30,
            output_path=ds5_dir / "ml_main_correlation_heatmap.png",
        )),
        str(plot_missingness_bar(
            df_main,
            title="BIO4AFRICA Database (MAIN) Missingness & Whitespace Audit",
            provenance_note="[Experimental Data + Literature] Whitespace-only cells in Yield_h counted as missing, never zero.",
            output_path=ds5_dir / "ml_main_missingness.png",
        )),
    ]
    generated["05_bio4africa_hydrochar_characterisation"] = ds5_plots

    return generated
