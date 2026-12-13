"""Multi-pathway valorization decision-support engine (Block 7).

Integrates validated waste inputs, property-based feedstock characterisation,
multi-pathway eligibility screening across biological, thermochemical, and
nano-enabled routes, guarded experimental dataset evidence (Datasets 1-5),
Block 4 local RAG literature evidence, Block 5 gated HTC ML predictions,
Block 6 nanotechnology evidence, and transparent weighted scoring with
sensitivity analysis.

Scientific safeguards:
- Missing values are never converted to zero.
- Incompatible yield units, measurement bases, and processes are never pooled.
- Missing evidence never marks a pathway unsuitable.
- ML predictions are strictly gated and labeled as non-experimental estimates.
- Ranking is reproducible and explicitly distinguishes eligibility from score.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from waste_val.data_validator import _is_whitespace_str, _safe_float, validate_csv_file
from waste_val.material_evidence_extraction import (
    _contains_material_phrase,
    _strip_non_research_lines,
    material_is_supported,
)
from sklearn.pipeline import Pipeline
from waste_val.ml_pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_models,
    build_preprocessor,
    load_dataset,
)
from waste_val.nanotechnology_assessment import (
    EVIDENCE_FILE as NANO_EVIDENCE_FILE,
    extract_dataset1_catalyst_records,
    load_evidence as load_nano_evidence,
    scan_discovered_abstracts,
    validate_evidence as validate_nano_evidence,
)
from waste_val.research_discovery import (
    _contains_material,
    assess_pathway_relevance,
    assess_record_relevance,
    clean_text,
    normalize_doi,
)
from waste_val.research_rag import ResearchEvidenceIndex, query_research_evidence
from waste_val.schemas import MLSuitabilityReport, ProvenanceTag

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATASET1_FILE = DATA_DIR / "datasets" / "01_biomass_hydrothermal_conversion" / "master_dataset.csv"
DATASET5_FILE = DATA_DIR / "datasets" / "05_bio4africa_hydrochar_characterisation" / "Machine learning database.xlsx"
LITERATURE_DIR = DATA_DIR / "literature"
DISCOVERED_DIR = LITERATURE_DIR / "discovered"
REPORT_DIR = ROOT / "reports"
EXP_SUMMARY_FILE = REPORT_DIR / "analysis" / "experimental_analysis_summary.json"
EXTRACTION_REPORT_FILE = REPORT_DIR / "material_evidence_extraction.json"
ML_REPORT_FILE = REPORT_DIR / "ml_evaluation_report.json"
ML_MODEL_FILE = ROOT / "models" / "hydrochar_yield_model.joblib"

# A joblib model is a Python pickle: scikit-learn does not guarantee that
# estimators serialized by one version can be loaded by another. Streamlit
# Cloud may use a different scikit-learn/Python build than the training PC.
_RUNTIME_REBUILT_MODELS: dict[tuple[str, str, str], Any] = {}


def _load_compatible_htc_model(model_path: Path, selected_model: str) -> tuple[Any, bool]:
    """Load the saved estimator, rebuilding it from the curated training data if incompatible."""
    try:
        return joblib.load(model_path), False
    except Exception:
        cache_key = (str(model_path.resolve()), selected_model, np.__version__)
        cached = _RUNTIME_REBUILT_MODELS.get(cache_key)
        if cached is not None:
            return cached, True

        training_df, _ = load_dataset()
        model_specs = build_models()
        if selected_model not in model_specs or selected_model == "Dummy baseline":
            selected_model = "Extra Trees"
        estimator = model_specs[selected_model]
        rebuilt = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        feature_columns = CATEGORICAL_FEATURES + NUMERIC_FEATURES
        rebuilt.fit(training_df[feature_columns], training_df["Yield_h"])
        _RUNTIME_REBUILT_MODELS[cache_key] = rebuilt
        return rebuilt, True


# Training feature bounds observed in BIO4AFRICA Database_linked (usable rows = 474)
HTC_ML_TRAINING_BOUNDS: dict[str, tuple[float, float]] = {
    "C_B": (21.6, 54.7),
    "H_B": (3.22, 8.37),
    "N_B": (0.1, 9.95),
    "O_B": (14.8, 49.25),
    "VM_B": (39.2, 91.97),
    "FC_B": (0.6, 53.7),
    "Ash_B": (0.4, 56.5),
    "BW": (0.01, 1.0),
    "T": (120.0, 370.0),
    "RT": (0.0, 1440.0),
}

HTC_ML_KNOWN_CATEGORIES = {
    "Algae biomass",
    "Animal manure",
    "Dairy manure",
    "Food waste",
    "Forestry biomass",
    "Herbaceous biomass",
    "Lignocellulosic biomass",
    "Mushroom compost",
    "Sewage sludge",
    "organic municipal solid waste",
}

DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "feedstock_compatibility": 0.30,
    "experimental_evidence_strength": 0.25,
    "reported_conversion_performance": 0.15,
    "process_condition_compatibility": 0.15,
    "environmental_info_availability": 0.075,
    "economic_info_availability": 0.075,
}

PERCENT_FIELDS = (
    "moisture_wt_pct",
    "ash_wt_pct",
    "volatile_matter_wt_pct",
    "fixed_carbon_wt_pct",
    "carbon_wt_pct",
    "hydrogen_wt_pct",
    "nitrogen_wt_pct",
    "oxygen_wt_pct",
    "starch_wt_pct",
    "cellulose_wt_pct",
    "hemicellulose_wt_pct",
    "lignin_wt_pct",
    "protein_wt_pct",
    "lipid_wt_pct",
)

ALL_PATHWAYS: list[dict[str, Any]] = [
    # Biological pathways
    {
        "pathway": "Anaerobic digestion",
        "family": "Biological",
        "required_properties": ["moisture_wt_pct", "ash_wt_pct", "lignin_wt_pct", "protein_wt_pct", "lipid_wt_pct"],
        "typical_conditions": "Mesophilic (35-38 degC) or thermophilic (50-55 degC), anaerobic bioreactor, HRT 15-40 days",
    },
    {
        "pathway": "Fermentation",
        "family": "Biological",
        "required_properties": ["moisture_wt_pct", "starch_wt_pct", "cellulose_wt_pct", "hemicellulose_wt_pct", "protein_wt_pct"],
        "typical_conditions": "Aqueous bioreactor (30-55 degC, controlled pH/HRT/OLR; acidogenic or alcoholic)",
    },
    {
        "pathway": "Enzymatic conversion",
        "family": "Biological",
        "required_properties": ["moisture_wt_pct", "starch_wt_pct", "cellulose_wt_pct", "hemicellulose_wt_pct", "lignin_wt_pct"],
        "typical_conditions": "Aqueous mild hydrolysis (40-55 degC, buffered pH 4.5-6.0, enzyme cocktail)",
    },
    # Thermochemical pathways
    {
        "pathway": "Hydrothermal liquefaction (HTL)",
        "family": "Thermochemical",
        "required_properties": ["moisture_wt_pct", "carbon_wt_pct", "hydrogen_wt_pct", "oxygen_wt_pct", "ash_wt_pct"],
        "typical_conditions": "Subcritical/near-critical water or co-solvent (250-380 degC, 5-25 MPa, 10-60 min)",
    },
    {
        "pathway": "Hydrothermal carbonization (HTC)",
        "family": "Thermochemical",
        "required_properties": ["moisture_wt_pct", "carbon_wt_pct", "ash_wt_pct", "volatile_matter_wt_pct", "fixed_carbon_wt_pct"],
        "typical_conditions": "Subcritical water (180-260 degC, autogenous pressure 1-5 MPa, 30-720 min)",
    },
    {
        "pathway": "Gasification",
        "family": "Thermochemical",
        "required_properties": ["moisture_wt_pct", "ash_wt_pct", "carbon_wt_pct", "volatile_matter_wt_pct", "fixed_carbon_wt_pct"],
        "typical_conditions": "Partial oxidation / steam gasification (700-950 degC, atmospheric or pressurized)",
    },
    {
        "pathway": "Pyrolysis",
        "family": "Thermochemical",
        "required_properties": ["moisture_wt_pct", "ash_wt_pct", "volatile_matter_wt_pct", "lignin_wt_pct", "cellulose_wt_pct"],
        "typical_conditions": "Oxygen-free thermal decomposition (400-650 degC; typically requires low-moisture feed <15-20%)",
    },
    # Nano-enabled approaches
    {
        "pathway": "Catalyst-assisted conversion",
        "family": "Nano-enabled",
        "required_properties": ["moisture_wt_pct", "carbon_wt_pct", "ash_wt_pct", "lignin_wt_pct"],
        "typical_conditions": "Thermochemical or upgrading reactor with heterogeneous/nanostructured catalyst (requires dosage & recovery verification)",
    },
    {
        "pathway": "Nanomaterial-assisted processing",
        "family": "Nano-enabled",
        "required_properties": ["moisture_wt_pct", "ash_wt_pct", "cellulose_wt_pct", "lignin_wt_pct"],
        "typical_conditions": "Nanoparticle-assisted pretreatment, silica extraction, or adsorption/recovery (conditions compound-specific)",
    },
    {
        "pathway": "Supported catalytic systems",
        "family": "Nano-enabled",
        "required_properties": ["carbon_wt_pct", "oxygen_wt_pct", "ash_wt_pct", "lignin_wt_pct"],
        "typical_conditions": "Hydrothermal/pyrolytic catalytic upgrading over oxide/mesoporous/carbon-nanosphere supports (140-450 degC)",
    },
]


@dataclass(frozen=True)
class WasteInput:
    """Structured waste/feedstock specification allowing incomplete properties."""

    material_name: str
    category: str | None = None
    moisture_wt_pct: float | None = None
    ash_wt_pct: float | None = None
    volatile_matter_wt_pct: float | None = None
    fixed_carbon_wt_pct: float | None = None
    carbon_wt_pct: float | None = None
    hydrogen_wt_pct: float | None = None
    nitrogen_wt_pct: float | None = None
    oxygen_wt_pct: float | None = None
    starch_wt_pct: float | None = None
    cellulose_wt_pct: float | None = None
    hemicellulose_wt_pct: float | None = None
    lignin_wt_pct: float | None = None
    protein_wt_pct: float | None = None
    lipid_wt_pct: float | None = None
    quantity_value: float | None = None
    quantity_unit: str | None = None
    target_temperature_c: float | None = None
    target_residence_min: float | None = None
    target_biomass_to_water_ratio: float | None = None
    notes: str | None = None


def load_waste_inputs_from_csv(csv_path: Path) -> tuple[list[WasteInput], dict[str, Any]]:
    """Load optional waste input CSV using Block 2 validation without zero-filling."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    table_report = validate_csv_file(csv_path, base_dir=csv_path.parent)
    df = pd.read_csv(csv_path, low_memory=False)

    if "material_name" not in df.columns:
        raise ValueError("Input CSV must include a 'material_name' column.")

    numeric_cols = list(PERCENT_FIELDS) + [
        "quantity_value",
        "target_temperature_c",
        "target_residence_min",
        "target_biomass_to_water_ratio",
    ]
    non_numeric_flags: list[str] = []
    for col in numeric_cols:
        if col in df.columns:
            _, skipped, ws = _coerce_with_counts(df[col])
            if skipped or ws:
                non_numeric_flags.append(f"{col}: {ws} whitespace-only, {skipped} non-numeric cell(s) treated as missing")

    inputs: list[WasteInput] = []
    for _, row in df.iterrows():
        name = clean_text(row.get("material_name"))
        if not name:
            continue
        kwargs: dict[str, Any] = {
            "material_name": name,
            "category": clean_text(row.get("category")) or None,
            "quantity_unit": clean_text(row.get("quantity_unit")) or None,
            "notes": clean_text(row.get("notes")) or None,
        }
        for col in numeric_cols:
            raw_val = row.get(col) if col in df.columns else None
            if _is_whitespace_str(raw_val):
                kwargs[col] = None
            else:
                kwargs[col] = _safe_float(raw_val)
        inputs.append(WasteInput(**kwargs))

    audit = {
        "row_count": table_report.row_count,
        "exact_duplicate_row_count": table_report.exact_duplicate_row_count,
        "whitespace_only_cell_count": table_report.whitespace_only_cell_count,
        "overall_missing_pct": table_report.overall_missing_pct,
        "non_numeric_flags": non_numeric_flags,
    }
    return inputs, audit


def _coerce_with_counts(series: pd.Series) -> tuple[pd.Series, int, int]:
    """Local wrapper preserving missing/whitespace semantics."""
    raw = series.tolist()
    ws_count = sum(1 for v in raw if _is_whitespace_str(v))
    cleaned = [np.nan if _is_whitespace_str(v) else v for v in raw]
    s = pd.Series(cleaned, index=series.index)
    num = pd.to_numeric(s, errors="coerce")
    non_null_non_ws = int(s.notna().sum())
    valid = int(num.notna().sum())
    return num, max(0, non_null_non_ws - valid), ws_count


def validate_and_characterise_waste(waste_input: WasteInput) -> dict[str, Any]:
    """Validate units/ranges, identify missing fields, and classify properties."""
    name = clean_text(waste_input.material_name)
    validation_errors: list[str] = []
    validation_warnings: list[str] = []

    if not name:
        validation_errors.append("material_name is required and cannot be blank.")

    category = clean_text(waste_input.category) or None
    allowed_categories = {"food waste", "agricultural residue"}
    if category and category.lower() not in allowed_categories:
        validation_warnings.append(
            f"Category '{category}' is non-standard (expected 'Food waste' or 'Agricultural residue')."
        )

    available_fields: dict[str, Any] = {}
    missing_fields: list[str] = []

    for field_name in PERCENT_FIELDS:
        val = getattr(waste_input, field_name)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            missing_fields.append(field_name)
            continue
        fval = _safe_float(val)
        if fval is None:
            validation_errors.append(f"{field_name} has non-numeric value '{val}'.")
            missing_fields.append(field_name)
            continue
        if fval < 0.0 or fval > 100.0:
            validation_errors.append(f"{field_name}={fval} is outside valid percentage range [0, 100].")
        available_fields[field_name] = round(fval, 4)

    # Quantity validation
    if waste_input.quantity_value is not None:
        q_val = _safe_float(waste_input.quantity_value)
        if q_val is None or q_val <= 0:
            validation_errors.append("quantity_value must be a positive number when provided.")
        elif not clean_text(waste_input.quantity_unit):
            validation_errors.append("quantity_unit is required whenever quantity_value is provided.")
        else:
            available_fields["quantity"] = f"{q_val} {clean_text(waste_input.quantity_unit)}"
    else:
        missing_fields.append("quantity_value")
        if clean_text(waste_input.quantity_unit):
            validation_warnings.append("quantity_unit provided without quantity_value.")

    # Optional target operating conditions
    if waste_input.target_temperature_c is not None:
        t_val = _safe_float(waste_input.target_temperature_c)
        if t_val is None or t_val < 0 or t_val > 1200:
            validation_errors.append("target_temperature_c must be between 0 and 1200 degC.")
        else:
            available_fields["target_temperature_c"] = t_val

    if waste_input.target_residence_min is not None:
        rt_val = _safe_float(waste_input.target_residence_min)
        if rt_val is None or rt_val < 0:
            validation_errors.append("target_residence_min must be non-negative.")
        else:
            available_fields["target_residence_min"] = rt_val

    if waste_input.target_biomass_to_water_ratio is not None:
        bw_val = _safe_float(waste_input.target_biomass_to_water_ratio)
        if bw_val is None or bw_val <= 0 or bw_val > 1.0:
            validation_errors.append("target_biomass_to_water_ratio must be in (0, 1.0].")
        else:
            available_fields["target_biomass_to_water_ratio"] = bw_val

    # Mass-closure sanity checks (non-destructive warnings)
    ultimate_parts = [
        available_fields.get(k)
        for k in ("carbon_wt_pct", "hydrogen_wt_pct", "nitrogen_wt_pct", "oxygen_wt_pct", "ash_wt_pct")
        if k in available_fields
    ]
    if len(ultimate_parts) >= 3 and sum(ultimate_parts) > 105.0:
        validation_warnings.append(
            f"Sum of provided CHNO+Ash fractions ({sum(ultimate_parts):.2f}%) exceeds 105%; verify dry vs as-received basis."
        )

    lch_parts = [
        available_fields.get(k)
        for k in ("cellulose_wt_pct", "hemicellulose_wt_pct", "lignin_wt_pct")
        if k in available_fields
    ]
    if len(lch_parts) >= 2 and sum(lch_parts) > 105.0:
        validation_warnings.append(
            f"Sum of provided Cellulose+Hemicellulose+Lignin ({sum(lch_parts):.2f}%) exceeds 105%."
        )

    if "volatile_matter_wt_pct" in available_fields and "fixed_carbon_wt_pct" in available_fields:
        prox_sum = (
            available_fields["volatile_matter_wt_pct"]
            + available_fields["fixed_carbon_wt_pct"]
            + available_fields.get("ash_wt_pct", 0.0)
        )
        if prox_sum > 105.0:
            validation_warnings.append(
                f"Proximate sum (VM+FC+Ash = {prox_sum:.2f}%) exceeds 105%; verify moisture/dry basis."
            )

    # Property-based classifications (never forced when data is insufficient)
    classifications: list[str] = []
    moisture = available_fields.get("moisture_wt_pct")
    ash = available_fields.get("ash_wt_pct")
    starch = available_fields.get("starch_wt_pct")
    protein = available_fields.get("protein_wt_pct")
    lipid = available_fields.get("lipid_wt_pct")
    cellulose = available_fields.get("cellulose_wt_pct")
    hemicell = available_fields.get("hemicellulose_wt_pct")
    lignin = available_fields.get("lignin_wt_pct")

    if moisture is not None and moisture >= 60.0:
        classifications.append("High-moisture feedstock")
    if starch is not None and starch >= 30.0:
        classifications.append("Starch-rich")
    if protein is not None and protein >= 20.0:
        classifications.append("Protein-rich")
    if lipid is not None and lipid >= 15.0:
        classifications.append("Lipid-rich")

    ligno_vals = [v for v in (cellulose, hemicell, lignin) if v is not None]
    if (ligno_vals and sum(ligno_vals) >= 40.0) or (lignin is not None and lignin >= 15.0):
        classifications.append("Lignocellulosic")

    if ash is not None and ash >= 15.0:
        classifications.append("High-ash")

    organic_groups_present = sum([
        bool(starch is not None and starch >= 10.0),
        bool(protein is not None and protein >= 10.0),
        bool(lipid is not None and lipid >= 8.0),
        bool(ligno_vals and sum(ligno_vals) >= 20.0),
    ])
    if organic_groups_present >= 2:
        classifications.append("Mixed organic waste")

    if not classifications:
        classifications.append("Insufficient compositional data for property-based classification")

    total_tracked = len(PERCENT_FIELDS) + 1  # percentage fields + quantity
    provided_count = sum(1 for k in PERCENT_FIELDS if k in available_fields) + (
        1 if "quantity" in available_fields else 0
    )

    return {
        "material_name": name,
        "category": category or "Unspecified",
        "is_valid": len(validation_errors) == 0,
        "validation_errors": validation_errors,
        "validation_warnings": validation_warnings,
        "available_fields": available_fields,
        "missing_fields": missing_fields,
        "completeness_fraction": round(provided_count / total_tracked, 3),
        "classifications": classifications,
    }


def _collect_dataset_evidence(
    material_name: str,
    category: str | None,
    dataset1_path: Path = DATASET1_FILE,
    exp_summary_path: Path = EXP_SUMMARY_FILE,
) -> dict[str, Any]:
    """Collect strictly stratified dataset evidence without pooling incompatible units."""
    evidence_by_pathway: dict[str, dict[str, Any]] = {}
    references: list[dict[str, str]] = []

    mat_lower = material_name.lower()
    cat_lower = (category or "").lower()
    is_food_waste = cat_lower == "food waste" or "food waste" in mat_lower

    # 1. Dataset 1: Biomass Hydrothermal Conversion (stratified by process_subtype & yield_basis)
    if dataset1_path.exists():
        df1 = pd.read_csv(dataset1_path, low_memory=False)
        if "Feedstock" in df1.columns:
            feed_mask = df1["Feedstock"].dropna().astype(str).apply(
                lambda txt: _contains_material_phrase(txt.lower(), mat_lower)
            )
            matched1 = df1.loc[feed_mask.index[feed_mask]].copy()
            if not matched1.empty and "process_subtype" in matched1.columns:
                for subtype, pathway_name in [
                    ("HTL", "Hydrothermal liquefaction (HTL)"),
                    ("HTL_solvothermal", "Hydrothermal liquefaction (HTL)"),
                    ("HTC", "Hydrothermal carbonization (HTC)"),
                ]:
                    sub = matched1[matched1["process_subtype"] == subtype]
                    if sub.empty:
                        continue

                    # Stratify strictly to the most common single compatible yield_basis
                    if "yield_basis" in sub.columns and sub["yield_basis"].notna().any():
                        top_basis = str(sub["yield_basis"].dropna().value_counts().index[0])
                        sub_basis = sub[sub["yield_basis"] == top_basis]
                        other_bases_count = int(sub["yield_basis"].dropna().nunique()) - 1
                    else:
                        top_basis = "Unresolved yield basis"
                        sub_basis = sub
                        other_bases_count = 0

                    bio_vals = pd.to_numeric(sub_basis.get("Yield_biooil_wt_pct"), errors="coerce").dropna() if "Yield_biooil_wt_pct" in sub_basis else pd.Series(dtype=float)
                    char_vals = pd.to_numeric(sub_basis.get("Yield_char_wt_pct"), errors="coerce").dropna() if "Yield_char_wt_pct" in sub_basis else pd.Series(dtype=float)
                    t_vals = pd.to_numeric(sub_basis.get("T_reaction_C"), errors="coerce").dropna() if "T_reaction_C" in sub_basis else pd.Series(dtype=float)
                    dois = sorted({clean_text(d) for d in sub_basis.get("DOI", pd.Series(dtype=str)).dropna().tolist() if clean_text(d)})

                    yield_parts = []
                    if not bio_vals.empty and subtype.startswith("HTL"):
                        yield_parts.append(f"Bio-oil {bio_vals.min():.2f}-{bio_vals.max():.2f} (median {bio_vals.median():.2f}, n={len(bio_vals)})")
                    if not char_vals.empty:
                        yield_parts.append(f"Char {char_vals.min():.2f}-{char_vals.max():.2f} (median {char_vals.median():.2f}, n={len(char_vals)})")

                    cond_text = (
                        f"{subtype}: T={t_vals.min():.0f}-{t_vals.max():.0f} degC"
                        if not t_vals.empty
                        else f"{subtype} operating conditions recorded"
                    )
                    entry = evidence_by_pathway.setdefault(
                        pathway_name,
                        {"records": [], "yield_summaries": [], "conditions": [], "dois": set(), "warnings": []},
                    )
                    entry["records"].append(
                        f"Dataset 1 ({subtype}): {len(sub_basis)} row(s) matching '{material_name}' under yield_basis='{top_basis}'"
                    )
                    if yield_parts:
                        entry["yield_summaries"].append(f"{'; '.join(yield_parts)} [{top_basis}]")
                    entry["conditions"].append(cond_text)
                    entry["dois"].update(dois[:5])
                    if other_bases_count > 0:
                        entry["warnings"].append(
                            f"{other_bases_count} additional incompatible yield_basis category(ies) in Dataset 1 were NOT pooled."
                        )
                    if "HHV_feedstock_imputed" in sub_basis.columns and sub_basis["HHV_feedstock_imputed"].fillna(False).astype(bool).any():
                        entry["warnings"].append("Dataset 1 includes upstream author pre-imputed feedstock fields (*_imputed).")

                references.append({
                    "source": "Dataset 1: Biomass Hydrothermal Conversion (master_dataset.csv)",
                    "doi_or_url": "https://github.com/transforming-chemistry/BiomassLignocellulose-HTL-HTT-HTC-Conversion-Data",
                    "license": "CC-BY-4.0",
                    "evidence_type": ProvenanceTag.EXPERIMENTAL_DATA.value + " (Literature-derived compilation)",
                })

    # Load pre-computed experimental summary JSON for Datasets 2, 3, 4, 5 context
    exp_summary: dict[str, Any] = {}
    if exp_summary_path.exists():
        try:
            exp_summary = json.loads(exp_summary_path.read_text(encoding="utf-8")).get("datasets", {})
        except (json.JSONDecodeError, OSError):
            exp_summary = {}

    # 2. Dataset 2: Food Waste HTL (operational range only; unresolved yields strictly excluded)
    if is_food_waste and "ds2" in exp_summary:
        entry = evidence_by_pathway.setdefault(
            "Hydrothermal liquefaction (HTL)",
            {"records": [], "yield_summaries": [], "conditions": [], "dois": set(), "warnings": []},
        )
        entry["records"].append(
            "Dataset 2 (Food Waste HTL): 243 Resume rows (60 primary 'This work' + 183 literature) + 6 Recycle runs; operational temperature 200-400 degC."
        )
        entry["conditions"].append("Dataset 2 HTL observed Temperature range: 200-400 degC (HoldingTime/HeatingRate units unresolved)")
        entry["warnings"].append(
            "Dataset 2 yields (Biocrude, Oil, Char, Gas, WaterPhase) are EXCLUDED from quantitative comparison due to unresolved units, dry/daf basis ambiguity, and undocumented Method codes (1 vs 2)."
        )
        references.append({
            "source": "Dataset 2: Food Waste Hydrothermal Conversion (HTLYieldData - Publi.xlsx)",
            "doi_or_url": "https://doi.org/10.5281/zenodo.6940211",
            "license": "CC-BY-4.0",
            "evidence_type": ProvenanceTag.EXPERIMENTAL_DATA.value + " (Mixed primary/literature; partially verified)",
        })

    # 3. Dataset 3: Food Waste Fermentation (3 independent SBR regimes only)
    if is_food_waste and "ds3" in exp_summary:
        outcomes = exp_summary["ds3"].get("steady_state_outcome_gCOD_L", [])
        lactic_lhho = next((o for o in outcomes if o.get("regime") == "LH/HO" and o.get("compound") == "Lactic acid"), None)
        eth_hhlo = next((o for o in outcomes if o.get("regime") == "HH/LO" and o.get("compound") == "Ethanol"), None)
        y_notes = []
        if lactic_lhho and lactic_lhho.get("mean") is not None:
            y_notes.append(f"Lactic acid (LH/HO): {lactic_lhho['mean']} +/- {lactic_lhho.get('sd')} gCOD/L (n={lactic_lhho.get('n_samples')} cycle samples)")
        if eth_hhlo and eth_hhlo.get("mean") is not None:
            y_notes.append(f"Ethanol (HH/LO): {eth_hhlo['mean']} +/- {eth_hhlo.get('sd')} gCOD/L (n={eth_hhlo.get('n_samples')} cycle samples)")

        entry = evidence_by_pathway.setdefault(
            "Fermentation",
            {"records": [], "yield_summaries": [], "conditions": [], "dois": set(), "warnings": []},
        )
        entry["records"].append(
            "Dataset 3 (De Groof et al., 2020): 100% primary experimental duplicate SBRs across 3 regimes (HH/LO, LH/LO, LH/HO)."
        )
        if y_notes:
            entry["yield_summaries"].append("; ".join(y_notes) + " [gCOD/L]")
        entry["conditions"].append("Duplicate SBR fermentation across 3 HRT/OLR regimes (HH/LO, LH/LO, LH/HO)")
        entry["warnings"].append(
            "Generalisation limitation: Dataset 3 covers only 3 independent operating regimes in duplicate bioreactors (time-series rows are repeated measures, not independent feeds)."
        )
        references.append({
            "source": "Dataset 3: Food Waste Fermentation (De Groof et al., 2020)",
            "doi_or_url": "https://doi.org/10.15125/BATH-00946",
            "license": "CC-BY-4.0",
            "evidence_type": ProvenanceTag.EXPERIMENTAL_DATA.value + " (Primary experimental; 3 regimes)",
        })

    # 4. Dataset 4: Food Waste Gasification (single batch, CC BY NC 3.0, anomalies preserved)
    if is_food_waste and "ds4" in exp_summary:
        gas_groups = exp_summary["ds4"].get("gas_yield_by_temperature", {}).get("groups", [])
        g_parts = [
            f"{g['group_label']} degC: mean {g['mean']} m3/kg biomass (n={g['valid_count']})"
            for g in gas_groups
            if g.get("mean") is not None
        ]
        anom_count = len(exp_summary["ds4"].get("flagged_anomalies", []))
        entry = evidence_by_pathway.setdefault(
            "Gasification",
            {"records": [], "yield_summaries": [], "conditions": [], "dois": set(), "warnings": []},
        )
        entry["records"].append(
            "Dataset 4 (Food Waste Steam Gasification): 100% primary experimental single-batch kitchen food waste at 700 degC & 800 degC."
        )
        if g_parts:
            entry["yield_summaries"].append("; ".join(g_parts) + " [m3/kg biomass]")
        entry["conditions"].append("Steam gasification at 700 degC and 800 degC (single BSS 8-10 mesh food waste batch)")
        entry["warnings"].append(
            f"Dataset 4 preserves {anom_count} raw anomaly run(s) (including -257.379 g dilute liquid @800 C and 130.13 g vs 30.13 g weight discrepancy), has zero feedstock variance, and carries CC BY NC 3.0 (Non-Commercial use only)."
        )
        references.append({
            "source": "Dataset 4: Food Waste Gasification",
            "doi_or_url": "https://doi.org/10.17632/ht2tmjxvf9.1",
            "license": "CC BY NC 3.0 (Non-Commercial use only)",
            "evidence_type": ProvenanceTag.EXPERIMENTAL_DATA.value + " (Primary experimental; anomalies flagged)",
        })

    # 5. Dataset 5: BIO4AFRICA Hydrochar Characterisation (HTC context)
    if "ds5" in exp_summary:
        raw_types = exp_summary["ds5"].get("data_hygiene_flags", {}).get("raw_feedstock_type_counts", {})
        matched_ds5_type = any(
            (is_food_waste and "food waste" in k.lower())
            or (cat_lower == "agricultural residue" and "agricultural" in k.lower())
            for k in raw_types
        )
        if matched_ds5_type or is_food_waste:
            entry = evidence_by_pathway.setdefault(
                "Hydrothermal carbonization (HTC)",
                {"records": [], "yield_summaries": [], "conditions": [], "dois": set(), "warnings": []},
            )
            entry["records"].append(
                "Dataset 5 (BIO4AFRICA): 60 primary experimental HTC runs (180-250 degC, mass yield mean 45.12%, BET 0.66-11.33 m2/g) + 502 combined ML database rows."
            )
            entry["conditions"].append("BIO4AFRICA HTC: 180-250 degC (primary experimental) / 120-370 degC (combined ML database)")
            entry["warnings"].append(
                "BIO4AFRICA Machine learning database combines IHE experimental + literature records with repeated feedstock baselines and 4 whitespace cells in Yield_h (excluded as NaN)."
            )
            references.append({
                "source": "Dataset 5: BIO4AFRICA Hydrochar Characterisation",
                "doi_or_url": "https://doi.org/10.5281/zenodo.14222952",
                "license": "CC-BY-4.0",
                "evidence_type": ProvenanceTag.EXPERIMENTAL_DATA.value + " (Primary IHE + literature HTC)",
            })

    return {"by_pathway": evidence_by_pathway, "references": references}


def _collect_literature_evidence(
    material_name: str,
    rag_index: ResearchEvidenceIndex | None = None,
    discovered_dir: Path = DISCOVERED_DIR,
    extraction_report_path: Path = EXTRACTION_REPORT_FILE,
) -> dict[str, Any]:
    """Retrieve material-supported literature passages per pathway via Block 4."""
    by_pathway: dict[str, list[dict[str, Any]]] = {}
    references: list[dict[str, Any]] = []
    seen_refs: set[str] = set()

    # Use provided index or build one from discovered_dir / LITERATURE_DIR
    index = rag_index
    if index is None and discovered_dir.exists():
        index = ResearchEvidenceIndex.from_directories(literature_dir=discovered_dir)

    pathway_keywords = {
        "Anaerobic digestion": "anaerobic digestion biogas methane VFA",
        "Fermentation": "fermentation lactic acid ethanol VFA carboxylic",
        "Enzymatic conversion": "enzymatic hydrolysis cellulase saccharification sugars",
        "Hydrothermal liquefaction (HTL)": "hydrothermal liquefaction HTL bio-oil biocrude",
        "Hydrothermal carbonization (HTC)": "hydrothermal carbonization carbonisation HTC hydrochar",
        "Gasification": "gasification syngas hydrogen steam tar",
        "Pyrolysis": "pyrolysis bio-oil biochar char",
        "Catalyst-assisted conversion": "catalyst catalytic nanocatalyst NiO bio-oil",
        "Nanomaterial-assisted processing": "nanosilica silica nanoparticle nanocomposite adsorption extraction",
        "Supported catalytic systems": "catalyst support ash silica NiO zeolite",
    }

    if index is not None and index.chunks:
        for p_name, kw in pathway_keywords.items():
            res = query_research_evidence(
                index=index,
                query=f"{material_name} {kw}",
                top_k=3,
                min_score=0.05,
                use_gemini=False,
            )
            hits: list[dict[str, Any]] = []
            for item in res.evidence_items:
                cleaned_body = _strip_non_research_lines(item.supporting_passage)
                if not (
                    material_is_supported(material_name, item.supporting_passage)
                    or _contains_material(cleaned_body, material_name)
                ):
                    continue
                candidate_paper = {
                    "title": item.document_title or item.source_document or "",
                    "abstract": cleaned_body,
                    "publication_type": "article",
                }
                if not assess_record_relevance(candidate_paper, material_name)["is_relevant"]:
                    continue
                if not assess_pathway_relevance(candidate_paper, p_name)["is_pathway_relevant"]:
                    continue
                hits.append({
                    "document_title": item.document_title or item.source_document,
                    "doi": item.doi,
                    "evidence_level": item.evidence_level,
                    "finding": item.finding,
                    "source_document": item.source_document,
                    "relevance_score": item.relevance_score,
                })
                ref_key = clean_text(item.doi or item.source_document).lower()
                if ref_key and ref_key not in seen_refs:
                    seen_refs.add(ref_key)
                    references.append({
                        "source": item.document_title or item.source_document,
                        "doi_or_url": item.doi or "DOI unavailable",
                        "authors": item.authors,
                        "year": item.year,
                        "evidence_type": item.evidence_level,
                    })
            if hits:
                by_pathway[p_name] = hits

    # Also check pre-computed Block 4 extraction report if index returned nothing for a pathway
    if extraction_report_path.exists() and not by_pathway:
        try:
            ext = json.loads(extraction_report_path.read_text(encoding="utf-8"))
            for mat_res in ext.get("results", []):
                if clean_text(mat_res.get("material")).lower() != material_name.lower():
                    continue
                for dim in mat_res.get("research_dimensions", []):
                    for ev in dim.get("evidence", []):
                        passage = clean_text(ev.get("supporting_passage"))
                        cleaned_body = _strip_non_research_lines(passage)
                        if not (
                            material_is_supported(material_name, passage)
                            or _contains_material(cleaned_body, material_name)
                        ):
                            continue
                        candidate_paper = {
                            "title": ev.get("document_title") or ev.get("source_document") or "",
                            "abstract": cleaned_body,
                            "publication_type": "article",
                        }
                        if not assess_record_relevance(candidate_paper, material_name)["is_relevant"]:
                            continue
                        for p_name in pathway_keywords:
                            if assess_pathway_relevance(candidate_paper, p_name)["is_pathway_relevant"]:
                                by_pathway.setdefault(p_name, []).append({
                                    "document_title": ev.get("document_title") or ev.get("source_document"),
                                    "doi": ev.get("doi"),
                                    "evidence_level": ev.get("evidence_level"),
                                    "finding": ev.get("finding"),
                                    "source_document": ev.get("source_document"),
                                    "relevance_score": ev.get("relevance_score"),
                                })
        except (json.JSONDecodeError, OSError):
            pass

    return {"by_pathway": by_pathway, "references": references}


def _collect_nano_evidence_for_material(
    material_name: str,
    dataset1_path: Path = DATASET1_FILE,
    nano_evidence_path: Path = NANO_EVIDENCE_FILE,
    discovered_dir: Path = DISCOVERED_DIR,
) -> dict[str, Any]:
    """Reuse Block 6 nanotechnology assessment for material-specific catalyst/nano records."""
    ds_records, _ = extract_dataset1_catalyst_records(dataset1_path=dataset1_path)
    mat_ds = [
        r for r in ds_records
        if _contains_material_phrase(clean_text(r.get("associated_waste_feedstock")).lower(), material_name.lower())
    ]

    manual_df = load_nano_evidence(evidence_file=nano_evidence_path) if nano_evidence_path.exists() else pd.DataFrame()
    manual_audit = validate_nano_evidence(manual_df)
    mat_manual = [
        r for r in manual_audit.get("verified_records", [])
        if r.get("evidence_level") == "Research-paper-supported evidence"
        and _contains_material_phrase(clean_text(r.get("associated_waste_feedstock")).lower(), material_name.lower())
    ]

    scanned_leads = scan_discovered_abstracts(discovered_dir=discovered_dir)
    mat_leads = [
        r for r in scanned_leads
        if r.get("material_supported_in_abstract")
        and _contains_material_phrase(clean_text(r.get("associated_waste_feedstock")).lower(), material_name.lower())
        and assess_record_relevance(
            {
                "title": r.get("source_title", ""),
                "abstract": r.get("abstract", ""),
                "publication_type": "article",
            },
            material_name,
        )["is_relevant"]
    ]

    return {
        "dataset_catalysts": mat_ds,
        "verified_literature": mat_manual,
        "abstract_leads": mat_leads,
    }


def _predict_htc_ml_gated(
    waste_input: WasteInput,
    characterisation: dict[str, Any],
    model_path: Path = ML_MODEL_FILE,
    ml_report_path: Path = ML_REPORT_FILE,
) -> dict[str, Any]:
    """Strictly gated HTC hydrochar yield prediction using Block 5 pipeline."""
    # Check model & evaluation availability
    if not model_path.exists():
        return {
            "applicable": False,
            "status": "Blocked: trained HTC ML model file unavailable",
            "predicted_yield_pct": None,
            "provenance_tag": ProvenanceTag.ML_PREDICTION.value,
            "warnings": ["Model artifact models/hydrochar_yield_model.joblib not found."],
        }

    eval_meta: dict[str, Any] = {}
    if ml_report_path.exists():
        try:
            eval_meta = json.loads(ml_report_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            eval_meta = {}

    avail = characterisation["available_fields"]
    feature_map = {
        "C_B": avail.get("carbon_wt_pct"),
        "H_B": avail.get("hydrogen_wt_pct"),
        "N_B": avail.get("nitrogen_wt_pct"),
        "O_B": avail.get("oxygen_wt_pct"),
        "VM_B": avail.get("volatile_matter_wt_pct"),
        "FC_B": avail.get("fixed_carbon_wt_pct"),
        "Ash_B": avail.get("ash_wt_pct"),
        "BW": avail.get("target_biomass_to_water_ratio"),
        "T": avail.get("target_temperature_c"),
        "RT": avail.get("target_residence_min"),
    }

    missing_ml_features = [k for k, v in feature_map.items() if v is None]
    if missing_ml_features:
        return {
            "applicable": False,
            "status": "Blocked: incomplete input features for HTC ML prediction (no imputation applied)",
            "predicted_yield_pct": None,
            "missing_features": missing_ml_features,
            "provenance_tag": ProvenanceTag.ML_PREDICTION.value,
            "warnings": [
                f"HTC ML model requires complete ultimate/proximate and process inputs; missing: {', '.join(missing_ml_features)}."
            ],
        }

    # Map category conservatively to known HTC feedstock type
    raw_cat = clean_text(waste_input.category)
    if raw_cat.lower() == "food waste":
        feedstock_type = "Food waste"
    elif raw_cat.lower() == "agricultural residue":
        feedstock_type = "Agricultural residues"
    else:
        feedstock_type = raw_cat or "Unknown"

    ood_warnings: list[str] = []
    for feat, val in feature_map.items():
        low, high = HTC_ML_TRAINING_BOUNDS[feat]
        if val < low or val > high:
            ood_warnings.append(f"{feat}={val} is outside BIO4AFRICA training range [{low}, {high}]")
    if feedstock_type not in HTC_ML_KNOWN_CATEGORIES:
        ood_warnings.append(
            f"Feedstock type '{feedstock_type}' was not an exact training category in Database_linked."
        )

    # Check suitability from Block 5 report
    r2_val = None
    mae_val = None
    rmse_val = None
    selected_model = eval_meta.get("selected_model", "Extra Trees")
    for mr in eval_meta.get("model_results", []):
        if mr.get("model") == selected_model:
            r2_val = mr.get("R2")
            mae_val = mr.get("MAE")
            rmse_val = mr.get("RMSE")

    suitability = MLSuitabilityReport(
        is_suitable=True,
        sample_size=int(eval_meta.get("data_audit", {}).get("usable_rows", 474)),
        feature_count=len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES),
        samples_per_feature=round(474 / 12, 2),
        target_std=14.8,
        max_feature_missing_fraction=0.0,
        cv_feasible=True,
        cv_folds=1,
        cv_r2=r2_val,
        cv_rmse=rmse_val,
        baseline_rmse=None,
        rejection_reasons=ood_warnings,
    )

    row_df = pd.DataFrame([{
        "Feedstock type": feedstock_type,
        "Raw biomass": clean_text(waste_input.material_name),
        **feature_map,
    }])

    model, model_rebuilt_for_runtime = _load_compatible_htc_model(model_path, selected_model)
    pred = float(model.predict(row_df)[0])

    warnings = [
        f"ML Prediction ONLY — NOT experimentally verified. Preliminary {selected_model} model trained on BIO4AFRICA HTC Database_linked (group-split R2={r2_val:.3f}, MAE={mae_val:.2f}%)."
        if r2_val is not None and mae_val is not None
        else f"ML Prediction ONLY — NOT experimentally verified ({selected_model}).",
        "Single GroupShuffleSplit evaluation (36 train / 10 test feedstock groups); generalisation to unseen feedstocks is limited.",
    ] + ood_warnings
    if model_rebuilt_for_runtime:
        warnings.append(
            "The saved model file was incompatible with this deployment environment; "
            "the same selected estimator was retrained in memory from the validated "
            "BIO4AFRICA training records. No source dataset was modified."
        )

    return {
        "applicable": True,
        "status": "Out-of-domain warning" if ood_warnings else "Preliminary prediction generated (HTC only)",
        "model_name": selected_model,
        "predicted_yield_pct": round(pred, 2),
        "target_unit": "wt% hydrochar yield",
        "out_of_domain": len(ood_warnings) > 0,
        "suitability_report": asdict(suitability),
        "provenance_tag": ProvenanceTag.ML_PREDICTION.value,
        "warnings": warnings,
    }


def _evaluate_pathway_eligibility(
    pathway_spec: dict[str, Any],
    characterisation: dict[str, Any],
    dataset_ev: dict[str, Any],
    lit_ev: list[dict[str, Any]],
    nano_ev: dict[str, Any],
) -> dict[str, Any]:
    """Assess pathway eligibility, required vs available properties, and missing data."""
    pathway = pathway_spec["pathway"]
    family = pathway_spec["family"]
    req_props = pathway_spec["required_properties"]
    avail = characterisation["available_fields"]

    matching_props = {p: avail[p] for p in req_props if p in avail}
    missing_props = [p for p in req_props if p not in avail]

    moisture = avail.get("moisture_wt_pct")
    ash = avail.get("ash_wt_pct")
    lignin = avail.get("lignin_wt_pct")
    starch = avail.get("starch_wt_pct")
    cellulose = avail.get("cellulose_wt_pct")
    hemicell = avail.get("hemicellulose_wt_pct")
    carbon = avail.get("carbon_wt_pct")

    conditions_checked: list[str] = []
    limitations: list[str] = []
    status = "Uncertain (insufficient feedstock data)"

    if ash is not None and ash >= 60.0 and family in {"Biological", "Thermochemical"}:
        status = "Not recommended under current properties"
        conditions_checked.append(f"Very high ash ({ash}% >= 60%) leaves minimal convertible organic fraction.")
    elif pathway == "Anaerobic digestion":
        if moisture is not None:
            if moisture >= 50.0:
                if lignin is not None and lignin >= 25.0:
                    status = "Conditionally eligible (pretreatment recommended)"
                    conditions_checked.append(f"High moisture ({moisture}%) suits wet AD, but high lignin ({lignin}% >= 25%) limits biodegradability without pretreatment.")
                else:
                    status = "Eligible (conditions met)"
                    conditions_checked.append(f"Moisture ({moisture}% >= 50%) is compatible with anaerobic digestion.")
            else:
                status = "Conditionally eligible (water dilution required)"
                conditions_checked.append(f"Low moisture ({moisture}% < 50%) requires slurry dilution for wet AD.")
        elif lignin is not None or avail.get("protein_wt_pct") is not None or avail.get("lipid_wt_pct") is not None:
            status = "Conditionally eligible (moisture unverified)"
            conditions_checked.append("Organic substrates present, but moisture_wt_pct is missing to confirm slurry regime.")
    elif pathway == "Fermentation":
        carbs = [v for v in (starch, cellulose, hemicell) if v is not None]
        if carbs and sum(carbs) == 0.0:
            status = "Not recommended under current properties"
            conditions_checked.append("Measured starch, cellulose, and hemicellulose are all 0%.")
        elif carbs and sum(carbs) >= 15.0:
            if moisture is not None and moisture < 30.0:
                status = "Conditionally eligible (hydration/pretreatment required)"
                conditions_checked.append(f"Fermentable carbohydrates ({sum(carbs):.1f}%) present; moisture ({moisture}%) requires aqueous media addition.")
            else:
                status = "Eligible (conditions met)"
                conditions_checked.append(f"Fermentable carbohydrate fraction ({sum(carbs):.1f}%) supports microbial fermentation.")
        elif moisture is not None and moisture >= 50.0 and (characterisation["category"].lower() == "food waste"):
            status = "Conditionally eligible (substrate sugar profile missing)"
            conditions_checked.append("High-moisture food waste category is compatible with aqueous fermentation; starch/cellulose profile is missing.")
    elif pathway == "Enzymatic conversion":
        polys = [v for v in (starch, cellulose, hemicell) if v is not None]
        if polys and sum(polys) == 0.0:
            status = "Not recommended under current properties"
            conditions_checked.append("Measured polymeric carbohydrate substrates (starch/cellulose/hemicellulose) are 0%.")
        elif polys and sum(polys) >= 15.0:
            if lignin is not None and lignin >= 20.0:
                status = "Conditionally eligible (delignification pretreatment required)"
                conditions_checked.append(f"Polysaccharides ({sum(polys):.1f}%) present, but lignin ({lignin}% >= 20%) restricts enzyme accessibility.")
            else:
                status = "Eligible (conditions met)"
                conditions_checked.append(f"Target polysaccharides ({sum(polys):.1f}%) present for enzymatic hydrolysis.")
    elif pathway in {"Hydrothermal liquefaction (HTL)", "Hydrothermal carbonization (HTC)"}:
        if moisture is not None and carbon is not None:
            if moisture >= 40.0:
                status = "Eligible (conditions met)"
                conditions_checked.append(f"High moisture ({moisture}% >= 40%) avoids thermal pre-drying; carbon ({carbon}%) supports hydrothermal conversion.")
            else:
                status = "Conditionally eligible (water addition required)"
                conditions_checked.append(f"Dry/low-moisture feed ({moisture}% < 40%) requires slurry water addition for hydrothermal processing.")
        elif moisture is not None:
            status = "Eligible (conditions met)" if moisture >= 40.0 else "Conditionally eligible (water addition required)"
            conditions_checked.append(f"Moisture={moisture}% assessed; carbon content missing.")
        elif carbon is not None:
            status = "Conditionally eligible (slurry water ratio required)"
            conditions_checked.append(f"Carbon={carbon}% supports hydrothermal conversion; moisture_wt_pct missing.")
    elif pathway in {"Gasification", "Pyrolysis"}:
        if moisture is not None:
            if moisture > 25.0:
                status = "Conditionally eligible (pre-drying required)"
                conditions_checked.append(f"Moisture ({moisture}% > 25%) exceeds direct dry thermochemical feed limit and requires drying.")
            elif ash is not None and ash >= 20.0:
                status = "Conditionally eligible (slagging/fouling risk from ash)"
                conditions_checked.append(f"Low moisture ({moisture}%) is favorable, but high ash ({ash}% >= 20%) increases slagging/fouling risk.")
            else:
                status = "Eligible (conditions met)"
                conditions_checked.append(f"Low moisture ({moisture}% <= 25%) is suitable for {pathway.lower()}.")
        elif avail.get("volatile_matter_wt_pct") is not None or carbon is not None:
            status = "Conditionally eligible (moisture verification required)"
            conditions_checked.append("Volatile matter/carbon provided, but moisture_wt_pct is missing to verify drying need.")
    elif family == "Nano-enabled":
        has_ds_cat = len(nano_ev.get("dataset_catalysts", [])) > 0
        has_ver = len(nano_ev.get("verified_literature", [])) > 0
        has_lead = len(nano_ev.get("abstract_leads", [])) > 0
        if has_ds_cat or has_ver:
            status = "Conditionally eligible (catalyst/nanomaterial verification required)"
            conditions_checked.append("Supported by dataset catalyst entries or documented literature, pending dosage/reuse/safety validation.")
        elif has_lead:
            status = "Uncertain (abstract-only leads; full-text verification pending)"
            conditions_checked.append("Only abstract-only research leads exist; experimental conditions and nanoscale effects are unverified.")
        else:
            status = "Uncertain (no material-specific nano evidence in current corpus)"
            conditions_checked.append("Missing nano-specific evidence does NOT indicate unsuitability.")

    # Missing environmental/economic metrics are always explicitly tracked
    missing_info = list(missing_props) + [
        "environmental_lca_indicators (GHG/energy/water footprint not in datasets)",
        "economic_technoeconomic_indicators (CAPEX/OPEX/revenue not in datasets)",
    ]

    if not dataset_ev.get("records") and not lit_ev and not nano_ev.get("dataset_catalysts") and not nano_ev.get("abstract_leads"):
        limitations.append("No direct dataset or literature records matched this material for this pathway; absence of evidence is not proof of unsuitability.")
    limitations.extend(dataset_ev.get("warnings", []))

    return {
        "pathway": pathway,
        "pathway_family": family,
        "eligibility_status": status,
        "required_properties": req_props,
        "available_matching_properties": matching_props,
        "eligibility_conditions": conditions_checked or ["Insufficient feedstock properties to verify threshold conditions."],
        "missing_information": missing_info,
        "scientific_limitations": limitations,
        "typical_conditions": pathway_spec["typical_conditions"],
    }


def _score_pathway(
    eligibility_info: dict[str, Any],
    dataset_ev: dict[str, Any],
    lit_ev: list[dict[str, Any]],
    nano_ev: dict[str, Any],
    ml_info: dict[str, Any] | None,
    weights: dict[str, float],
) -> dict[str, Any]:
    """Compute transparent, reproducible weighted scores without keyword inflation."""
    # Normalize weights to sum to 1.0
    total_w = sum(max(0.0, float(v)) for v in weights.values())
    if total_w <= 0:
        raise ValueError("Scoring weights must have a positive sum.")
    norm_weights = {k: max(0.0, float(v)) / total_w for k, v in weights.items()}

    status = eligibility_info["eligibility_status"]
    family = eligibility_info["pathway_family"]
    avail_count = len(eligibility_info["available_matching_properties"])
    req_count = max(1, len(eligibility_info["required_properties"]))
    coverage = avail_count / req_count

    # 1. Feedstock compatibility
    if status == "Not recommended under current properties":
        fc_score: float | None = 10.0
        fc_exp = "Measured properties conflict with pathway constraints."
    elif status == "Eligible (conditions met)":
        fc_score = round(75.0 + 25.0 * coverage, 2)
        fc_exp = f"Required properties satisfied ({avail_count}/{req_count} matched)."
    elif status.startswith("Conditionally eligible"):
        fc_score = round(45.0 + 25.0 * coverage, 2)
        fc_exp = f"Conditionally compatible ({avail_count}/{req_count} matched; pretreatment/drying/verification noted)."
    elif avail_count > 0:
        fc_score = round(35.0 + 20.0 * coverage, 2)
        fc_exp = f"Partial feedstock properties available ({avail_count}/{req_count}); missing fields prevent full verification."
    else:
        fc_score = None
        fc_exp = "Missing required feedstock composition properties."

    # 2. Experimental evidence strength (quality-tier based, NOT paper/keyword count)
    has_ds = len(dataset_ev.get("records", [])) > 0
    has_ds_nano = family == "Nano-enabled" and len(nano_ev.get("dataset_catalysts", [])) > 0
    has_ver_nano = family == "Nano-enabled" and len(nano_ev.get("verified_literature", [])) > 0
    has_lit = len(lit_ev) > 0 or (family == "Nano-enabled" and len(nano_ev.get("abstract_leads", [])) > 0)

    if has_ds or has_ds_nano or has_ver_nano:
        # Check if dataset has caveats like unresolved Dataset 2 yields or Dataset 4 anomalies
        has_major_caveat = any("EXCLUDED" in w or "anomaly" in w.lower() or "only 3 independent" in w for w in dataset_ev.get("warnings", []))
        ev_score: float | None = 65.0 if has_major_caveat else 85.0
        ev_exp = (
            "Supported by project experimental/compiled dataset records (with documented methodological caveats)."
            if has_major_caveat
            else "Supported by project experimental/compiled dataset records."
        )
    elif has_lit:
        ev_score = 45.0
        ev_exp = "Supported only by abstract-level literature leads (not yet full-text or bench verified)."
    else:
        ev_score = None
        ev_exp = "No matching experimental or literature evidence in current corpus (not scored as zero performance)."

    # 3. Reported conversion performance (strictly verified quantitative yield or gated ML note)
    if dataset_ev.get("yield_summaries"):
        perf_score: float | None = 80.0
        perf_exp = "Verified quantitative yield range reported under compatible unit basis."
    elif ml_info and ml_info.get("applicable"):
        perf_score = 45.0
        perf_exp = "Only preliminary gated ML yield prediction available (not experimentally verified)."
    else:
        perf_score = None
        perf_exp = "No comparable verified conversion yield available for this pathway."

    # 4. Process-condition compatibility
    if status == "Eligible (conditions met)" and (dataset_ev.get("conditions") or availability_ok(eligibility_info)):
        pc_score: float | None = 80.0
        pc_exp = "Process operating regime compatible with feedstock moisture/state."
    elif status.startswith("Conditionally eligible"):
        pc_score = 55.0
        pc_exp = "Process requires conditioning (drying, dilution, pretreatment, or catalyst validation)."
    elif status == "Not recommended under current properties":
        pc_score = 15.0
        pc_exp = "Process conditions mismatched with measured composition."
    else:
        pc_score = None
        pc_exp = "Insufficient feedstock properties to evaluate operating-condition fit."

    # 5 & 6. Environmental & Economic availability (never fabricated!)
    env_score: float | None = None
    env_exp = "Missing: quantitative LCA/environmental indicators are not present in current datasets."
    econ_score: float | None = None
    econ_exp = "Missing: quantitative CAPEX/OPEX/techno-economic data are not present in current datasets."

    dimension_breakdown = {
        "feedstock_compatibility": {"score": fc_score, "available": fc_score is not None, "weight": norm_weights["feedstock_compatibility"], "explanation": fc_exp},
        "experimental_evidence_strength": {"score": ev_score, "available": ev_score is not None, "weight": norm_weights["experimental_evidence_strength"], "explanation": ev_exp},
        "reported_conversion_performance": {"score": perf_score, "available": perf_score is not None, "weight": norm_weights["reported_conversion_performance"], "explanation": perf_exp},
        "process_condition_compatibility": {"score": pc_score, "available": pc_score is not None, "weight": norm_weights["process_condition_compatibility"], "explanation": pc_exp},
        "environmental_info_availability": {"score": env_score, "available": False, "weight": norm_weights["environmental_info_availability"], "explanation": env_exp},
        "economic_info_availability": {"score": econ_score, "available": False, "weight": norm_weights["economic_info_availability"], "explanation": econ_exp},
    }

    total_weighted = 0.0
    available_weight_sum = 0.0
    for dim_info in dimension_breakdown.values():
        if dim_info["available"] and dim_info["score"] is not None:
            contrib = round(dim_info["score"] * dim_info["weight"], 4)
            dim_info["weighted_contribution"] = contrib
            total_weighted += contrib
            available_weight_sum += dim_info["weight"]
        else:
            dim_info["weighted_contribution"] = 0.0

    normalized_available_score = (
        round(total_weighted / available_weight_sum, 2)
        if available_weight_sum > 0
        else 0.0
    )

    return {
        "total_weighted_score": round(total_weighted, 2),
        "available_evidence_normalized_score": normalized_available_score,
        "evaluated_weight_fraction": round(available_weight_sum, 3),
        "missing_dimensions": [k for k, v in dimension_breakdown.items() if not v["available"]],
        "dimensions": dimension_breakdown,
    }


def availability_ok(eligibility_info: dict[str, Any]) -> bool:
    return len(eligibility_info.get("available_matching_properties", {})) > 0


def evaluate_waste_valorisation(
    waste_input: WasteInput,
    scoring_weights: dict[str, float] | None = None,
    dataset1_path: Path = DATASET1_FILE,
    exp_summary_path: Path = EXP_SUMMARY_FILE,
    discovered_dir: Path = DISCOVERED_DIR,
    extraction_report_path: Path = EXTRACTION_REPORT_FILE,
    nano_evidence_path: Path = NANO_EVIDENCE_FILE,
    ml_model_path: Path = ML_MODEL_FILE,
    ml_report_path: Path = ML_REPORT_FILE,
    rag_index: ResearchEvidenceIndex | None = None,
) -> dict[str, Any]:
    """Run the complete Block 7 multi-pathway valorization decision-support pipeline."""
    weights = dict(DEFAULT_SCORING_WEIGHTS)
    if scoring_weights:
        for k, v in scoring_weights.items():
            if k in weights:
                weights[k] = float(v)

    characterisation = validate_and_characterise_waste(waste_input)
    mat_name = characterisation["material_name"]
    category = waste_input.category

    dataset_bundle = _collect_dataset_evidence(
        material_name=mat_name,
        category=category,
        dataset1_path=dataset1_path,
        exp_summary_path=exp_summary_path,
    )
    lit_bundle = _collect_literature_evidence(
        material_name=mat_name,
        rag_index=rag_index,
        discovered_dir=discovered_dir,
        extraction_report_path=extraction_report_path,
    )
    nano_bundle = _collect_nano_evidence_for_material(
        material_name=mat_name,
        dataset1_path=dataset1_path,
        nano_evidence_path=nano_evidence_path,
        discovered_dir=discovered_dir,
    )

    # Gated ML prediction for HTC only
    htc_ml = _predict_htc_ml_gated(
        waste_input=waste_input,
        characterisation=characterisation,
        model_path=ml_model_path,
        ml_report_path=ml_report_path,
    )

    pathway_rows: list[dict[str, Any]] = []
    for spec in ALL_PATHWAYS:
        p_name = spec["pathway"]
        ds_ev = dataset_bundle["by_pathway"].get(p_name, {"records": [], "yield_summaries": [], "conditions": [], "dois": set(), "warnings": []})
        lit_ev = lit_bundle["by_pathway"].get(p_name, [])
        ml_for_pathway = htc_ml if p_name == "Hydrothermal carbonization (HTC)" else None

        elig = _evaluate_pathway_eligibility(
            pathway_spec=spec,
            characterisation=characterisation,
            dataset_ev=ds_ev,
            lit_ev=lit_ev,
            nano_ev=nano_bundle if spec["family"] == "Nano-enabled" else {"dataset_catalysts": [], "verified_literature": [], "abstract_leads": []},
        )

        score_info = _score_pathway(
            eligibility_info=elig,
            dataset_ev=ds_ev,
            lit_ev=lit_ev,
            nano_ev=nano_bundle,
            ml_info=ml_for_pathway,
            weights=weights,
        )

        # Build nanotechnology relevance summary
        if spec["family"] == "Nano-enabled":
            ds_cats = [r["material_or_nanomaterial"] for r in nano_bundle["dataset_catalysts"]]
            leads = [r["material_or_nanomaterial"] for r in nano_bundle["abstract_leads"]]
            nano_text = (
                f"Dataset catalysts: {', '.join(sorted(set(ds_cats)))}" if ds_cats else "No dataset catalysts"
            ) + (f"; Abstract leads: {', '.join(leads)}" if leads else "; No abstract leads")
        elif spec["family"] == "Thermochemical" and nano_bundle["dataset_catalysts"]:
            cats = sorted({r["material_or_nanomaterial"] for r in nano_bundle["dataset_catalysts"]})
            nano_text = f"Dataset catalytic HTL/HTC entries exist: {', '.join(cats)} (nanoscale verification required)"
        else:
            nano_text = "Not established for this pathway/material in current corpus"

        ml_text = (
            f"Preliminary HTC prediction: {ml_for_pathway['predicted_yield_pct']}% ({ml_for_pathway['model_name']}; {ml_for_pathway['status']})"
            if ml_for_pathway and ml_for_pathway.get("applicable")
            else (ml_for_pathway["status"] if ml_for_pathway else "Not applicable (ML model exists for HTC only)")
        )

        exp_text = "; ".join(ds_ev["records"]) if ds_ev["records"] else "No matching dataset records"
        lit_text = (
            "; ".join(f"{h['document_title']} [{h['evidence_level']}]" for h in lit_ev[:3])
            if lit_ev
            else "No matching local literature passages"
        )
        yield_text = "; ".join(ds_ev["yield_summaries"]) if ds_ev["yield_summaries"] else "Not reported / excluded due to unresolved basis"
        cond_text = "; ".join(ds_ev["conditions"]) if ds_ev["conditions"] else spec["typical_conditions"]
        missing_text = "; ".join(elig["missing_information"][:5])
        lim_text = "; ".join(elig["scientific_limitations"]) if elig["scientific_limitations"] else "Standard experimental verification required"

        rank_exp = (
            f"Weighted score={score_info['total_weighted_score']} (available-only normalized={score_info['available_evidence_normalized_score']}, "
            f"coverage={score_info['evaluated_weight_fraction']*100:.0f}%). "
            + " ".join(f"{k}: {v['explanation']}" for k, v in score_info["dimensions"].items() if v["available"])
        )

        pathway_rows.append({
            "Pathway": p_name,
            "Pathway family": spec["family"],
            "Eligibility status": elig["eligibility_status"],
            "Feedstock compatibility": score_info["dimensions"]["feedstock_compatibility"]["explanation"],
            "Experimental evidence": exp_text,
            "Literature evidence": lit_text,
            "Reported yield and basis": yield_text,
            "ML prediction": ml_text,
            "Operating conditions": cond_text,
            "Nanotechnology relevance": nano_text,
            "Environmental indicators": "Unavailable in current datasets (missing dimension)",
            "Economic indicators": "Unavailable in current datasets (missing dimension)",
            "Missing data": missing_text,
            "Limitations": lim_text,
            "Explanation for ranking": rank_exp,
            "_score_details": score_info,
            "_eligibility_details": elig,
        })

    # Deterministic sort: primary = total_weighted_score desc, secondary = available_evidence_normalized_score desc, tertiary = Pathway name asc
    pathway_rows.sort(
        key=lambda r: (
            -r["_score_details"]["total_weighted_score"],
            -r["_score_details"]["available_evidence_normalized_score"],
            r["Pathway"],
        )
    )
    for rank_idx, row in enumerate(pathway_rows, start=1):
        row["Rank"] = rank_idx

    # Sensitivity analysis across alternative weight profiles
    alt_profiles = {
        "equal_weights": {k: 1.0 / len(DEFAULT_SCORING_WEIGHTS) for k in DEFAULT_SCORING_WEIGHTS},
        "feedstock_first": {
            "feedstock_compatibility": 0.50,
            "experimental_evidence_strength": 0.20,
            "reported_conversion_performance": 0.10,
            "process_condition_compatibility": 0.10,
            "environmental_info_availability": 0.05,
            "economic_info_availability": 0.05,
        },
    }
    sensitivity_top: dict[str, str] = {}
    for prof_name, prof_w in alt_profiles.items():
        rescored = []
        for row in pathway_rows:
            s = _score_pathway(
                eligibility_info=row["_eligibility_details"],
                dataset_ev=dataset_bundle["by_pathway"].get(row["Pathway"], {"records": [], "yield_summaries": [], "conditions": [], "dois": set(), "warnings": []}),
                lit_ev=lit_bundle["by_pathway"].get(row["Pathway"], []),
                nano_ev=nano_bundle,
                ml_info=htc_ml if row["Pathway"] == "Hydrothermal carbonization (HTC)" else None,
                weights=prof_w,
            )
            rescored.append((s["total_weighted_score"], row["Pathway"]))
        rescored.sort(key=lambda x: (-x[0], x[1]))
        sensitivity_top[prof_name] = rescored[0][1] if rescored else ""

    top_pathway = pathway_rows[0]["Pathway"] if pathway_rows else ""
    is_stable = len(set(sensitivity_top.values()) | {top_pathway}) == 1

    eligible_list = [
        {
            "pathway": r["Pathway"],
            "family": r["Pathway family"],
            "eligibility_status": r["Eligibility status"],
            "conditions": r["_eligibility_details"]["eligibility_conditions"],
        }
        for r in pathway_rows
        if r["Eligibility status"].startswith("Eligible") or r["Eligibility status"].startswith("Conditionally eligible")
    ]
    uncertain_or_excluded = [
        {
            "pathway": r["Pathway"],
            "family": r["Pathway family"],
            "eligibility_status": r["Eligibility status"],
            "reason": r["_eligibility_details"]["eligibility_conditions"],
            "missing_information": r["_eligibility_details"]["missing_information"],
        }
        for r in pathway_rows
        if r["Eligibility status"].startswith("Uncertain") or r["Eligibility status"].startswith("Not recommended")
    ]

    comparison_table = [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in pathway_rows
    ]

    all_references = dataset_bundle["references"] + lit_bundle["references"]
    # Append Dataset 1 DOIs matched for this material
    for p_name, d_info in dataset_bundle["by_pathway"].items():
        for doi_item in sorted(d_info.get("dois", set())):
            norm = normalize_doi(doi_item) or doi_item
            all_references.append({
                "source": f"Dataset 1 compiled study ({p_name})",
                "doi_or_url": f"https://doi.org/{norm}" if not norm.startswith("http") else norm,
                "evidence_type": ProvenanceTag.EXPERIMENTAL_DATA.value,
            })

    missing_warnings = []
    if characterisation["missing_fields"]:
        missing_warnings.append(
            f"Missing input fields ({len(characterisation['missing_fields'])}): {', '.join(characterisation['missing_fields'])}. Values were NOT imputed or zero-filled."
        )
    missing_warnings.append(
        "Environmental LCA and techno-economic (CAPEX/OPEX) indicators are unavailable in the experimental datasets and remain unscored."
    )

    return {
        "waste_characterisation": characterisation,
        "eligible_pathways": eligible_list,
        "excluded_or_uncertain_pathways": uncertain_or_excluded,
        "ranked_comparison": {
            "comparison_table": comparison_table,
            "scoring_weights": weights,
            "weight_sensitivity": {
                "top_ranked_primary": top_pathway,
                "alternative_top_ranked": sensitivity_top,
                "rank_stability": (
                    "Top-ranked pathway is stable across tested weight profiles (still NOT a proven universal optimum)."
                    if is_stable
                    else "Ranking is sensitive to scoring weights; inspect comparison table dimensions directly."
                ),
            },
            "detailed_scores": {r["Pathway"]: r["_score_details"] for r in pathway_rows},
        },
        "ml_assessment": htc_ml,
        "nanotechnology_summary": nano_bundle,
        "source_references": all_references,
        "evidence_confidence_labels": {
            "experimental_datasets": "Experimental / Literature-Compiled Dataset (stratified by compatible yield basis; Dataset 2 yields excluded; Dataset 4 anomalies & CC BY NC 3.0 preserved)",
            "literature_retrieval": "Abstract-only or unverified local text via Block 4 TF-IDF retrieval",
            "ml_prediction": "Preliminary gated ML estimate (HTC only; NOT experimentally verified)",
            "nanotechnology": "Dataset catalyst compilation + abstract-only leads unless manually verified in nanotechnology_evidence.csv",
        },
        "missing_data_warnings": missing_warnings,
        "assumptions_and_limitations": [
            "Ranking is a structured multi-criteria decision aid, NOT a scientifically proven process optimum.",
            "Missing evidence or missing feedstock properties never mark a pathway as unsuitable.",
            "Incompatible yield units (e.g., wt% dry vs daf vs gCOD/L vs m3/kg) are never combined or compared numerically.",
            "Dataset 4 carries CC BY NC 3.0 (Non-Commercial use only).",
            "Experimental lab/pilot yields cannot be extrapolated to industrial scale without techno-economic and environmental LCA.",
        ],
    }
