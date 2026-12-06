"""Comprehensive unit and integration tests for waste_val.decision_support (Block 7)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from waste_val.decision_support import (
    ALL_PATHWAYS,
    DEFAULT_SCORING_WEIGHTS,
    WasteInput,
    evaluate_waste_valorisation,
    load_waste_inputs_from_csv,
    validate_and_characterise_waste,
)
from waste_val.ml_pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor


def _setup_synthetic_workspace(tmp_path: Path) -> dict[str, Path]:
    """Create isolated synthetic datasets, literature, ML model, and summaries."""
    ds1_csv = tmp_path / "master_dataset.csv"
    pd.DataFrame(
        [
            {
                "DOI": "https://doi.org/10.1000/rh.htl.1",
                "Feedstock": "Rice husk",
                "process_subtype": "HTL",
                "T_reaction_C": 300.0,
                "t_residence_min": 30.0,
                "solvent_or_medium": "Water",
                "catalyst": "Fe1/CeO2",
                "cat_biomass_ratio_kg_kg": 0.1,
                "yield_basis": "wt% of dry feedstock",
                "Yield_biooil_wt_pct": 32.5,
                "Yield_char_wt_pct": 28.0,
                "HHV_biooil_MJ_per_kg": 29.0,
                "HHV_feedstock_imputed": True,
            },
            # Incompatible daf yield basis row that must NOT be pooled with dry feedstock
            {
                "DOI": "https://doi.org/10.1000/rh.htl.2",
                "Feedstock": "Rice husk",
                "process_subtype": "HTL",
                "T_reaction_C": 320.0,
                "t_residence_min": 20.0,
                "solvent_or_medium": "Water",
                "catalyst": "none",
                "cat_biomass_ratio_kg_kg": np.nan,
                "yield_basis": "wt% of daf feedstock",
                "Yield_biooil_wt_pct": 45.0,
                "Yield_char_wt_pct": 22.0,
                "HHV_biooil_MJ_per_kg": np.nan,
                "HHV_feedstock_imputed": False,
            },
        ]
    ).to_csv(ds1_csv, index=False)

    exp_json = tmp_path / "experimental_analysis_summary.json"
    exp_json.write_text(
        json.dumps(
            {
                "datasets": {
                    "ds2": {"dataset_id": "02_food_waste_hydrothermal_conversion"},
                    "ds3": {
                        "dataset_id": "03_food_waste_fermentation",
                        "steady_state_outcome_gCOD_L": [
                            {"regime": "LH/HO", "compound": "Lactic acid", "mean": 34.38, "sd": 4.79, "n_samples": 14},
                            {"regime": "HH/LO", "compound": "Ethanol", "mean": 18.38, "sd": 5.45, "n_samples": 15},
                        ],
                    },
                    "ds4": {
                        "dataset_id": "04_food_waste_gasification",
                        "gas_yield_by_temperature": {
                            "groups": [{"group_label": "800", "mean": 1.008, "valid_count": 6}]
                        },
                        "flagged_anomalies": [{"anomaly_note": "SR0.5 -257.379 g"}],
                    },
                    "ds5": {
                        "dataset_id": "05_bio4africa_hydrochar_characterisation",
                        "data_hygiene_flags": {
                            "raw_feedstock_type_counts": {"Food waste": 43, "Agricultural residues ": 118}
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    lit_dir = tmp_path / "discovered"
    lit_dir.mkdir()
    (lit_dir / "rice_husk_silica.md").write_text(
        """# Rice husk silica and pyrolysis study

**Material searched:** rice husk

**Authors:** A. Researcher

**Year:** 2024

**DOI:** 10.1000/rh.lit.2024

**Evidence level:** ABSTRACT ONLY

## Abstract

Rice husk pyrolysis with nanocatalyst and citric acid silica extraction produced bio-oil and nanosilica.

## Evidence limitations

This document contains an abstract, not verified full text.
""",
        encoding="utf-8",
    )

    nano_csv = tmp_path / "nanotechnology_evidence.csv"
    pd.DataFrame(
        columns=[
            "technology", "application", "waste_type", "process_stage", "nanomaterial",
            "reported_benefit", "experimental_evidence", "source_title", "authors",
            "year", "doi_or_url", "limitations",
        ]
    ).to_csv(nano_csv, index=False)

    extraction_json = tmp_path / "material_evidence_extraction.json"
    extraction_json.write_text(json.dumps({"results": []}), encoding="utf-8")

    # Build a small deterministic dummy sklearn pipeline for HTC ML gating test
    train_rows = []
    for i in range(6):
        train_rows.append({
            "Feedstock type": "Food waste" if i < 3 else "Lignocellulosic biomass",
            "Raw biomass": f"Feed_{i}",
            "C_B": 42.0 + i,
            "H_B": 5.5,
            "N_B": 1.5,
            "O_B": 38.0,
            "VM_B": 70.0,
            "FC_B": 15.0,
            "Ash_B": 5.0,
            "BW": 0.1,
            "T": 220.0,
            "RT": 60.0,
        })
    X_train = pd.DataFrame(train_rows)[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_train = pd.Series([45.0, 46.0, 47.0, 50.0, 51.0, 52.0])
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", DummyRegressor(strategy="mean"))])
    pipe.fit(X_train, y_train)
    model_path = tmp_path / "hydrochar_yield_model.joblib"
    joblib.dump(pipe, model_path)

    ml_report = tmp_path / "ml_evaluation_report.json"
    ml_report.write_text(
        json.dumps({
            "selected_model": "Extra Trees",
            "data_audit": {"usable_rows": 474},
            "model_results": [{"model": "Extra Trees", "MAE": 9.88, "RMSE": 12.86, "R2": 0.239}],
        }),
        encoding="utf-8",
    )

    return {
        "ds1_csv": ds1_csv,
        "exp_json": exp_json,
        "lit_dir": lit_dir,
        "nano_csv": nano_csv,
        "extraction_json": extraction_json,
        "model_path": model_path,
        "ml_report": ml_report,
    }


def test_csv_input_loading_preserves_whitespace_and_flags_duplicates(tmp_path: Path) -> None:
    csv_path = tmp_path / "inputs.csv"
    csv_path.write_text(
        "material_name,category,moisture_wt_pct,ash_wt_pct,quantity_value,quantity_unit\n"
        "Food waste,Food waste,72.5,  ,100,kg\n"
        "Food waste,Food waste,72.5,  ,100,kg\n"
        "Rice husk,Agricultural residue,10.0,n.a.,50,kg\n",
        encoding="utf-8",
    )
    inputs, audit = load_waste_inputs_from_csv(csv_path)
    assert len(inputs) == 3
    assert audit["exact_duplicate_row_count"] == 1
    assert audit["whitespace_only_cell_count"] == 2
    assert inputs[0].ash_wt_pct is None  # whitespace NEVER converted to 0
    assert inputs[2].ash_wt_pct is None  # non-numeric 'n.a.' NEVER converted to 0


def test_validation_invalid_ranges_and_property_classification() -> None:
    # Invalid negative moisture and missing quantity unit
    bad = WasteInput(
        material_name="Test waste",
        moisture_wt_pct=-5.0,
        ash_wt_pct=110.0,
        quantity_value=20.0,
        quantity_unit=None,
    )
    bad_res = validate_and_characterise_waste(bad)
    assert bad_res["is_valid"] is False
    assert len(bad_res["validation_errors"]) == 3

    # Insufficient data must NOT force a classification
    minimal = WasteInput(material_name="Unknown residue")
    min_res = validate_and_characterise_waste(minimal)
    assert min_res["is_valid"] is True
    assert min_res["classifications"] == ["Insufficient compositional data for property-based classification"]

    # Rich food waste triggers multiple accurate classifications
    rich = WasteInput(
        material_name="Kitchen food waste",
        category="Food waste",
        moisture_wt_pct=74.0,
        starch_wt_pct=35.0,
        protein_wt_pct=22.0,
        lipid_wt_pct=16.0,
        ash_wt_pct=16.0,
        quantity_value=10.0,
        quantity_unit="tonnes",
    )
    rich_res = validate_and_characterise_waste(rich)
    assert rich_res["is_valid"] is True
    for expected in ["High-moisture feedstock", "Starch-rich", "Protein-rich", "Lipid-rich", "High-ash", "Mixed organic waste"]:
        assert expected in rich_res["classifications"]


def test_pathway_eligibility_missing_data_never_excludes_and_datasets_guarded(tmp_path: Path) -> None:
    paths = _setup_synthetic_workspace(tmp_path)

    # Sparse input: missing evidence/properties must yield Uncertain, NOT unsuitable
    sparse_res = evaluate_waste_valorisation(
        WasteInput(material_name="Apple pomace", category="Food waste"),
        dataset1_path=paths["ds1_csv"],
        exp_summary_path=paths["exp_json"],
        discovered_dir=paths["lit_dir"],
        extraction_report_path=paths["extraction_json"],
        nano_evidence_path=paths["nano_csv"],
        ml_model_path=paths["model_path"],
        ml_report_path=paths["ml_report"],
    )
    table = {row["Pathway"]: row for row in sparse_res["ranked_comparison"]["comparison_table"]}
    assert len(table) == len(ALL_PATHWAYS) == 10
    assert "Uncertain" in table["Pyrolysis"]["Eligibility status"]
    assert sparse_res["ml_assessment"]["applicable"] is False
    assert "Blocked" in sparse_res["ml_assessment"]["status"]

    # Dataset 2 yields excluded, Dataset 3 & 4 caveats preserved for Food waste
    assert "EXCLUDED" in table["Hydrothermal liquefaction (HTL)"]["Limitations"]
    assert "3 independent operating regimes" in table["Fermentation"]["Limitations"]
    assert "CC BY NC 3.0" in table["Gasification"]["Limitations"]
    assert "Unavailable" in table["Hydrothermal liquefaction (HTL)"]["Environmental indicators"]


def test_rice_husk_stratified_yields_nano_traceability_ml_gating_and_reproducibility(tmp_path: Path) -> None:
    paths = _setup_synthetic_workspace(tmp_path)

    # Complete input with out-of-domain temperature (T=400 > 370 max in Dataset 5)
    rh_input = WasteInput(
        material_name="Rice husk",
        category="Agricultural residue",
        moisture_wt_pct=10.0,
        ash_wt_pct=18.0,
        volatile_matter_wt_pct=65.0,
        fixed_carbon_wt_pct=17.0,
        carbon_wt_pct=40.0,
        hydrogen_wt_pct=5.0,
        nitrogen_wt_pct=0.5,
        oxygen_wt_pct=36.5,
        cellulose_wt_pct=35.0,
        hemicellulose_wt_pct=20.0,
        lignin_wt_pct=22.0,
        quantity_value=5.0,
        quantity_unit="tonnes",
        target_temperature_c=400.0,
        target_residence_min=60.0,
        target_biomass_to_water_ratio=0.1,
    )

    res1 = evaluate_waste_valorisation(
        rh_input,
        dataset1_path=paths["ds1_csv"],
        exp_summary_path=paths["exp_json"],
        discovered_dir=paths["lit_dir"],
        extraction_report_path=paths["extraction_json"],
        nano_evidence_path=paths["nano_csv"],
        ml_model_path=paths["model_path"],
        ml_report_path=paths["ml_report"],
    )
    res2 = evaluate_waste_valorisation(
        rh_input,
        dataset1_path=paths["ds1_csv"],
        exp_summary_path=paths["exp_json"],
        discovered_dir=paths["lit_dir"],
        extraction_report_path=paths["extraction_json"],
        nano_evidence_path=paths["nano_csv"],
        ml_model_path=paths["model_path"],
        ml_report_path=paths["ml_report"],
    )

    # Reproducibility check
    assert res1 == res2

    # Check Dataset 1 stratified yield basis (must NOT pool daf row 45.0 with dry row 32.5)
    table = {row["Pathway"]: row for row in res1["ranked_comparison"]["comparison_table"]}
    htl_yield = table["Hydrothermal liquefaction (HTL)"]["Reported yield and basis"]
    assert "32.50" in htl_yield
    assert "45.00" not in htl_yield
    assert "NOT pooled" in table["Hydrothermal liquefaction (HTL)"]["Limitations"]

    # Check Block 6 nanotechnology & Block 4 literature traceability
    assert "Fe1/CeO2" in table["Catalyst-assisted conversion"]["Nanotechnology relevance"]
    assert "10.1000/rh.lit.2024" in {ref["doi_or_url"] for ref in res1["source_references"]}
    assert "Abstract-only" in table["Pyrolysis"]["Literature evidence"]

    # Check Block 5 gated ML prediction with out-of-domain warning
    ml = res1["ml_assessment"]
    assert ml["applicable"] is True
    assert ml["out_of_domain"] is True
    assert any("outside BIO4AFRICA training range" in w for w in ml["warnings"])
    assert "NOT experimentally verified" in ml["warnings"][0]

    # Check missing dimensions in scoring & custom weight sensitivity
    htl_scores = res1["ranked_comparison"]["detailed_scores"]["Hydrothermal liquefaction (HTL)"]
    assert "environmental_info_availability" in htl_scores["missing_dimensions"]
    assert "economic_info_availability" in htl_scores["missing_dimensions"]
    assert htl_scores["dimensions"]["environmental_info_availability"]["score"] is None
    assert "weight_sensitivity" in res1["ranked_comparison"]

    custom = evaluate_waste_valorisation(
        rh_input,
        scoring_weights={**DEFAULT_SCORING_WEIGHTS, "feedstock_compatibility": 0.90},
        dataset1_path=paths["ds1_csv"],
        exp_summary_path=paths["exp_json"],
        discovered_dir=paths["lit_dir"],
        extraction_report_path=paths["extraction_json"],
        nano_evidence_path=paths["nano_csv"],
        ml_model_path=paths["model_path"],
        ml_report_path=paths["ml_report"],
    )
    assert custom["ranked_comparison"]["scoring_weights"]["feedstock_compatibility"] == 0.90


def test_decision_support_uses_only_relevant_and_pathway_specific_literature(tmp_path: Path) -> None:
    from waste_val.research_rag import DocumentChunk, IngestedDocument, ResearchEvidenceIndex

    paths = _setup_synthetic_workspace(tmp_path)

    docs = [
        IngestedDocument(
            filename="onion_antioxidant.md",
            relative_path="onion_antioxidant.md",
            file_type="md",
            status="ok",
            total_pages=None,
            readable_pages=1,
            total_characters=120,
            title="Quercetin and antioxidant extraction from onion peel",
            doi="10.1000/onion.antiox",
            evidence_level="Abstract-only; full text not established",
        ),
        IngestedDocument(
            filename="banana_insect.md",
            relative_path="banana_insect.md",
            file_type="md",
            status="ok",
            total_pages=None,
            readable_pages=1,
            total_characters=120,
            title="Banana stem weevil infestation in plantations",
            doi="10.1000/banana.weevil",
            evidence_level="Abstract-only; full text not established",
        ),
        IngestedDocument(
            filename="bagasse_ferm.md",
            relative_path="bagasse_ferm.md",
            file_type="md",
            status="ok",
            total_pages=None,
            readable_pages=1,
            total_characters=120,
            title="Enzymatic hydrolysis and bioethanol fermentation of sugarcane bagasse",
            doi="10.1000/bagasse.ferm",
            evidence_level="Abstract-only; full text not established",
        ),
    ]
    chunks = [
        DocumentChunk(
            chunk_id="onion#c0",
            source_filename="onion_antioxidant.md",
            source_path="onion_antioxidant.md",
            file_type="md",
            page_number=None,
            chunk_index_on_page=0,
            text="Onion peel waste was extracted with ethanol-water to recover quercetin and phenolic antioxidants.",
            document_title="Quercetin and antioxidant extraction from onion peel",
            doi="10.1000/onion.antiox",
            evidence_level="Abstract-only; full text not established",
        ),
        DocumentChunk(
            chunk_id="banana#c0",
            source_filename="banana_insect.md",
            source_path="banana_insect.md",
            file_type="md",
            page_number=None,
            chunk_index_on_page=0,
            text="Insect larvae and banana stem weevil pests caused severe infestation in banana stem crops.",
            document_title="Banana stem weevil infestation in plantations",
            doi="10.1000/banana.weevil",
            evidence_level="Abstract-only; full text not established",
        ),
        DocumentChunk(
            chunk_id="bagasse#c0",
            source_filename="bagasse_ferm.md",
            source_path="bagasse_ferm.md",
            file_type="md",
            page_number=None,
            chunk_index_on_page=0,
            text="Sugarcane bagasse underwent enzymatic hydrolysis and bioethanol fermentation.",
            document_title="Enzymatic hydrolysis and bioethanol fermentation of sugarcane bagasse",
            doi="10.1000/bagasse.ferm",
            evidence_level="Abstract-only; full text not established",
        ),
    ]
    rag_index = ResearchEvidenceIndex(documents=docs, chunks=chunks)

    # 1. Onion peel antioxidant paper must NOT support Gasification, HTL, HTC, etc.
    onion_rep = evaluate_waste_valorisation(
        WasteInput(material_name="Onion peel", category="Food waste"),
        dataset1_path=paths["ds1_csv"],
        exp_summary_path=paths["exp_json"],
        discovered_dir=paths["lit_dir"],
        extraction_report_path=paths["extraction_json"],
        nano_evidence_path=paths["nano_csv"],
        ml_model_path=paths["model_path"],
        ml_report_path=paths["ml_report"],
        rag_index=rag_index,
    )
    onion_table = {r["Pathway"]: r for r in onion_rep["ranked_comparison"]["comparison_table"]}
    for p_name in ["Gasification", "Hydrothermal liquefaction (HTL)", "Hydrothermal carbonization (HTC)", "Pyrolysis"]:
        assert onion_table[p_name]["Literature evidence"] == "No matching local literature passages"

    # 2. Banana stem insect study must be completely excluded from all pathways and references
    banana_rep = evaluate_waste_valorisation(
        WasteInput(material_name="Banana stem", category="Agricultural residue"),
        dataset1_path=paths["ds1_csv"],
        exp_summary_path=paths["exp_json"],
        discovered_dir=paths["lit_dir"],
        extraction_report_path=paths["extraction_json"],
        nano_evidence_path=paths["nano_csv"],
        ml_model_path=paths["model_path"],
        ml_report_path=paths["ml_report"],
        rag_index=rag_index,
    )
    for row in banana_rep["ranked_comparison"]["comparison_table"]:
        assert row["Literature evidence"] == "No matching local literature passages"
    assert "10.1000/banana.weevil" not in {ref.get("doi_or_url") for ref in banana_rep["source_references"]}

    # 3. Sugarcane bagasse fermentation paper supports Enzymatic conversion & Fermentation ONLY
    bagasse_rep = evaluate_waste_valorisation(
        WasteInput(material_name="Sugarcane bagasse", category="Agricultural residue"),
        dataset1_path=paths["ds1_csv"],
        exp_summary_path=paths["exp_json"],
        discovered_dir=paths["lit_dir"],
        extraction_report_path=paths["extraction_json"],
        nano_evidence_path=paths["nano_csv"],
        ml_model_path=paths["model_path"],
        ml_report_path=paths["ml_report"],
        rag_index=rag_index,
    )
    bagasse_table = {r["Pathway"]: r for r in bagasse_rep["ranked_comparison"]["comparison_table"]}
    assert "Enzymatic hydrolysis" in bagasse_table["Enzymatic conversion"]["Literature evidence"]
    assert "bioethanol fermentation" in bagasse_table["Fermentation"]["Literature evidence"]
    assert bagasse_table["Gasification"]["Literature evidence"] == "No matching local literature passages"
    assert bagasse_table["Hydrothermal carbonization (HTC)"]["Literature evidence"] == "No matching local literature passages"
