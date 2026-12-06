"""Synthetic unit tests for waste_val.nanotechnology_assessment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from waste_val.nanotechnology_assessment import (
    COLUMNS,
    assess_catalogue_materials,
    build_assessment,
    extract_dataset1_catalyst_records,
    scan_discovered_abstracts,
    validate_evidence,
)


def _write_synthetic_dataset1(csv_path: Path) -> None:
    rows = [
        {
            "DOI": "https://doi.org/10.1016/j.jaap.2023.106032",
            "Provenance": "Literature compilation",
            "Feedstock": "Orange peel (powder, <=500 um)",
            "process_subtype": "HTL_solvothermal",
            "T_reaction_C": 380.0,
            "t_residence_min": 15.0,
            "pressure_reaction_MPa": "autogenous",
            "solvent_or_medium": "Acetone:Ethanol (3:1 v/v), 100 mL",
            "catalyst": "Fe/CNSs (iron on carbon nanospheres)",
            "cat_biomass_ratio_kg_kg": 0.045,
            "yield_basis": "wt% of dry feedstock",
            "Yield_biooil_wt_pct": 88.9,
            "Yield_char_wt_pct": 27.0,
            "HHV_biooil_MJ_per_kg": 31.2,
        },
        {
            "DOI": "https://doi.org/10.1016/j.fuel.2020.119150",
            "Provenance": "Literature compilation",
            "Feedstock": "Cornstalk",
            "process_subtype": "HTL_solvothermal",
            "T_reaction_C": 300.0,
            "t_residence_min": 30.0,
            "pressure_reaction_MPa": np.nan,
            "solvent_or_medium": "Water/Ethanol",
            "catalyst": "Fe3O4",
            "cat_biomass_ratio_kg_kg": 0.1,
            "yield_basis": "wt% of dry feedstock",
            "Yield_biooil_wt_pct": np.nan,
            "Yield_char_wt_pct": np.nan,
            "HHV_biooil_MJ_per_kg": np.nan,
        },
        # Exact duplicate row of Cornstalk + Fe3O4 to verify duplicate detection
        {
            "DOI": "https://doi.org/10.1016/j.fuel.2020.119150",
            "Provenance": "Literature compilation",
            "Feedstock": "Cornstalk",
            "process_subtype": "HTL_solvothermal",
            "T_reaction_C": 300.0,
            "t_residence_min": 30.0,
            "pressure_reaction_MPa": np.nan,
            "solvent_or_medium": "Water/Ethanol",
            "catalyst": "Fe3O4",
            "cat_biomass_ratio_kg_kg": 0.1,
            "yield_basis": "wt% of dry feedstock",
            "Yield_biooil_wt_pct": np.nan,
            "Yield_char_wt_pct": np.nan,
            "HHV_biooil_MJ_per_kg": np.nan,
        },
        {
            "DOI": "https://doi.org/10.1039/C7SE00090A",
            "Provenance": "Literature compilation",
            "Feedstock": "Aspen wood",
            "process_subtype": "HTL",
            "T_reaction_C": 350.0,
            "t_residence_min": 120.0,
            "pressure_reaction_MPa": np.nan,
            "solvent_or_medium": "Neat bio-crude (no added solvent)",
            "catalyst": "NiMo/Al2O3 (high loading, TK-351)",
            "cat_biomass_ratio_kg_kg": 0.1,
            "yield_basis": "wt% of dry feedstock",
            "Yield_biooil_wt_pct": 77.6,
            "Yield_char_wt_pct": 4.6,
            "HHV_biooil_MJ_per_kg": np.nan,
        },
        {
            "DOI": "https://doi.org/10.1016/j.biortech.2019.122589",
            "Provenance": "Literature compilation",
            "Feedstock": "Prot lignin (Protobind 1000)",
            "process_subtype": "HTC",
            "T_reaction_C": 140.0,
            "t_residence_min": 60.0,
            "pressure_reaction_MPa": np.nan,
            "solvent_or_medium": "Methanol",
            "catalyst": "Co/TiO2",
            "cat_biomass_ratio_kg_kg": 0.1,
            "yield_basis": "wt% of feed lignin",
            "Yield_biooil_wt_pct": 74.0,
            "Yield_char_wt_pct": 11.9,
            "HHV_biooil_MJ_per_kg": np.nan,
        },
        {
            "DOI": "https://doi.org/10.1000/rh.ceo2",
            "Provenance": "Literature compilation",
            "Feedstock": "Rice husk",
            "process_subtype": "HTL",
            "T_reaction_C": 300.0,
            "t_residence_min": 30.0,
            "pressure_reaction_MPa": np.nan,
            "solvent_or_medium": "Water",
            "catalyst": "Fe1/CeO2",
            "cat_biomass_ratio_kg_kg": np.nan,
            "yield_basis": "wt% of dry feedstock",
            "Yield_biooil_wt_pct": 32.5,
            "Yield_char_wt_pct": np.nan,
            "HHV_biooil_MJ_per_kg": np.nan,
        },
        # Unrelated non-catalyst row that must be excluded
        {
            "DOI": "https://doi.org/10.1000/none",
            "Provenance": "Literature compilation",
            "Feedstock": "Wheat straw",
            "process_subtype": "HTL",
            "T_reaction_C": 300.0,
            "t_residence_min": 30.0,
            "pressure_reaction_MPa": np.nan,
            "solvent_or_medium": "Water",
            "catalyst": "none",
            "cat_biomass_ratio_kg_kg": np.nan,
            "yield_basis": "wt% of dry feedstock",
            "Yield_biooil_wt_pct": 20.0,
            "Yield_char_wt_pct": 30.0,
            "HHV_biooil_MJ_per_kg": np.nan,
        },
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def test_dataset1_catalyst_extraction_traceability_and_missing_data(tmp_path: Path) -> None:
    ds1_csv = tmp_path / "master_dataset.csv"
    _write_synthetic_dataset1(ds1_csv)

    records, audit = extract_dataset1_catalyst_records(dataset1_path=ds1_csv)
    assert audit["dataset_present"] is True
    assert audit["duplicate_rows_removed"] == 1
    assert audit["catalyst_rows_matched"] == 5
    assert len(records) == 5

    by_cat = {r["material_or_nanomaterial"]: r for r in records}
    assert "Fe/CNSs (iron on carbon nanospheres)" in by_cat
    assert "Fe3O4" in by_cat
    assert "NiMo/Al2O3 (high loading, TK-351)" in by_cat
    assert "Co/TiO2" in by_cat
    assert "Fe1/CeO2" in by_cat

    # Explicit nanospheres confirmed; oxides without particle-size data NOT assumed nanoscale
    assert by_cat["Fe/CNSs (iron on carbon nanospheres)"]["nanoscale_confirmed_in_dataset"] is True
    assert by_cat["Fe3O4"]["nanoscale_confirmed_in_dataset"] is False
    assert by_cat["Co/TiO2"]["nanoscale_confirmed_in_dataset"] is False
    assert by_cat["NiMo/Al2O3 (high loading, TK-351)"]["nanoscale_confirmed_in_dataset"] is False

    # Missing yields in Fe3O4 Cornstalk row must NEVER be converted to 0
    fe3o4_rec = by_cat["Fe3O4"]
    assert "No quantitative yield recorded" in fe3o4_rec["reported_outcome"]
    assert "missing (NaN)" in fe3o4_rec["missing_information_and_limitations"]
    assert fe3o4_rec["evidence_level"] == "Dataset-documented experimental compilation record"
    assert fe3o4_rec["source_file_or_doi"] == "https://doi.org/10.1016/j.fuel.2020.119150"

    # Missing cat_biomass_ratio in Fe1/CeO2 is explicitly noted
    ceo2_rec = by_cat["Fe1/CeO2"]
    assert "Catalyst-to-biomass ratio missing" in ceo2_rec["missing_information_and_limitations"]


def test_manual_evidence_validation_and_deduplication() -> None:
    df = pd.DataFrame(
        [
            {
                "technology": "Nanomaterial-assisted recovery",
                "application": "Silica extraction",
                "waste_type": "Rice husk",
                "process_stage": "Product recovery",
                "nanomaterial": "Nano-silica",
                "reported_benefit": "High-purity amorphous silica",
                "experimental_evidence": "HCl leaching + 600 C combustion yielded 99.5% silica (~260 m2/g)",
                "source_title": "Preparation of Silica from Rice Husks",
                "authors": "C. Real et al.",
                "year": 1996,
                "doi_or_url": "https://doi.org/10.1111/j.1151-2916.1996.tb08931.x",
                "limitations": "Lab-scale calcination",
            },
            # Duplicate with bare DOI format
            {
                "technology": "Nanomaterial-assisted recovery",
                "application": "Silica extraction",
                "waste_type": "Rice husk",
                "process_stage": "Product recovery",
                "nanomaterial": "Nano-silica",
                "reported_benefit": "High-purity amorphous silica",
                "experimental_evidence": "HCl leaching + 600 C combustion yielded 99.5% silica (~260 m2/g)",
                "source_title": "Preparation of Silica from Rice Husks",
                "authors": "C. Real et al.",
                "year": 1996,
                "doi_or_url": "10.1111/j.1151-2916.1996.tb08931.x",
                "limitations": "Lab-scale calcination",
            },
            # Incomplete row missing DOI and experimental evidence
            {
                "technology": "Nanocatalysis",
                "application": "",
                "waste_type": "Wheat straw",
                "process_stage": "Conversion",
                "nanomaterial": "NiO",
                "reported_benefit": "",
                "experimental_evidence": "  ",
                "source_title": "Incomplete Study",
                "authors": "",
                "year": "",
                "doi_or_url": "",
                "limitations": "",
            },
        ],
        columns=COLUMNS,
    )

    audit = validate_evidence(df)
    assert audit["total_records"] == 3
    assert audit["traceable_records"] == 2
    assert audit["incomplete_records"] == 1
    assert audit["duplicate_records"] == 1
    assert len(audit["verified_records"]) == 2
    assert audit["verified_records"][0]["evidence_level"] == "Research-paper-supported evidence"
    assert "Incomplete manual entry" in audit["verified_records"][1]["evidence_level"]


def test_four_tier_separation_and_catalogue_assessment(tmp_path: Path) -> None:
    ds1_csv = tmp_path / "master_dataset.csv"
    _write_synthetic_dataset1(ds1_csv)

    lit_dir = tmp_path / "discovered"
    lit_dir.mkdir()
    (lit_dir / "rh_nanosilica.md").write_text(
        """# Rice husk ash nano-silica review

**Material searched:** rice husk

**Authors:** S. Hossain

**Year:** 2018

**Discovery source:** OpenAlex

**DOI:** https://doi.org/10.1080/21870764.2018.1539210

**Evidence level:** ABSTRACT ONLY

## Abstract

Rice husk ash contains amorphous silica used to produce nano-silica and nanocomposites.

## Evidence limitations

This document contains an abstract, not verified full text.
""",
        encoding="utf-8",
    )
    # Duplicate abstract with bare DOI should be deduplicated by scan_discovered_abstracts
    (lit_dir / "rh_nanosilica_dup.md").write_text(
        """# Rice husk ash nano-silica review

**Material searched:** rice husk

**DOI:** 10.1080/21870764.2018.1539210

**Evidence level:** ABSTRACT ONLY

## Abstract

Rice husk ash contains amorphous silica used to produce nano-silica and nanocomposites.
""",
        encoding="utf-8",
    )

    scanned = scan_discovered_abstracts(discovered_dir=lit_dir)
    assert len(scanned) == 1
    assert scanned[0]["evidence_level"] == "Abstract-only research lead"
    assert scanned[0]["verification_status"] == "Full-text verification pending"

    evidence_csv = tmp_path / "nanotechnology_evidence.csv"
    pd.DataFrame(columns=COLUMNS).to_csv(evidence_csv, index=False)

    catalogue_csv = tmp_path / "waste_material_catalogue.csv"
    pd.DataFrame(
        [
            {"material": "Rice husk", "category": "Agricultural residue"},
            {"material": "Orange pomace", "category": "Food waste"},
            {"material": "Apple waste", "category": "Food waste"},
        ]
    ).to_csv(catalogue_csv, index=False)

    # Also provide Block 4 extraction report referencing the same rice husk source to test deduplication
    extraction_json = tmp_path / "material_evidence_extraction.json"
    extraction_json.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "material": "Rice husk",
                        "research_dimensions": [
                            {
                                "dimension": "nanotechnology",
                                "evidence": [
                                    {
                                        "document_title": "Rice husk ash nano-silica review",
                                        "doi": "10.1080/21870764.2018.1539210",
                                        "source_document": "rh_nanosilica.md",
                                        "evidence_level": "Abstract-only; full text not established",
                                        "finding": "Rice husk ash used for nano-silica.",
                                        "supporting_passage": "Rice husk ash contains amorphous silica used to produce nano-silica and nanocomposites.",
                                        "limitations": "Abstract only.",
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "nano_assessment.json"
    out_csv = tmp_path / "nano_candidates.csv"
    assessment = build_assessment(
        dataset1_path=ds1_csv,
        evidence_file=evidence_csv,
        discovered_dir=lit_dir,
        catalogue_path=catalogue_csv,
        extraction_report_path=extraction_json,
        output_json=out_json,
        output_csv=out_csv,
        save_outputs=True,
    )

    tiers = assessment["evidence_tiers"]
    assert tiers["1_dataset_experimental_records"]["record_count"] == 5
    assert tiers["2_research_paper_supported_evidence"]["record_count"] == 0
    assert tiers["3_abstract_only_research_leads"]["record_count"] == 1  # deduplicated
    assert tiers["4_unverified_opportunities"]["record_count"] == 4

    cat = assessment["catalogue_material_assessment"]
    assert cat["materials_analysed"] == 3
    by_mat = {m["material"]: m for m in cat["material_assessments"]}

    # Rice husk has BOTH Dataset 1 catalyst record (Fe1/CeO2) and abstract-only lead
    assert by_mat["Rice husk"]["dataset_record_count"] == 1
    assert by_mat["Rice husk"]["abstract_lead_count"] == 1
    assert "Dataset catalyst records and abstract-only leads available" in by_mat["Rice husk"]["evidence_status"]

    # Orange pomace must NOT be conflated with "Orange peel" in Dataset 1
    assert by_mat["Orange pomace"]["dataset_record_count"] == 0
    assert by_mat["Apple waste"]["dataset_record_count"] == 0
    assert "No matching nanotechnology evidence" in by_mat["Apple waste"]["evidence_status"]
    assert "does NOT indicate that nanotechnology is unsuitable" in by_mat["Apple waste"]["limitation_note"]

    # Also test standalone assess_catalogue_materials with missing catalogue path
    missing_cat = assess_catalogue_materials(catalogue_path=tmp_path / "nonexistent.csv")
    assert missing_cat["catalogue_available"] is False
