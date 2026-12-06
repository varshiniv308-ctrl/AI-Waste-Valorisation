"""Synthetic unit tests for waste_val.material_evidence_extraction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from waste_val.material_evidence_extraction import (
    assess_passage_relevance,
    build_extraction_report,
    extract_material_evidence,
    get_evidence_level,
    material_is_supported,
)
from waste_val.research_rag import ResearchEvidenceIndex


def test_metadata_and_boilerplate_excluded_from_material_matching() -> None:
    metadata_only_passage = """# Study on Rice Husk
**Material searched:** rice husk
**DOI:** 10.1000/fake
**Evidence level:** ABSTRACT ONLY

## Evidence limitations
This document contains an abstract, not verified full text.
"""
    assert material_is_supported("Rice husk", metadata_only_passage) is False

    mismatched_title_passage = (
        "Titanium dioxide photocatalyst loaded with chromium enhanced water splitting."
    )
    is_rel, score = assess_passage_relevance(
        material="Rice husk",
        passage=mismatched_title_passage,
        document_title="Removal of humic acids by rice husk ash",
        base_score=0.35,
    )
    assert is_rel is False
    assert score == 0.0

    supported_passage = "Citric acid leaching of rice husks yielded amorphous silica."
    is_rel_ok, score_ok = assess_passage_relevance(
        material="Rice husk",
        passage=supported_passage,
        document_title="Silica extraction from rice husk",
        base_score=0.30,
    )
    assert is_rel_ok is True
    assert score_ok > 0.30


def test_document_level_evidence_level_propagates_to_all_chunks(tmp_path: Path) -> None:
    lit_dir = tmp_path / "literature"
    lit_dir.mkdir()

    # Long abstract that splits into multiple chunks; only header has ABSTRACT ONLY
    chunk_1_text = " ".join(["Rice husk pyrolysis with NiO catalyst increased bio-oil yield."] * 18)
    chunk_2_text = " ".join(["Rice husk biochar surface area and silica ash properties were measured."] * 18)
    (lit_dir / "rice_husk_pyrolysis.md").write_text(
        f"""# Rice Husk Pyrolysis with NiO Catalyst

**Material searched:** rice husk

**Authors:** A. Hidayat; B. Sutrisno

**Year:** 2025

**Discovery source:** Crossref

**Journal/source title:** Bioresource Test

**DOI:** 10.1234/rh.pyro.2025

**Evidence level:** ABSTRACT ONLY

**Full-text status:** Full text not established

## Abstract

{chunk_1_text} {chunk_2_text}

## Evidence limitations

This document contains an abstract, not verified full text.
Do not infer experimental methods, numerical results, or limitations
that are not explicitly stated in the abstract.
""",
        encoding="utf-8",
    )

    # Unrelated abstract whose title mentions rice husk
    (lit_dir / "unrelated_tio2.md").write_text(
        """# Removal of humic acids by rice husk ash

**Material searched:** rice husk

**Authors:** E. Test

**Year:** 2007

**DOI:** 10.1234/unrelated.2007

**Evidence level:** ABSTRACT ONLY

## Abstract

Titanium dioxide doped with chromium and platinum improved photocatalytic hydrogen production.

## Evidence limitations

This document contains an abstract, not verified full text.
""",
        encoding="utf-8",
    )

    catalogue_csv = tmp_path / "catalogue.csv"
    pd.DataFrame(
        [
            {"material": "Rice husk", "category": "Agricultural residue"},
            {"material": "Orange pomace", "category": "Food waste"},
        ]
    ).to_csv(catalogue_csv, index=False)

    out_json = tmp_path / "extraction.json"
    out_csv = tmp_path / "extraction.csv"
    report = build_extraction_report(
        catalogue_path=catalogue_csv,
        literature_dir=lit_dir,
        output_json=out_json,
        output_csv=out_csv,
        save_outputs=True,
    )

    assert report["materials_analysed"] == 2
    assert report["materials_with_evidence"] == 1

    rh_res = next(r for r in report["results"] if r["material"] == "Rice husk")
    assert rh_res["total_evidence_items"] > 0

    all_evidence = [
        ev
        for dim in rh_res["research_dimensions"]
        for ev in dim["evidence"]
    ]
    assert len(all_evidence) > 0
    for ev in all_evidence:
        assert ev["evidence_level"] == "Abstract-only; full text not established"
        assert ev["document_title"] == "Rice Husk Pyrolysis with NiO Catalyst"
        assert ev["doi"] == "10.1234/rh.pyro.2025"
        assert ev["authors"] == "A. Hidayat; B. Sutrisno"
        assert ev["year"] == "2025"
        assert "10.1234/unrelated.2007" != ev["doi"]
        assert "Do not infer experimental methods" not in ev["supporting_passage"]

    # Direct get_evidence_level check for later chunks inheriting document-level status
    assert (
        get_evidence_level("plain body text without header", document_evidence_level="Abstract-only; full text not established")
        == "Abstract-only; full text not established"
    )

    # Check empty index handling on extract_material_evidence
    empty_idx = ResearchEvidenceIndex(documents=[], chunks=[])
    op_res = extract_material_evidence("Orange pomace", "Food waste", empty_idx)
    assert op_res["total_evidence_items"] == 0
    assert op_res["overall_evidence_status"] == "Evidence not available in current corpus"
