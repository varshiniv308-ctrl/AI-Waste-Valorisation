"""Synthetic unit tests for waste_val.research_discovery."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from waste_val.research_discovery import (
    discover_batch_for_catalogue,
    discover_research,
    export_abstracts_to_literature,
    material_match,
    merge_duplicate_records,
    normalize_doi,
    relevance_score,
)


def test_doi_and_title_deduplication_across_sources() -> None:
    records = [
        {
            "title": "Preparation &amp; Characterization of Rice Husk Ash Silica",
            "authors": "Author A",
            "year": 2020,
            "source": "OpenAlex",
            "doi": "https://doi.org/10.1016/j.example.2020.01",
            "publication_type": "article",
            "abstract": "",
            "open_access": True,
            "full_text_url": "https://example.org/oa.pdf",
            "landing_page": "https://doi.org/10.1016/j.example.2020.01",
            "journal": "Journal of Waste",
        },
        {
            "title": "Preparation & Characterization of Rice Husk Ash Silica",
            "authors": "",
            "year": 2020,
            "source": "Crossref",
            "doi": "10.1016/j.example.2020.01",
            "publication_type": "journal-article",
            "abstract": "Rice husk ash was leached with acid to yield amorphous silica.",
            "open_access": False,
            "full_text_url": "",
            "landing_page": "https://doi.org/10.1016/j.example.2020.01",
            "journal": "Journal of Waste",
        },
        {
            "title": "Preparation and Characterization of Rice Husk Ash Silica",
            "authors": "Author B",
            "year": 2020,
            "source": "Crossref",
            "doi": "",
            "publication_type": "journal-article",
            "abstract": "Rice husk ash silica extraction.",
            "open_access": False,
            "full_text_url": "",
            "landing_page": "",
            "journal": "",
        },
    ]

    assert normalize_doi("https://doi.org/10.1016/j.example.2020.01") == "10.1016/j.example.2020.01"
    merged = merge_duplicate_records(records)
    # First two merge by normalized DOI; third has slightly different normalized title ("and" vs "&")
    assert len(merged) == 2
    first = merged[0]
    assert first["source"] == "Crossref; OpenAlex"
    assert "Rice husk ash was leached" in first["abstract"]
    assert first["open_access"] is True


def test_relevance_filtering_rejects_unrelated_abstract_with_matching_title() -> None:
    mismatched = {
        "title": "Removal of humic acids by rice husk ash",
        "abstract": (
            "In this study, titanium dioxide was loaded with chromium and platinum "
            "to improve photocatalytic water splitting."
        ),
        "publication_type": "dissertation",
    }
    relevant = {
        "title": "Pyrolysis of agricultural residues",
        "abstract": "Rice husks were pyrolyzed at 500 C to produce bio-oil and biochar.",
        "publication_type": "article",
    }
    component = {
        "title": "Figure 4: XRD pattern of rice husk",
        "abstract": "",
        "publication_type": "component",
    }

    assert material_match(mismatched, "rice husk") is False
    assert relevance_score(mismatched, "rice husk") == 0

    assert material_match(relevant, "rice husk") is True
    assert relevance_score(relevant, "rice husk") > 10

    assert material_match(component, "rice husk") is False


def test_parameterised_and_batch_discovery_preserves_evidence_distinction(tmp_path: Path) -> None:
    catalogue_csv = tmp_path / "catalogue.csv"
    pd.DataFrame(
        [
            {"material": "Rice husk", "category": "Agricultural residue"},
            {"material": "Orange pomace", "category": "Food waste"},
        ]
    ).to_csv(catalogue_csv, index=False)

    def fake_openalex(material: str, max_results: int):
        if material == "Rice husk":
            return (
                [
                    {
                        "title": "Rice husk gasification study",
                        "authors": "A. Author",
                        "year": 2022,
                        "source": "OpenAlex",
                        "doi": "10.1000/rh.1",
                        "publication_type": "article",
                        "abstract": "Rice husk gasification produced syngas and biochar.",
                        "open_access": True,
                        "full_text_url": "https://example.org/rh1.pdf",
                        "landing_page": "https://doi.org/10.1000/rh.1",
                        "journal": "Energy",
                    },
                    {
                        "title": "Rice husk metadata only review",
                        "authors": "B. Author",
                        "year": 2021,
                        "source": "OpenAlex",
                        "doi": "10.1000/rh.2",
                        "publication_type": "review",
                        "abstract": "",
                        "open_access": False,
                        "full_text_url": "",
                        "landing_page": "https://doi.org/10.1000/rh.2",
                        "journal": "Reviews",
                    },
                ],
                None,
            )
        return (
            [
                {
                    "title": "Orange pomace hydrothermal carbonisation",
                    "authors": "C. Author",
                    "year": 2023,
                    "source": "OpenAlex",
                    "doi": "10.1000/op.1",
                    "publication_type": "article",
                    "abstract": "Orange pomace was hydrothermally carbonised into hydrochar.",
                    "open_access": False,
                    "full_text_url": "",
                    "landing_page": "https://doi.org/10.1000/op.1",
                    "journal": "Waste Management",
                }
            ],
            None,
        )

    def fake_crossref(material: str, max_results: int):
        if material == "Rice husk":
            return (
                [
                    {
                        "title": "Rice husk gasification study",
                        "authors": "A. Author",
                        "year": 2022,
                        "source": "Crossref",
                        "doi": "https://doi.org/10.1000/rh.1",
                        "publication_type": "journal-article",
                        "abstract": "Rice husk gasification produced syngas and biochar.",
                        "open_access": False,
                        "full_text_url": "",
                        "landing_page": "https://doi.org/10.1000/rh.1",
                        "journal": "Energy",
                    }
                ],
                None,
            )
        return [], None

    single_csv = tmp_path / "single.csv"
    single_lit = tmp_path / "single_lit"
    single = discover_research(
        "Rice husk",
        max_results=5,
        output_csv=single_csv,
        literature_dir=single_lit,
        save_outputs=True,
        openalex_fn=fake_openalex,
        crossref_fn=fake_crossref,
    )
    assert len(single) == 2
    assert single[0]["evidence_level"] == "ABSTRACT ONLY"
    assert single[1]["evidence_level"] == "METADATA ONLY"
    assert "not verified" in single[0]["full_text_status"].lower()
    # Metadata-only records must NOT be exported as literature files
    assert len(list(single_lit.glob("*.md"))) == 1

    batch_csv = tmp_path / "batch.csv"
    batch_lit = tmp_path / "batch_lit"
    batch = discover_batch_for_catalogue(
        catalogue_path=catalogue_csv,
        max_results_per_material=5,
        output_csv=batch_csv,
        literature_dir=batch_lit,
        save_outputs=True,
        openalex_fn=fake_openalex,
        crossref_fn=fake_crossref,
    )
    assert batch["materials_searched"] == 2
    assert batch["total_unique_records"] == 3
    assert batch["abstract_records"] == 2
    assert batch["metadata_only_records"] == 1
    assert batch["exported_abstract_files"] == 2
    assert len(list(batch_lit.glob("*.md"))) == 2

    # Ensure export_abstracts_to_literature skips empty abstracts directly
    assert export_abstracts_to_literature([{"title": "Empty", "abstract": ""}], output_dir=tmp_path / "noop") == 0
