"""Synthetic unit tests for waste_val.research_discovery."""

from __future__ import annotations

from pathlib import Path

from unittest.mock import MagicMock

import pandas as pd
import pytest

from waste_val.research_discovery import (
    NO_RELEVANT_EVIDENCE_MESSAGE,
    assess_pathway_relevance,
    assess_record_relevance,
    discover_batch_for_catalogue,
    discover_research,
    discover_research_with_diagnostics,
    expand_recognized_material_acronym,
    export_abstracts_to_literature,
    get_material_variants,
    material_match,
    merge_duplicate_records,
    normalize_doi,
    relevance_score,
    search_crossref,
    validate_material_query,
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


def test_empty_query_validation() -> None:
    for raw in ("", "   ", "1234", "??"):
        ok, reason = validate_material_query(raw)
        assert ok is False
        assert reason

    diag = discover_research_with_diagnostics(
        "   ",
        save_outputs=False,
        openalex_fn=lambda m, n: ([], None),
        crossref_fn=lambda m, n: ([], None),
    )
    assert diag["query_valid"] is False
    assert diag["validated_relevant_count"] == 0
    assert diag["message"] == NO_RELEVANT_EVIDENCE_MESSAGE


def test_meaningless_query_abc_rejected_without_returning_api_hits() -> None:
    valid, reason = validate_material_query("ABC")
    assert valid is False
    assert reason is not None

    abc_paper = {
        "title": "ABC transporter gene family in Drosophila",
        "abstract": "We characterized ABC transporter expression across larval stages.",
        "keywords": ["ABC transporter", "entomology"],
        "publication_type": "article",
        "journal": "Insect Molecular Biology",
    }
    assert material_match(abc_paper, "ABC") is False
    assert relevance_score(abc_paper, "ABC") == 0

    called = False

    def should_not_be_trusted(material: str, max_results: int):
        nonlocal called
        called = True
        return [abc_paper], None

    diag = discover_research_with_diagnostics(
        "ABC",
        max_results=5,
        save_outputs=False,
        openalex_fn=should_not_be_trusted,
        crossref_fn=lambda m, n: ([], None),
    )
    assert called is False
    assert diag["query_valid"] is False
    assert diag["retrieved_count"] == 0
    assert diag["validated_relevant_count"] == 0
    assert diag["relevant_records"] == []
    assert diag["message"] == NO_RELEVANT_EVIDENCE_MESSAGE


def test_banana_stem_excludes_insect_study_and_accepts_valorization() -> None:
    insect_study = {
        "title": "Population dynamics of banana stem weevil (Odoiporus longicollis)",
        "authors": "E. Entomologist",
        "year": 2023,
        "source": "OpenAlex",
        "doi": "10.1000/insect.1",
        "publication_type": "article",
        "abstract": (
            "Field infestation of banana stem by weevil larvae and adult insects "
            "was monitored across plantations."
        ),
        "keywords": ["insect pest", "weevil", "infestation"],
        "journal": "Journal of Applied Entomology",
    }
    valorization_study = {
        "title": "Banana stem biochar for dye adsorption from wastewater",
        "authors": "V. Researcher",
        "year": 2024,
        "source": "OpenAlex",
        "doi": "10.1000/banana.val.1",
        "publication_type": "article",
        "abstract": (
            "Banana stem waste was pyrolyzed at 500 C to produce biochar for "
            "methylene blue adsorption from aqueous wastewater."
        ),
        "keywords": ["banana stem", "biochar", "pyrolysis", "adsorption"],
        "journal": "Bioresource Technology",
    }

    assert material_match(insect_study, "Banana stem") is False
    assert relevance_score(insect_study, "Banana stem") == 0
    assert material_match(valorization_study, "Banana stem") is True

    diag = discover_research_with_diagnostics(
        "Banana stem",
        max_results=10,
        save_outputs=False,
        openalex_fn=lambda m, n: ([insect_study, valorization_study], None),
        crossref_fn=lambda m, n: ([], None),
    )
    assert diag["query_valid"] is True
    assert diag["retrieved_count"] == 2
    assert diag["validated_relevant_count"] == 1
    assert diag["excluded_count"] == 1
    assert diag["relevant_records"][0]["doi"] == "10.1000/banana.val.1"
    assert diag["relevant_records"][0]["evidence_level"] == "ABSTRACT ONLY"
    assert "Off-topic" in diag["excluded_records"][0]["exclusion_reason"]


def test_specific_and_unfamiliar_waste_materials_relevance() -> None:
    cases = [
        (
            "Orange peel",
            {
                "title": "Pectin and essential oil extraction from orange peel waste",
                "abstract": "Orange peel agricultural waste underwent hydrothermal extraction of pectin and limonene.",
                "keywords": ["orange peel", "pectin", "extraction", "valorization"],
                "publication_type": "article",
            },
            {
                "title": "Citrus pest oviposition on orange peel",
                "abstract": "Female insects preferred fresh orange peel surfaces during laboratory oviposition assays.",
                "keywords": ["insect", "oviposition"],
                "publication_type": "article",
            },
        ),
        (
            "Onion peel",
            {
                "title": "Quercetin recovery and biochar catalyst synthesis from onion peel",
                "abstract": "Onion peel waste was extracted for flavonoids and carbonized into catalyst support.",
                "keywords": ["onion peel", "extraction", "biochar"],
                "publication_type": "article",
            },
            {
                "title": "Botanical anatomy of onion peel epidermis",
                "abstract": "Light microscopy was used to inspect onion peel cells in classroom teaching.",
                "keywords": ["microscopy", "botany"],
                "publication_type": "article",
            },
        ),
        (
            "Sugarcane bagasse",
            {
                "title": "Enzymatic hydrolysis and bioethanol fermentation of sugarcane bagasse",
                "abstract": "Alkaline pretreatment of sugarcane bagasse improved cellulose hydrolysis and ethanol yield.",
                "keywords": ["sugarcane bagasse", "pretreatment", "fermentation"],
                "publication_type": "article",
            },
            {
                "title": "Borer moth infestation in sugarcane bagasse storage",
                "abstract": "Pest larvae and beetles were counted in stored sugarcane bagasse piles.",
                "keywords": ["pest", "beetle", "larvae"],
                "publication_type": "article",
            },
        ),
        (
            "Jackfruit rind",  # Valid unfamiliar material NOT in the 27-material catalogue
            {
                "title": "Activated carbon from jackfruit rind for heavy metal adsorption",
                "abstract": "Jackfruit rind biomass waste was converted into activated carbon for Pb(II) adsorption.",
                "keywords": ["jackfruit rind", "activated carbon", "adsorption"],
                "publication_type": "article",
            },
            {
                "title": "Clinical allergy case report involving jackfruit rind handling",
                "abstract": "A patient presented with dermatitis after contact with jackfruit rind.",
                "keywords": ["patient", "dermatitis", "allergy"],
                "publication_type": "article",
            },
        ),
    ]

    for material, valid_paper, invalid_paper in cases:
        ok, err = validate_material_query(material)
        assert ok is True, f"Expected valid query for '{material}', got: {err}"

        diag = discover_research_with_diagnostics(
            material,
            max_results=5,
            save_outputs=False,
            openalex_fn=lambda m, n, vp=valid_paper, ip=invalid_paper: ([vp, ip], None),
            crossref_fn=lambda m, n: ([], None),
        )
        assert diag["retrieved_count"] == 2
        assert diag["validated_relevant_count"] == 1
        assert diag["excluded_count"] == 1
        assert diag["relevant_records"][0]["title"] == valid_paper["title"]
        assert diag["relevant_records"][0]["evidence_level"] == "ABSTRACT ONLY"

        # Also verify metadata-only valid record retains METADATA ONLY label
        meta_only = {"title": valid_paper["title"], "abstract": "", "publication_type": "review", "keywords": valid_paper["keywords"]}
        meta_rel = assess_record_relevance(meta_only, material)
        assert meta_rel["is_relevant"] is True
        meta_res = discover_research(
            material,
            save_outputs=False,
            openalex_fn=lambda m, n, mo=meta_only: ([mo], None),
            crossref_fn=lambda m, n: ([], None),
        )
        assert len(meta_res) == 1
        assert meta_res[0]["evidence_level"] == "METADATA ONLY"


def test_onion_peel_antioxidant_retained_without_overclaiming_pathways() -> None:
    antioxidant_paper = {
        "title": "Antioxidant capacity and quercetin extraction from onion peel",
        "abstract": (
            "Onion peel food waste was extracted with ethanol-water solvent to "
            "recover quercetin and phenolic antioxidants."
        ),
        "keywords": ["onion peel", "quercetin", "antioxidant", "phenolics"],
        "publication_type": "article",
    }
    rel = assess_record_relevance(antioxidant_paper, "Onion peel")
    assert rel["is_relevant"] is True
    assert rel["material_relevant"] is True
    assert rel["valorization_relevant"] is True
    assert rel["relevant_pathways"] == []
    assert assess_pathway_relevance(antioxidant_paper, "Gasification")["is_pathway_relevant"] is False
    assert assess_pathway_relevance(antioxidant_paper, "Hydrothermal liquefaction (HTL)")["is_pathway_relevant"] is False
    assert assess_pathway_relevance(antioxidant_paper, "Hydrothermal carbonization (HTC)")["is_pathway_relevant"] is False


def test_openalex_remains_usable_when_crossref_returns_429_or_503(monkeypatch: pytest.MonkeyPatch) -> None:
    resp_429 = MagicMock()
    resp_429.status_code = 429
    resp_429.headers = {"Retry-After": "60"}

    monkeypatch.setattr("waste_val.research_discovery.requests.get", lambda *a, **kw: resp_429)
    cr_records_429, cr_err_429 = search_crossref("orange peel", max_results=5)
    assert cr_records_429 == []
    assert cr_err_429 is not None and "429" in cr_err_429 and "Retry-After=60s" in cr_err_429

    resp_503 = MagicMock()
    resp_503.status_code = 503
    resp_503.headers = {"Retry-After": "1"}
    sleep_calls: list[float] = []
    monkeypatch.setattr("waste_val.research_discovery.requests.get", lambda *a, **kw: resp_503)
    cr_records_503, cr_err_503 = search_crossref("orange peel", max_results=5, max_retries=1, sleep_fn=sleep_calls.append)
    assert cr_records_503 == []
    assert sleep_calls == [1.0]
    assert cr_err_503 is not None and "503" in cr_err_503

    oa_paper = {
        "title": "Orange peel hydrothermal carbonization",
        "authors": "A. Researcher",
        "year": 2024,
        "source": "OpenAlex",
        "doi": "10.1000/op.htc",
        "publication_type": "article",
        "abstract": "Orange peel waste was converted into hydrochar via hydrothermal carbonization.",
        "keywords": ["orange peel", "HTC", "hydrochar"],
        "open_access": True,
        "full_text_url": "https://example.org/op.pdf",
        "landing_page": "https://doi.org/10.1000/op.htc",
        "journal": "Fuel",
    }
    diag = discover_research_with_diagnostics(
        "Orange peel",
        max_results=5,
        save_outputs=False,
        openalex_fn=lambda m, n: ([oa_paper], None),
        crossref_fn=search_crossref,
    )
    assert diag["validated_relevant_count"] == 1
    assert diag["relevant_records"][0]["doi"] == "10.1000/op.htc"
    assert any("503" in err for err in diag["source_errors"])


def test_batch_discovery_avoids_duplicate_api_requests() -> None:
    calls: list[str] = []

    def track_oa(material: str, max_results: int):
        calls.append(material.lower())
        return [], None

    summary = discover_batch_for_catalogue(
        materials=["Orange peel", "orange peel", "ABC"],
        save_outputs=False,
        openalex_fn=track_oa,
        crossref_fn=lambda m, n: ([], None),
    )
    assert calls == ["orange peel"]
    assert summary["per_material_counts"]["ABC"] == 0


def test_msw_acronym_accepted_expanded_and_preserves_abc_xyz_rejection() -> None:
    # Recognized waste acronym accepted (both uppercase and lowercase)
    assert validate_material_query("MSW") == (True, None)
    assert validate_material_query("msw") == (True, None)

    # Meaningless acronyms still rejected
    for bad_acronym in ("ABC", "XYZ"):
        ok, reason = validate_material_query(bad_acronym)
        assert ok is False
        assert reason

    # Acronym expansion & synonym variants preserve original query while expanding
    assert expand_recognized_material_acronym("MSW") == "Municipal Solid Waste"
    assert expand_recognized_material_acronym("msw") == "Municipal Solid Waste"
    assert expand_recognized_material_acronym("Orange peel") == "Orange peel"

    variants = get_material_variants("MSW")
    assert "msw" in variants
    assert "municipal solid waste" in variants

    seen_api_queries: list[str] = []
    msw_paper = {
        "title": "Gasification and anaerobic digestion of municipal solid waste",
        "authors": "M. Author",
        "year": 2024,
        "source": "OpenAlex",
        "doi": "10.1000/msw.1",
        "publication_type": "article",
        "abstract": "Municipal solid waste underwent gasification to syngas and anaerobic digestion for biogas.",
        "keywords": ["municipal solid waste", "gasification", "anaerobic digestion"],
        "open_access": False,
        "full_text_url": "",
        "landing_page": "https://doi.org/10.1000/msw.1",
        "journal": "Waste Management",
    }

    def fake_oa(query: str, max_results: int):
        seen_api_queries.append(query)
        return [msw_paper], None

    diag = discover_research_with_diagnostics(
        "MSW",
        max_results=5,
        save_outputs=False,
        openalex_fn=fake_oa,
        crossref_fn=lambda q, n: ([], None),
    )
    assert seen_api_queries == ["Municipal Solid Waste"]
    assert diag["query_valid"] is True
    assert diag["material"] == "MSW"
    assert diag["expanded_query"] == "Municipal Solid Waste"
    assert diag["validated_relevant_count"] == 1
    assert diag["relevant_records"][0]["material"] == "MSW"
    assert "Gasification" in diag["relevant_records"][0]["relevant_pathways"]
    assert "Anaerobic digestion" in diag["relevant_records"][0]["relevant_pathways"]


def test_openalex_retries_rate_limit_with_bounded_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from waste_val.research_discovery import search_openalex

    limited = MagicMock()
    limited.status_code = 429
    limited.headers = {"Retry-After": "3"}
    ok = MagicMock()
    ok.status_code = 200
    ok.json.return_value = {"results": []}
    responses = iter([limited, ok])
    monkeypatch.setattr("waste_val.research_discovery.requests.get", lambda *a, **kw: next(responses))
    waits: list[float] = []

    records, error = search_openalex("rice husk", max_results=5, max_retries=1, sleep_fn=waits.append)
    assert records == []
    assert error is None
    assert waits == [3.0]


def test_openalex_stops_after_retry_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from waste_val.research_discovery import search_openalex

    limited = MagicMock()
    limited.status_code = 429
    limited.headers = {"Retry-After": "60"}
    calls: list[int] = []
    def always_limited(*args, **kwargs):
        calls.append(1)
        return limited
    monkeypatch.setattr("waste_val.research_discovery.requests.get", always_limited)
    waits: list[float] = []

    records, error = search_openalex("rice husk", max_results=5, max_retries=1, sleep_fn=waits.append)
    assert records == []
    assert len(calls) == 2
    assert waits == [20.0]
    assert error is not None and "429" in error


def test_openalex_retries_rate_limit_with_bounded_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from waste_val.research_discovery import search_openalex

    limited = MagicMock()
    limited.status_code = 429
    limited.headers = {"Retry-After": "3"}
    ok = MagicMock()
    ok.status_code = 200
    ok.json.return_value = {"results": []}
    responses = iter([limited, ok])
    monkeypatch.setattr("waste_val.research_discovery.requests.get", lambda *a, **kw: next(responses))
    waits: list[float] = []

    records, error = search_openalex("rice husk", max_results=5, max_retries=1, sleep_fn=waits.append)
    assert records == []
    assert error is None
    assert waits == [3.0]


def test_openalex_stops_when_provider_cooldown_exceeds_retry_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from waste_val.research_discovery import search_openalex

    limited = MagicMock()
    limited.status_code = 429
    limited.headers = {"Retry-After": "60"}
    calls: list[int] = []
    def always_limited(*args, **kwargs):
        calls.append(1)
        return limited
    monkeypatch.setattr("waste_val.research_discovery.requests.get", always_limited)
    waits: list[float] = []

    records, error = search_openalex("rice husk", max_results=5, max_retries=1, sleep_fn=waits.append)
    assert records == []
    assert len(calls) == 1
    assert waits == []
    assert error is not None and "429" in error and "Retry-After=60s" in error
