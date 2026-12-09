"""Streamlit application and integration tests for Block 8 (app.py)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"


def _load_app_module():
    """Import app helper functions cleanly without noisy bare-mode Streamlit warnings."""
    for name in list(logging.Logger.manager.loggerDict):
        if name.startswith("streamlit"):
            logging.getLogger(name).setLevel(logging.ERROR)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import app  # noqa: E402

    return app


def test_all_pages_load_without_exceptions_and_catalogue_removed() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    pages = list(at.sidebar.radio[0].options)
    assert pages == [
        "Waste Input & Valorisation Pathways",
        "AI Research Discovery and Evidence",
        "ML Prediction",
        "Nanotechnology Assessment",
        "Experimental Analysis",
        "Dataset Validation",
    ]
    assert "Waste Material Catalogue" not in pages
    assert "Overview Dashboard" not in pages

    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert len(at.exception) == 0, f"Page '{page}' raised exceptions: {at.exception}"

        if page == "Waste Input & Valorisation Pathways":
            # The blank initial form intentionally has no Available Properties table.
            # Submit a valid material first, then verify the populated table and ranking.
            name_input = [ti for ti in at.text_input if ti.label == "Waste / Material Name *"][0]
            name_input.set_value("Jackfruit rind")
            moisture_input = [n for n in at.number_input if n.label == "Moisture (wt%)"][0]
            moisture_input.set_value(72.0)
            submit_btn = [b for b in at.button if b.label == "Validate & Rank Valorisation Pathways"][0]
            submit_btn.click().run()

            assert len(at.exception) == 0
            avail_df = at.dataframe[0].value
            assert list(avail_df.columns) == ["Property", "Value", "Unit"]
            assert all(avail_df["Value"].map(lambda x: isinstance(x, str)))
            assert at.session_state["decision_report"] is not None
            assert len(at.session_state["decision_report"]["ranked_comparison"]["comparison_table"]) == 10


def test_homepage_free_text_validation_ranked_pathways_and_research_navigation() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    # 1. Invalid free-text material (blank) blocks ranked pathways
    name_input = [ti for ti in at.text_input if ti.label == "Waste / Material Name *"][0]
    name_input.set_value("   ")
    submit_btn = [b for b in at.button if b.label == "Validate & Rank Valorisation Pathways"][0]
    submit_btn.click().run()

    assert len(at.exception) == 0
    assert at.session_state["decision_report"] is None
    assert any("Validation failed" in e.value for e in at.error)

    # 2. Valid unfamiliar material outside the 27-material catalogue produces ranked pathways
    name_input = [ti for ti in at.text_input if ti.label == "Waste / Material Name *"][0]
    name_input.set_value("Jackfruit rind")
    moisture_input = [n for n in at.number_input if n.label == "Moisture (wt%)"][0]
    moisture_input.set_value(72.0)
    submit_btn = [b for b in at.button if b.label == "Validate & Rank Valorisation Pathways"][0]
    submit_btn.click().run()

    assert len(at.exception) == 0
    rep = at.session_state["decision_report"]
    assert rep is not None
    assert rep["waste_characterisation"]["material_name"] == "Jackfruit rind"
    assert len(rep["ranked_comparison"]["comparison_table"]) == 10

    # 3. Navigate from pathway results directly to AI Research Discovery and Evidence
    nav_btn = [b for b in at.button if "Explore Research Evidence" in b.label][0]
    nav_btn.click().run()

    assert len(at.exception) == 0
    assert at.session_state["active_page"] == "AI Research Discovery and Evidence"
    search_ti = [ti for ti in at.text_input if ti.label == "Waste material to search"][0]
    assert search_ti.value == "Jackfruit rind"


def test_invalid_ml_input_blocks_prediction_and_valid_predicts() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("ML Prediction").run()

    c_input = [n for n in at.number_input if n.label == "C_B (wt%)"][0]
    c_input.set_value(-10.0)
    submit_btn = [b for b in at.button if b.label == "Run Gated HTC Prediction"][0]
    submit_btn.click().run()

    assert len(at.exception) == 0
    err_msgs = [e.value for e in at.error]
    assert any("Prediction blocked" in msg for msg in err_msgs)
    assert not any("Predicted Hydrochar Yield" in m.label for m in at.metric)

    # The HTC model requires all ten numeric features and a recognised feedstock
    # category. Supplying carbon alone must not be treated as a valid prediction input.
    values = {
        "C_B (wt%)": 39.8,
        "H_B (wt%)": 6.0,
        "N_B (wt%)": 1.0,
        "O_B (wt%)": 30.0,
        "Ash_B (wt%)": 10.0,
        "VM_B (wt%)": 70.0,
        "FC_B (wt%)": 15.0,
        "Biomass-to-Water Ratio (BW, 0.01-1.0)": 0.2,
        "Temperature T (degC)": 250.0,
        "Residence Time RT (min)": 60.0,
    }
    for label, value in values.items():
        [n for n in at.number_input if n.label == label][0].set_value(value)
    [ti for ti in at.text_input if ti.label == "Feedstock Name *"][0].set_value("Food waste sample")
    [sb for sb in at.selectbox if sb.label == "Feedstock Category"][0].set_value("Food waste")

    submit_btn = [b for b in at.button if b.label == "Run Gated HTC Prediction"][0]
    submit_btn.click().run()

    assert len(at.exception) == 0
    assert any("ML Estimate — Not Experimental" in m.label for m in at.metric)


def test_homepage_decision_support_zero_weight_fallback() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    # Scoring controls are intentionally hidden until a valid material is entered.
    [ti for ti in at.text_input if ti.label == "Waste / Material Name *"][0].set_value("Banana peel")
    [n for n in at.number_input if n.label == "Moisture (wt%)"][0].set_value(86.7)
    [b for b in at.button if b.label == "Validate & Rank Valorisation Pathways"][0].click().run()

    for sl in at.slider:
        sl.set_value(0.0)
    run_btn = [b for b in at.button if b.label == "Re-Evaluate Pathways with Updated Weights"][0]
    run_btn.click().run()

    assert len(at.exception) == 0
    assert any("All scoring weights were set to 0" in w.value for w in at.warning)

    rep = at.session_state["decision_report"]
    assert rep is not None
    assert len(rep["ranked_comparison"]["comparison_table"]) == 10
    first_pathway = rep["ranked_comparison"]["comparison_table"][0]["Pathway"]
    det = rep["ranked_comparison"]["detailed_scores"][first_pathway]
    assert det["dimensions"]["environmental_info_availability"]["available"] is False
    assert det["dimensions"]["economic_info_availability"]["score"] is None


def test_research_evidence_display_and_missing_gemini_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("AI Research Discovery and Evidence").run()

    assert len(at.exception) == 0
    assert any("Offline Extractive Mode" in c.value for c in at.sidebar.caption)
    gemini_cb = [cb for cb in at.checkbox if "Gemini" in cb.label][0]
    assert gemini_cb.disabled is True

    query_btn = [b for b in at.button if b.label == "Query Evidence Index"][0]
    query_btn.click().run()

    assert len(at.exception) == 0
    assert len(at.markdown) > 0


def test_export_helpers_and_session_rag_index() -> None:
    app_mod = _load_app_module()
    from waste_val.decision_support import WasteInput, evaluate_waste_valorisation
    from waste_val.research_rag import ResearchEvidenceIndex

    wi = WasteInput(
        material_name="Rice husk",
        category="Agricultural residue",
        moisture_wt_pct=10.5,
        ash_wt_pct=18.2,
        carbon_wt_pct=39.8,
    )
    report = evaluate_waste_valorisation(wi)

    comp_csv = app_mod.build_pathway_comparison_export_csv(report).decode("utf-8")
    char_md = app_mod.build_characterisation_export_md(report).decode("utf-8")
    cit_csv = app_mod.build_evidence_citation_export_csv(report).decode("utf-8")
    sum_md = app_mod.build_decision_summary_md(report).decode("utf-8")

    assert "incompatible yield bases are never pooled" in comp_csv
    assert "Rice husk" in comp_csv
    assert "Missing Properties (Not Imputed or Zero-Filled)" in char_md
    assert "Supporting Evidence and Citation Register" in cit_csv
    assert "Top Ranked Pathway" in sum_md

    base_idx = ResearchEvidenceIndex(documents=[], chunks=[])
    combined = app_mod._build_session_rag_index(
        base_idx,
        [
            {
                "title": "Sample Live Abstract",
                "abstract": "Rice husk hydrothermal carbonization yields hydrochar.",
                "doi": "10.1000/live.1",
                "year": "2025",
                "full_text_status": "Full text not established",
            }
        ],
    )
    assert len(combined.documents) == 1
    assert combined.documents[0].evidence_level == "Abstract-only; full text not established"


def test_discovery_page_rejects_abc_and_empty_queries_and_keeps_essential_fields() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("AI Research Discovery and Evidence").run()

    # Check previously saved discovery table only exposes essential columns
    if len(at.dataframe) > 0:
        saved_cols = list(at.dataframe[0].value.columns)
        assert "relevance_score" not in saved_cols
        assert "doi_status" not in saved_cols

    mat_input = [ti for ti in at.text_input if ti.label == "Waste material to search"][0]
    mat_input.set_value("ABC")
    disc_btn = [b for b in at.button if "Discover Literature" in b.label][0]
    disc_btn.click().run()

    assert len(at.exception) == 0
    assert at.session_state["live_discovery_records"] == []
    assert any("No sufficiently relevant scholarly evidence found for this material." in w.value for w in at.warning)
    metrics_map = {m.label: m.value for m in at.metric}
    assert metrics_map.get("Total Retrieved") == "0"
    assert metrics_map.get("Validated Relevant") == "0"

    mat_input = [ti for ti in at.text_input if ti.label == "Waste material to search"][0]
    mat_input.set_value("   ")
    disc_btn = [b for b in at.button if "Discover Literature" in b.label][0]
    disc_btn.click().run()

    assert len(at.exception) == 0
    assert any("Please enter a valid waste material name to search." in w.value for w in at.warning)
