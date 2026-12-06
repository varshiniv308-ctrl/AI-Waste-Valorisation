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


def test_all_nine_pages_load_without_exceptions() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert len(at.exception) == 0
    pages = list(at.sidebar.radio[0].options)
    assert len(pages) == 9

    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert len(at.exception) == 0, f"Page '{page}' raised exceptions: {at.exception}"

        if page == "Waste Input and Validation":
            # Verify Available Properties dataframe separates Value & Unit cleanly (no mixed float/str Arrow errors)
            avail_df = at.dataframe[0].value
            assert list(avail_df.columns) == ["Property", "Value", "Unit"]
            assert all(avail_df["Value"].map(lambda x: isinstance(x, str)))


def test_catalogue_material_change_invalidates_stale_decision_report() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    # Populate decision_report for initial material (Rice husk)
    at.sidebar.radio[0].set_value("Multi-Pathway Decision Support").run()
    assert at.session_state["decision_report"] is not None
    assert at.session_state["waste_input"].material_name == "Rice husk"

    # Switch to Catalogue, pick a different material, and load it
    at.sidebar.radio[0].set_value("Waste Material Catalogue").run()
    cat_select = [sb for sb in at.selectbox if sb.label == "Inspect material profile"][0]
    target_mat = "Apple waste" if "Apple waste" in cat_select.options else cat_select.options[0]
    cat_select.set_value(target_mat).run()

    load_btn = [b for b in at.button if b.label == "Load Material into Waste Input & Validation"][0]
    load_btn.click().run()

    assert len(at.exception) == 0
    assert at.session_state["waste_input"].material_name == target_mat
    assert at.session_state["decision_report"] is None


def test_invalid_ml_input_blocks_prediction_and_valid_predicts() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("ML Prediction").run()

    # Set an invalid negative C_B value
    c_input = [n for n in at.number_input if n.label == "C_B (wt%)"][0]
    c_input.set_value(-10.0)
    submit_btn = [b for b in at.button if b.label == "Run Gated HTC Prediction"][0]
    submit_btn.click().run()

    assert len(at.exception) == 0
    err_msgs = [e.value for e in at.error]
    assert any("Prediction blocked" in msg for msg in err_msgs)
    assert not any("Predicted Hydrochar Yield" in m.label for m in at.metric)

    # Restore valid C_B and verify preliminary prediction runs with non-experimental disclaimer
    c_input = [n for n in at.number_input if n.label == "C_B (wt%)"][0]
    c_input.set_value(39.8)
    submit_btn = [b for b in at.button if b.label == "Run Gated HTC Prediction"][0]
    submit_btn.click().run()

    assert len(at.exception) == 0
    assert any("ML Estimate — Not Experimental" in m.label for m in at.metric)


def test_decision_support_evaluation_and_zero_weight_fallback() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Multi-Pathway Decision Support").run()

    for sl in at.slider:
        sl.set_value(0.0)
    run_btn = [b for b in at.button if b.label == "Run Multi-Pathway Decision-Support Evaluation"][0]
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


def test_discovery_page_rejects_abc_and_empty_queries() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("AI Research Discovery and Evidence").run()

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
