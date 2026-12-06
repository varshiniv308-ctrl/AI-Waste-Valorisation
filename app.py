"""AI-Assisted Decision Support for Multi-Pathway Valorization of Food and Agricultural Waste.

Block 8 Streamlit workbench integrating:
- Block 2: Dataset validation & CSV input checking
- Block 3: Guarded experimental analysis & provenance-annotated plots
- Block 4: Scholarly discovery (OpenAlex/Crossref) & local TF-IDF RAG (optional Gemini)
- Block 5: Gated BIO4AFRICA HTC ML prediction
- Block 6: Four-tier nanotechnology evidence assessment
- Block 7: Multi-pathway valorization decision-support engine
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from waste_val.decision_support import (
    ALL_PATHWAYS,
    DEFAULT_SCORING_WEIGHTS,
    WasteInput,
    _predict_htc_ml_gated,
    evaluate_waste_valorisation,
    load_waste_inputs_from_csv,
    validate_and_characterise_waste,
)
from waste_val.nanotechnology_assessment import build_assessment as build_nano_assessment
from waste_val.research_discovery import (
    NO_RELEVANT_EVIDENCE_MESSAGE,
    discover_research,
    discover_research_with_diagnostics,
)
from waste_val.research_rag import (
    RESEARCH_THEMES,
    DocumentChunk,
    IngestedDocument,
    ResearchEvidenceIndex,
    query_research_evidence,
)

# ==========================================================
# 1. PROJECT PATHS & PAGE CONFIG
# ==========================================================

DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "datasets"
LITERATURE_DIR = DATA_DIR / "literature"
DISCOVERED_DIR = LITERATURE_DIR / "discovered"
REPORT_DIR = ROOT / "reports"
ANALYSIS_DIR = REPORT_DIR / "analysis"

CATALOGUE_FILE = REPORT_DIR / "waste_material_catalogue.csv"
EVIDENCE_FILE = REPORT_DIR / "material_evidence_extraction.json"
ML_REPORT_FILE = REPORT_DIR / "ml_evaluation_report.json"
ML_COMPARISON_FILE = REPORT_DIR / "ml_model_comparison.csv"
ML_PREDICTIONS_FILE = REPORT_DIR / "ml_test_predictions.csv"
NANO_FILE = REPORT_DIR / "nanotechnology_assessment.json"
NANO_CANDIDATES_FILE = REPORT_DIR / "nanotechnology_research_candidates.csv"
DISCOVERY_FILE = REPORT_DIR / "research_discovery_results.csv"
VALIDATION_FILE = REPORT_DIR / "dataset_validation_report.json"
VALIDATION_SUMMARY_FILE = REPORT_DIR / "dataset_validation_summary.md"
EXP_SUMMARY_FILE = ANALYSIS_DIR / "experimental_analysis_summary.json"
PLOTS_MANIFEST_FILE = ANALYSIS_DIR / "generated_plots_manifest.json"
ML_MODEL_FILE = ROOT / "models" / "hydrochar_yield_model.joblib"

PAGES = [
    "Overview Dashboard",
    "Waste Material Catalogue",
    "Waste Input and Validation",
    "Experimental Analysis",
    "AI Research Discovery and Evidence",
    "Multi-Pathway Decision Support",
    "ML Prediction",
    "Nanotechnology Assessment",
    "Dataset Validation",
]

st.set_page_config(
    page_title="AI Waste Valorization Workbench",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# 2. PURPLE & SUSTAINABLE GREEN SCIENTIFIC THEME
# ==========================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0E101F;
        color: #F3F4FA;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1360px;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #171330 0%, #0F1D22 100%);
        border-right: 1px solid #32365E;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1D183B 0%, #122926 100%);
        border: 1px solid #413D75;
        padding: 14px 16px;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(10, 12, 26, 0.28);
    }
    [data-testid="stMetricLabel"] {
        color: #C7CEEA !important;
        font-size: 0.84rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    .hero-banner {
        padding: 26px 30px;
        border-radius: 16px;
        background: linear-gradient(125deg, #4C1D95 0%, #0F5132 100%);
        border: 1px solid #8B5CF6;
        margin-bottom: 20px;
        box-shadow: 0 10px 26px rgba(10, 12, 26, 0.45);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.85rem;
        line-height: 1.25;
        margin: 0 0 8px 0;
    }
    .hero-banner p {
        color: #DCFCE7;
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.5;
    }
    .page-header {
        padding: 16px 20px;
        border-radius: 12px;
        background: linear-gradient(110deg, rgba(91, 33, 182, 0.35) 0%, rgba(16, 185, 129, 0.16) 100%);
        border: 1px solid #4C3F82;
        border-left: 5px solid #10B981;
        margin-bottom: 18px;
    }
    .page-header h2 {
        margin: 0 0 4px 0;
        font-size: 1.55rem;
        color: #FFFFFF;
    }
    .page-header p {
        margin: 0;
        color: #CBD5E1;
        font-size: 0.92rem;
    }
    .card-panel {
        background-color: #16182E;
        border: 1px solid #323862;
        border-radius: 12px;
        padding: 15px 17px;
        margin-bottom: 12px;
        min-height: 100%;
    }
    .sidebar-card {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.22) 0%, rgba(16, 185, 129, 0.16) 100%);
        border: 1px solid #5B4B8A;
        border-radius: 10px;
        padding: 12px 14px;
        margin: 6px 0 10px 0;
    }
    .badge-green {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        background-color: #0D3B2E;
        color: #6EE7B7;
        border: 1px solid #10B981;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-purple {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        background-color: #2E1B4B;
        color: #DDD6FE;
        border: 1px solid #8B5CF6;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-amber {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        background-color: #422D0E;
        color: #FDE68A;
        border: 1px solid #F59E0B;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-red {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        background-color: #451621;
        color: #FCA5A5;
        border: 1px solid #EF4444;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
    }
    .muted-caption {
        color: #B4BED8;
        font-size: 13px;
    }
    div[data-testid="stExpander"] {
        background-color: #15172B;
        border: 1px solid #333860;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #171932;
        border: 1px solid #2E335B;
        border-radius: 8px 8px 0 0;
        padding: 8px 14px;
        color: #CBD5E1;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2D1E5F !important;
        border-color: #8B5CF6 !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent purple-and-green scientific page header."""
    st.markdown(
        f"""
        <div class="page-header">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================================
# 3. CACHED DATA & ENGINE LOADERS
# ==========================================================

@st.cache_data
def load_json(path_string: str) -> Any:
    path = Path(path_string)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


@st.cache_data
def load_csv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_cached_nano_assessment() -> dict[str, Any]:
    return build_nano_assessment(save_outputs=False)


@st.cache_resource
def load_base_rag_index() -> ResearchEvidenceIndex:
    if not LITERATURE_DIR.exists():
        return ResearchEvidenceIndex(documents=[], chunks=[])
    return ResearchEvidenceIndex.from_directories(literature_dir=LITERATURE_DIR)


def get_dataset_files() -> list[Path]:
    if not DATASET_DIR.exists():
        return []
    extensions = {".csv", ".xlsx", ".xls"}
    return sorted(
        f for f in DATASET_DIR.rglob("*")
        if f.is_file() and f.suffix.lower() in extensions
    )


def get_literature_files() -> list[Path]:
    if not LITERATURE_DIR.exists():
        return []
    extensions = {".pdf", ".md", ".txt"}
    return sorted(
        f for f in LITERATURE_DIR.rglob("*")
        if f.is_file() and f.suffix.lower() in extensions and not f.name.startswith(".")
    )


def metric_number(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (ValueError, TypeError):
        return "N/A"


def _normalize_category(value: Any) -> str | None:
    """Normalize empty or 'Unspecified' categories to None."""
    cleaned = str(value or "").strip()
    if not cleaned or cleaned.lower() in {"unspecified", "none", "nan"}:
        return None
    return cleaned


def _format_property_unit(field_name: str) -> str:
    """Return explicit scientific unit label for a tracked property."""
    if field_name.endswith("_wt_pct"):
        return "wt%"
    if field_name == "target_temperature_c":
        return "degC"
    if field_name == "target_residence_min":
        return "min"
    if field_name == "target_biomass_to_water_ratio":
        return "ratio (mass/mass)"
    return ""


def _init_session_state() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview Dashboard"
    if "waste_input" not in st.session_state:
        st.session_state["waste_input"] = WasteInput(
            material_name="Rice husk",
            category="Agricultural residue",
            moisture_wt_pct=10.5,
            ash_wt_pct=18.2,
            volatile_matter_wt_pct=63.0,
            fixed_carbon_wt_pct=18.8,
            carbon_wt_pct=39.8,
            hydrogen_wt_pct=5.1,
            nitrogen_wt_pct=0.4,
            oxygen_wt_pct=36.5,
            cellulose_wt_pct=35.0,
            hemicellulose_wt_pct=20.0,
            lignin_wt_pct=21.0,
            quantity_value=10.0,
            quantity_unit="tonnes",
            target_temperature_c=220.0,
            target_residence_min=60.0,
            target_biomass_to_water_ratio=0.1,
        )
    if "live_discovery_records" not in st.session_state:
        st.session_state["live_discovery_records"] = []
    if "live_discovery_material" not in st.session_state:
        st.session_state["live_discovery_material"] = ""
    if "live_discovery_diagnostics" not in st.session_state:
        st.session_state["live_discovery_diagnostics"] = None
    if "decision_report" not in st.session_state:
        st.session_state["decision_report"] = None
    if "status_banner" not in st.session_state:
        st.session_state["status_banner"] = None


# ==========================================================
# 4. TRACEABLE REPORT EXPORT HELPERS
# ==========================================================

def build_pathway_comparison_export_csv(report: dict[str, Any]) -> bytes:
    """Export pathway comparison table retaining units, basis notes, and limitations."""
    rows = report.get("ranked_comparison", {}).get("comparison_table", [])
    df = pd.DataFrame(rows)
    header_comment = (
        "# AI-Assisted Multi-Pathway Waste Valorization Comparison\n"
        f"# Material: {report['waste_characterisation']['material_name']} "
        f"({report['waste_characterisation']['category']})\n"
        "# Note: Missing values are NOT zero; incompatible yield bases are never pooled; "
        "ML predictions are preliminary and not experimentally verified.\n"
    )
    return (header_comment + df.to_csv(index=False)).encode("utf-8")


def build_characterisation_export_md(report: dict[str, Any]) -> bytes:
    """Export waste characterisation report with missing fields and warnings."""
    char = report["waste_characterisation"]
    lines = [
        f"# Waste Characterisation Report: {char['material_name']}",
        "",
        f"- **Category**: {char['category']}",
        f"- **Validation Status**: {'Valid' if char['is_valid'] else 'Invalid'}",
        f"- **Property Classifications**: {', '.join(char['classifications'])}",
        f"- **Data Completeness**: {char['completeness_fraction'] * 100:.1f}%",
        "",
        "## Available Properties (with units)",
    ]
    if char["available_fields"]:
        for k, v in char["available_fields"].items():
            unit = "wt%" if k.endswith("_wt_pct") else ("degC" if k == "target_temperature_c" else ("min" if k == "target_residence_min" else ""))
            lines.append(f"- `{k}`: `{v}` {unit}".strip())
    else:
        lines.append("- None provided.")

    lines.extend(["", "## Missing Properties (Not Imputed or Zero-Filled)"])
    for m in char["missing_fields"]:
        lines.append(f"- `{m}`")

    if char["validation_warnings"] or char["validation_errors"]:
        lines.extend(["", "## Validation Errors & Warnings"])
        for e in char["validation_errors"]:
            lines.append(f"- **Error**: {e}")
        for w in char["validation_warnings"]:
            lines.append(f"- **Warning**: {w}")

    lines.extend(["", "## Limitations", "- Missing properties must not be assumed equal to zero."])
    return "\n".join(lines).encode("utf-8")


def build_evidence_citation_export_csv(report: dict[str, Any]) -> bytes:
    """Export supporting citations, DOIs, licenses, and evidence levels."""
    refs = report.get("source_references", [])
    if refs:
        df = pd.DataFrame(refs).fillna("Not specified")
    else:
        df = pd.DataFrame(columns=["source", "doi_or_url", "evidence_type", "license"])
    header_comment = (
        "# Supporting Evidence and Citation Register\n"
        f"# Material: {report['waste_characterisation']['material_name']}\n"
        "# Note: Abstract-only records are not full-text verified; respect Dataset 4 CC BY NC 3.0 license.\n"
    )
    return (header_comment + df.to_csv(index=False)).encode("utf-8")


def build_decision_summary_md(report: dict[str, Any]) -> bytes:
    """Export complete decision-support summary preserving limitations and provenance."""
    char = report["waste_characterisation"]
    comp = report["ranked_comparison"]
    ml = report["ml_assessment"]
    lines = [
        f"# Multi-Pathway Valorization Decision-Support Summary: {char['material_name']}",
        "",
        f"- **Category**: {char['category']}",
        f"- **Classifications**: {', '.join(char['classifications'])}",
        f"- **Top Ranked Pathway (under current weights)**: {comp['weight_sensitivity']['top_ranked_primary']}",
        f"- **Weight Sensitivity**: {comp['weight_sensitivity']['rank_stability']}",
        "",
        "## Ranked Pathways",
    ]
    for row in comp["comparison_table"]:
        lines.append(
            f"- **Rank {row['Rank']}: {row['Pathway']}** ({row['Pathway family']}) — "
            f"*{row['Eligibility status']}* | Yield: {row['Reported yield and basis']} | {row['Explanation for ranking']}"
        )

    lines.extend([
        "",
        "## Gated HTC ML Assessment",
        f"- **Status**: {ml['status']}",
        f"- **Predicted Hydrochar Yield**: {ml.get('predicted_yield_pct')}% ({ml.get('provenance_tag')})" if ml.get("applicable") else "- **Predicted Hydrochar Yield**: Not generated",
        "",
        "## Missing-Data Warnings",
    ])
    for w in report.get("missing_data_warnings", []):
        lines.append(f"- {w}")

    lines.extend(["", "## Assumptions and Scientific Limitations"])
    for lim in report.get("assumptions_and_limitations", []):
        lines.append(f"- {lim}")

    lines.extend(["", "## Source References"])
    for ref in report.get("source_references", []):
        lines.append(f"- {ref.get('source')} | {ref.get('doi_or_url')} | {ref.get('evidence_type')}")

    return "\n".join(lines).encode("utf-8")


def _build_session_rag_index(base_index: ResearchEvidenceIndex, live_records: list[dict[str, Any]]) -> ResearchEvidenceIndex:
    """Combine local literature index with in-memory live discovery abstracts (read-only)."""
    if not live_records:
        return base_index
    extra_docs: list[IngestedDocument] = []
    extra_chunks: list[DocumentChunk] = []
    seen_titles = {d.title for d in base_index.documents if d.title}
    for idx, rec in enumerate(live_records):
        abs_text = str(rec.get("abstract") or "").strip()
        title = str(rec.get("title") or f"Live record {idx}")
        if not abs_text or title in seen_titles:
            continue
        seen_titles.add(title)
        fname = f"live_discovery_{idx}.md"
        doc = IngestedDocument(
            filename=fname,
            relative_path=fname,
            file_type="md",
            status="ok",
            total_pages=None,
            readable_pages=1,
            total_characters=len(abs_text),
            title=title,
            authors=str(rec.get("authors") or "") or None,
            year=str(rec.get("year") or "") or None,
            doi=str(rec.get("doi") or "") or None,
            source_info=str(rec.get("journal") or rec.get("source") or "") or None,
            evidence_level="Abstract-only; full text not established",
            full_text_status=str(rec.get("full_text_status") or ""),
        )
        chunk = DocumentChunk(
            chunk_id=f"{fname}#c0",
            source_filename=fname,
            source_path=fname,
            file_type="md",
            page_number=None,
            chunk_index_on_page=0,
            text=abs_text,
            document_title=title,
            doi=doc.doi,
            authors=doc.authors,
            year=doc.year,
            source_info=doc.source_info,
            evidence_level="Abstract-only; full text not established",
        )
        extra_docs.append(doc)
        extra_chunks.append(chunk)
    if not extra_chunks:
        return base_index
    return ResearchEvidenceIndex(
        documents=list(base_index.documents) + extra_docs,
        chunks=list(base_index.chunks) + extra_chunks,
    )


# ==========================================================
# 5. INITIALISE STATE & SIDEBAR NAVIGATION
# ==========================================================

_init_session_state()

catalogue = load_csv(str(CATALOGUE_FILE))
evidence_report = load_json(str(EVIDENCE_FILE))
ml_report = load_json(str(ML_REPORT_FILE))
ml_comparison = load_csv(str(ML_COMPARISON_FILE))
ml_predictions = load_csv(str(ML_PREDICTIONS_FILE))
discovery_csv_df = load_csv(str(DISCOVERY_FILE))
validation_report = load_json(str(VALIDATION_FILE))
exp_summary = load_json(str(EXP_SUMMARY_FILE))
plots_manifest = load_json(str(PLOTS_MANIFEST_FILE))

dataset_files = get_dataset_files()
literature_files = get_literature_files()
base_rag_index = load_base_rag_index()

st.sidebar.markdown("## 🌱 AI-WASTE Workbench")
st.sidebar.caption("Multi-Pathway Valorisation Decision Support")

selected_page = st.sidebar.radio(
    "NAVIGATION",
    PAGES,
    key="active_page",
)

st.sidebar.divider()
active_wi: WasteInput = st.session_state["waste_input"]
active_char_sidebar = validate_and_characterise_waste(active_wi)
st.sidebar.markdown("### Active Feedstock")
st.sidebar.markdown(
    f"""
    <div class="sidebar-card">
        <div style="font-weight:700;color:#FFFFFF;font-size:15px;">{active_wi.material_name}</div>
        <div class="muted-caption" style="margin-top:4px;">Category: {active_wi.category or 'Unspecified'}</div>
        <div class="muted-caption">Completeness: {active_char_sidebar['completeness_fraction'] * 100:.0f}%</div>
    </div>
    """,
    unsafe_allow_html=True,
)

gemini_configured = bool(os.environ.get("GEMINI_API_KEY", "").strip())
st.sidebar.caption(
    "AI Synthesis: Gemini API active"
    if gemini_configured
    else "AI Synthesis: Offline Extractive Mode"
)
st.sidebar.caption("Evidence-first • No fabricated metrics")

if st.session_state.get("status_banner"):
    st.success(st.session_state.pop("status_banner"))


# ==========================================================
# 6. PAGE 1 — OVERVIEW DASHBOARD
# ==========================================================

if selected_page == "Overview Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <span class="badge-green">SCIENTIFIC WORKBENCH</span>
            <span class="badge-purple">10 VALORIZATION PATHWAYS</span>
            <h1 style="margin-top:10px;">🌱 AI-Assisted Decision Support for Multi-Pathway Valorization of Food and Agricultural Waste</h1>
            <p>
            Evidence-first analytical workbench integrating validated experimental datasets (Datasets 1–5),
            traceable scholarly retrieval, gated BIO4AFRICA HTC machine learning, and four-tier nanotechnology assessment.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_count = (
        validation_report.get("dataset_count")
        if isinstance(validation_report, dict)
        else len([d for d in DATASET_DIR.iterdir() if d.is_dir()]) if DATASET_DIR.exists() else 0
    )
    evidence_materials = evidence_report.get("materials_with_evidence", 0) if isinstance(evidence_report, dict) else 0
    indexed_docs = len(base_rag_index.documents)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Catalogue Materials", metric_number(len(catalogue)))
    c2.metric("Validated Datasets", metric_number(dataset_count))
    c3.metric("Indexed Literature Docs", metric_number(indexed_docs))
    c4.metric("Materials w/ Evidence", metric_number(evidence_materials))

    st.divider()
    st.subheader("End-to-End Analytical Workflow")

    workflow_steps = [
        ("01", "Waste Input", "Structured form or CSV upload allowing partial compositions without zero-filling", "Waste Input and Validation"),
        ("02", "Validation & Characterisation", "Block 2 range/closure validation and property-based classification", "Waste Input and Validation"),
        ("03", "Research Discovery & RAG", "OpenAlex/Crossref discovery and local TF-IDF retrieval with abstract-level tagging", "AI Research Discovery and Evidence"),
        ("04", "Evidence & ML Integration", "Stratified Datasets 1–5, gated BIO4AFRICA HTC ML model, and Block 6 nanotechnology", "ML Prediction"),
        ("05", "Eligibility, Ranking & Export", "10-pathway comparison, sensitivity check, and traceable downloadable reports", "Multi-Pathway Decision Support"),
    ]
    cols = st.columns(len(workflow_steps))
    for col, (num, title, desc, target_page) in zip(cols, workflow_steps):
        with col:
            st.markdown(
                f"""
                <div class="card-panel">
                    <span class="badge-purple">STEP {num}</span>
                    <h4 style="margin:8px 0 4px 0;color:#FFFFFF;">{title}</h4>
                    <p class="muted-caption">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Dataset & Research Coverage")
        if isinstance(evidence_report, dict):
            analysed = int(evidence_report.get("materials_analysed", 0) or 0)
            with_ev = int(evidence_report.get("materials_with_evidence", 0) or 0)
            without_ev = int(evidence_report.get("materials_without_matching_evidence", 0) or 0)
            a, b, c = st.columns(3)
            a.metric("Analysed", analysed)
            b.metric("With Evidence", with_ev)
            c.metric("No Match Yet", without_ev)
            if analysed > 0:
                st.progress(with_ev / analysed, text=f"Local corpus match coverage: {with_ev}/{analysed} catalogue materials")
            st.info("No matching evidence in the current corpus does not prove absence of scientific research.")
        else:
            st.warning("Material evidence report not found.")

    with right:
        st.subheader("System Module Availability")
        components = [
            ("Waste Material Catalogue", CATALOGUE_FILE),
            ("Dataset Validation Report", VALIDATION_FILE),
            ("Experimental Analysis Summary", EXP_SUMMARY_FILE),
            ("Material Evidence Extraction", EVIDENCE_FILE),
            ("Trained HTC ML Model", ML_MODEL_FILE),
            ("Nanotechnology Assessment", NANO_FILE),
        ]
        for label, path in components:
            badge = '<span class="badge-green">Ready</span>' if path.exists() else '<span class="badge-amber">Missing</span>'
            st.markdown(
                f"""
                <div class="card-panel" style="padding:10px 14px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;">
                    <span style="color:#F3F4FA;font-weight:500;">{label}</span>
                    {badge}
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==========================================================
# 7. PAGE 2 — WASTE MATERIAL CATALOGUE
# ==========================================================

elif selected_page == "Waste Material Catalogue":
    render_page_header(
        "🌿 Waste Material Catalogue",
        "Explore 27 dataset-derived feedstocks linked with Block 4 literature evidence and Block 6 nanotechnology coverage.",
    )

    if catalogue.empty:
        st.warning("Material catalogue is unavailable.")
    else:
        nano_data = load_cached_nano_assessment()
        nano_by_mat = {
            item["material"]: item
            for item in nano_data.get("catalogue_material_assessment", {}).get("material_assessments", [])
        }
        ev_by_mat = {
            item["material"]: item
            for item in (evidence_report.get("results", []) if isinstance(evidence_report, dict) else [])
        }

        enriched = catalogue.copy()
        enriched["literature_evidence_items"] = enriched["material"].map(
            lambda m: ev_by_mat.get(m, {}).get("total_evidence_items", 0)
        )
        enriched["nano_dataset_records"] = enriched["material"].map(
            lambda m: nano_by_mat.get(m, {}).get("dataset_record_count", 0)
        )
        enriched["nano_status"] = enriched["material"].map(
            lambda m: nano_by_mat.get(m, {}).get("evidence_status", "Not assessed")
        )

        f1, f2 = st.columns([1, 2])
        categories = ["All"] + sorted(enriched["category"].dropna().unique().tolist()) if "category" in enriched.columns else ["All"]
        selected_cat = f1.selectbox("Filter by category", categories)
        search_q = f2.text_input("Search material name", placeholder="e.g. Rice husk, Apple, Corn...")

        filtered = enriched.copy()
        if selected_cat != "All":
            filtered = filtered[filtered["category"] == selected_cat]
        if search_q:
            filtered = filtered[filtered["material"].astype(str).str.contains(search_q, case=False, na=False)]

        k1, k2, k3 = st.columns(3)
        k1.metric("Materials Displayed", len(filtered))
        k2.metric("With Literature Evidence", int((filtered["literature_evidence_items"] > 0).sum()))
        k3.metric("With Dataset Catalyst Records", int((filtered["nano_dataset_records"] > 0).sum()))

        st.dataframe(filtered, width="stretch", hide_index=True)

        if not filtered.empty:
            chosen = st.selectbox("Inspect material profile", filtered["material"].dropna().tolist())
            row_data = filtered[filtered["material"] == chosen].iloc[0]
            cat_label = str(row_data.get("category") or "Unspecified")
            cat_badge_cls = "badge-green" if "food" in cat_label.lower() else "badge-purple"
            lit_count = int(row_data.get("literature_evidence_items", 0))
            nano_count = int(row_data.get("nano_dataset_records", 0))

            with st.container(border=True):
                st.markdown(
                    f"""
                    <h3 style="margin-bottom:6px;color:#FFFFFF;">{chosen}</h3>
                    <span class="{cat_badge_cls}">{cat_label}</span>
                    <span class="badge-purple">Literature Items: {lit_count}</span>
                    <span class="badge-green">Dataset Catalysts: {nano_count}</span>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("")
                m1, m2, m3 = st.columns(3)
                m1.metric("Category", cat_label)
                m2.metric("Literature Evidence Items", lit_count)
                m3.metric("Dataset Catalyst Records", nano_count)
                st.write(f"**Nanotechnology Evidence Status:** {row_data.get('nano_status')}")
                st.write(f"**Source Dataset:** {row_data.get('source_dataset')} (`{row_data.get('source_sheet')}`)")

                if st.button("Load Material into Waste Input & Validation", type="primary"):
                    st.session_state["waste_input"] = WasteInput(
                        material_name=str(chosen),
                        category=_normalize_category(row_data.get("category")),
                    )
                    st.session_state["decision_report"] = None
                    st.session_state.pop("characterisation", None)
                    st.session_state["status_banner"] = (
                        f"Loaded '{chosen}' as active material (compositional fields left blank until provided; stale decision report cleared)."
                    )
                    st.rerun()

        st.download_button(
            "Download Enriched Catalogue CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="waste_material_catalogue_enriched.csv",
            mime="text/csv",
        )


# ==========================================================
# 8. PAGE 3 — WASTE INPUT AND VALIDATION
# ==========================================================

elif selected_page == "Waste Input and Validation":
    render_page_header(
        "🧪 Waste Input and Characterisation",
        "Provide known feedstock properties or upload a CSV. Unknown fields remain missing and are never converted to zero.",
    )

    tab_form, tab_csv = st.tabs(["Manual Property Input", "Optional CSV Upload"])
    current_wi: WasteInput = st.session_state["waste_input"]

    with tab_form:
        with st.form("waste_input_form"):
            b1, b2, b3, b4 = st.columns([2, 1.5, 1, 1])
            mat_name = b1.text_input("Waste / Material Name *", value=current_wi.material_name)
            cat_options = ["Food waste", "Agricultural residue", "Unspecified"]
            cat_idx = cat_options.index(current_wi.category) if current_wi.category in cat_options else 2
            mat_cat = b2.selectbox("Category", cat_options, index=cat_idx)
            qty_val = b3.number_input("Available Quantity", min_value=0.0, value=current_wi.quantity_value, placeholder="Optional")
            qty_unit = b4.text_input("Quantity Unit", value=current_wi.quantity_unit or "", placeholder="e.g. tonnes, kg")

            st.markdown("#### Proximate & Moisture Properties (wt%, leave blank if unknown)")
            p1, p2, p3, p4 = st.columns(4)
            moisture = p1.number_input("Moisture (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.moisture_wt_pct, placeholder="Missing")
            ash = p2.number_input("Ash (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.ash_wt_pct, placeholder="Missing")
            vm = p3.number_input("Volatile Matter (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.volatile_matter_wt_pct, placeholder="Missing")
            fc = p4.number_input("Fixed Carbon (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.fixed_carbon_wt_pct, placeholder="Missing")

            st.markdown("#### Ultimate Elemental Analysis (wt%, dry basis)")
            u1, u2, u3, u4 = st.columns(4)
            c_pct = u1.number_input("Carbon C (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.carbon_wt_pct, placeholder="Missing")
            h_pct = u2.number_input("Hydrogen H (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.hydrogen_wt_pct, placeholder="Missing")
            n_pct = u3.number_input("Nitrogen N (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.nitrogen_wt_pct, placeholder="Missing")
            o_pct = u4.number_input("Oxygen O (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.oxygen_wt_pct, placeholder="Missing")

            st.markdown("#### Biochemical Composition (wt%, where available)")
            bc1, bc2, bc3 = st.columns(3)
            starch = bc1.number_input("Starch (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.starch_wt_pct, placeholder="Missing")
            cellulose = bc2.number_input("Cellulose (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.cellulose_wt_pct, placeholder="Missing")
            hemicell = bc3.number_input("Hemicellulose (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.hemicellulose_wt_pct, placeholder="Missing")
            bc4, bc5, bc6 = st.columns(3)
            lignin = bc4.number_input("Lignin (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.lignin_wt_pct, placeholder="Missing")
            protein = bc5.number_input("Protein (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.protein_wt_pct, placeholder="Missing")
            lipid = bc6.number_input("Lipid (wt%)", min_value=-10.0, max_value=150.0, value=current_wi.lipid_wt_pct, placeholder="Missing")

            with st.expander("Optional Target Process Parameters (for Gated HTC ML Prediction)"):
                t1, t2, t3 = st.columns(3)
                t_c = t1.number_input("Target Temperature (degC)", min_value=0.0, max_value=1200.0, value=current_wi.target_temperature_c, placeholder="Optional")
                rt_m = t2.number_input("Target Residence Time (min)", min_value=0.0, max_value=5000.0, value=current_wi.target_residence_min, placeholder="Optional")
                bw_r = t3.number_input("Biomass-to-Water Ratio (0-1)", min_value=0.0, max_value=1.0, value=current_wi.target_biomass_to_water_ratio, placeholder="Optional")

            submitted = st.form_submit_button("Validate & Save Waste Profile", type="primary")
            if submitted:
                st.session_state["waste_input"] = WasteInput(
                    material_name=mat_name,
                    category=_normalize_category(mat_cat),
                    moisture_wt_pct=moisture,
                    ash_wt_pct=ash,
                    volatile_matter_wt_pct=vm,
                    fixed_carbon_wt_pct=fc,
                    carbon_wt_pct=c_pct,
                    hydrogen_wt_pct=h_pct,
                    nitrogen_wt_pct=n_pct,
                    oxygen_wt_pct=o_pct,
                    starch_wt_pct=starch,
                    cellulose_wt_pct=cellulose,
                    hemicellulose_wt_pct=hemicell,
                    lignin_wt_pct=lignin,
                    protein_wt_pct=protein,
                    lipid_wt_pct=lipid,
                    quantity_value=qty_val,
                    quantity_unit=qty_unit.strip() or None,
                    target_temperature_c=t_c,
                    target_residence_min=rt_m,
                    target_biomass_to_water_ratio=bw_r,
                )
                st.session_state["decision_report"] = None
                st.session_state["status_banner"] = "Waste input validated and stored in session."
                st.rerun()

    with tab_csv:
        st.caption("Upload a CSV containing `material_name` and any subset of property columns (`moisture_wt_pct`, `ash_wt_pct`, `carbon_wt_pct`, etc.).")
        uploaded_csv = st.file_uploader("Upload Waste Properties CSV", type=["csv"])
        if uploaded_csv is not None:
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(uploaded_csv.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    parsed_inputs, csv_audit = load_waste_inputs_from_csv(tmp_path)
                finally:
                    tmp_path.unlink(missing_ok=True)

                ac1, ac2, ac3, ac4 = st.columns(4)
                ac1.metric("Rows", csv_audit["row_count"])
                ac2.metric("Duplicate Rows", csv_audit["exact_duplicate_row_count"])
                ac3.metric("Whitespace Cells", csv_audit["whitespace_only_cell_count"])
                ac4.metric("Missingness", f"{csv_audit['overall_missing_pct']}%")
                if csv_audit["non_numeric_flags"]:
                    st.warning("Non-numeric/whitespace cells preserved as missing: " + "; ".join(csv_audit["non_numeric_flags"]))
                if parsed_inputs:
                    names = [f"{i + 1}. {wi.material_name}" for i, wi in enumerate(parsed_inputs)]
                    sel_idx = st.selectbox("Select CSV record to activate", range(len(names)), format_func=lambda i: names[i])
                    if st.button("Load Selected CSV Row", type="primary"):
                        st.session_state["waste_input"] = parsed_inputs[sel_idx]
                        st.session_state["decision_report"] = None
                        st.session_state["status_banner"] = f"Activated '{parsed_inputs[sel_idx].material_name}' from CSV."
                        st.rerun()
                else:
                    st.warning("No valid rows with non-empty `material_name` found in CSV.")
            except Exception as exc:
                st.error(f"CSV validation error: {exc}")

    st.divider()
    st.subheader("Validation & Characterisation Output")
    char = validate_and_characterise_waste(st.session_state["waste_input"])
    st.session_state["characterisation"] = char

    if char["is_valid"]:
        st.success("Input passed unit and range validation.")
    else:
        for err in char["validation_errors"]:
            st.error(err)
    for warn in char["validation_warnings"]:
        st.warning(warn)

    m1, m2, m3 = st.columns(3)
    m1.metric("Material", char["material_name"])
    m2.metric("Data Completeness", f"{char['completeness_fraction'] * 100:.1f}%")
    m3.metric("Missing Fields", len(char["missing_fields"]))

    badges_html = " ".join(f'<span class="badge-green">{c}</span>' for c in char["classifications"])
    st.markdown(f"**Property-Based Classifications:** {badges_html}", unsafe_allow_html=True)

    ca, cb = st.columns(2)
    with ca:
        st.markdown("#### Available Properties")
        if char["available_fields"]:
            avail_rows = []
            for k, v in char["available_fields"].items():
                if k == "quantity":
                    parts = str(v).split(" ", 1)
                    val_str = parts[0]
                    unit_str = parts[1] if len(parts) > 1 else ""
                else:
                    val_str = f"{float(v):g}" if isinstance(v, (int, float)) else str(v)
                    unit_str = _format_property_unit(k)
                avail_rows.append({"Property": k, "Value": val_str, "Unit": unit_str})
            avail_df = pd.DataFrame(avail_rows).astype(str)
            st.dataframe(avail_df, width="stretch", hide_index=True)
        else:
            st.info("No numeric properties provided yet.")
    with cb:
        st.markdown("#### Missing Properties (Retained as Missing)")
        if char["missing_fields"]:
            st.dataframe(pd.DataFrame({"Missing Field": [str(f) for f in char["missing_fields"]]}), width="stretch", hide_index=True)
        else:
            st.success("All tracked fields provided.")


# ==========================================================
# 9. PAGE 4 — EXPERIMENTAL ANALYSIS
# ==========================================================

elif selected_page == "Experimental Analysis":
    render_page_header(
        "📊 Experimental Data Analysis",
        "Stratified statistical summaries, provenance-annotated charts, and raw dataset exploration without pooling incompatible units.",
    )

    if isinstance(exp_summary, dict) and exp_summary.get("datasets"):
        datasets_dict = exp_summary["datasets"]
        ds_labels = {
            "ds1": "01 — Biomass Hydrothermal Conversion (CC-BY-4.0)",
            "ds2": "02 — Food Waste Hydrothermal Conversion (CC-BY-4.0)",
            "ds3": "03 — Food Waste Fermentation SBR (CC-BY-4.0)",
            "ds4": "04 — Food Waste Steam Gasification (CC BY NC 3.0)",
            "ds5": "05 — BIO4AFRICA Hydrochar Characterisation (CC-BY-4.0)",
        }
        chosen_ds = st.selectbox("Select analysed dataset", list(datasets_dict.keys()), format_func=lambda k: ds_labels.get(k, k))
        ds_data = datasets_dict[chosen_ds]
        ds_id = ds_data.get("dataset_id", "")

        prov = ds_data.get("provenance", {})
        with st.container(border=True):
            st.subheader(ds_labels.get(chosen_ds, ds_id))
            badges = []
            if ds_data.get("license"):
                badges.append(f'<span class="badge-purple">License: {ds_data["license"]}</span>')
            if isinstance(prov, dict) and prov.get("origin"):
                badges.append(f'<span class="badge-green">{prov["origin"]}</span>')
            if badges:
                st.markdown(" ".join(badges), unsafe_allow_html=True)
                st.markdown("")
            if isinstance(prov, dict):
                for pk, pv in prov.items():
                    if isinstance(pv, dict):
                        st.write(f"**{pk.replace('_', ' ').title()}:** " + ", ".join(f"{k}: {v}" for k, v in list(pv.items())[:8]))
                    else:
                        st.write(f"**{pk.replace('_', ' ').title()}:** {pv}")
            if ds_data.get("exclusion_rationale"):
                st.warning(ds_data["exclusion_rationale"])
            if ds_data.get("excluded_unresolved_yield_columns"):
                st.caption("Excluded unresolved yield columns: " + ", ".join(ds_data["excluded_unresolved_yield_columns"]))

        # Render descriptive & stratified stat tables present for the selected dataset
        for stat_key in [
            "htl_dry_descriptive_stats",
            "htc_dry_descriptive_stats",
            "htl_dry_biooil_by_family",
            "operational_audit_stats",
            "missingness_resume",
            "descriptive_stats",
            "kinetics_descriptive_stats",
            "experimental_hc_stats",
            "combined_main_stats",
            "combined_main_yield_by_raw_feedstock_type",
        ]:
            if ds_data.get(stat_key):
                val = ds_data[stat_key]
                st.markdown(f"**{stat_key.replace('_', ' ').title()}**")
                if isinstance(val, dict) and "groups" in val:
                    st.dataframe(pd.DataFrame(val["groups"]), width="stretch", hide_index=True)
                elif isinstance(val, list):
                    st.dataframe(pd.DataFrame(val), width="stretch", hide_index=True)
                elif isinstance(val, dict):
                    st.dataframe(pd.DataFrame([{"Metric": str(k), "Value": str(v)} for k, v in val.items()]), width="stretch", hide_index=True)

        if ds_data.get("gas_yield_by_temperature") and isinstance(ds_data["gas_yield_by_temperature"], dict):
            gy = ds_data["gas_yield_by_temperature"]
            if gy.get("groups"):
                st.markdown("**Gas Yield by Temperature (m3/kg biomass)**")
                st.dataframe(pd.DataFrame(gy["groups"]), width="stretch", hide_index=True)

        if ds_data.get("steady_state_outcome_gCOD_L"):
            st.markdown("**Steady-State Fermentation Outcomes (gCOD/L)**")
            st.dataframe(pd.DataFrame(ds_data["steady_state_outcome_gCOD_L"]), width="stretch", hide_index=True)

        if ds_data.get("flagged_anomalies"):
            st.warning(f"Preserved raw measurement anomalies ({len(ds_data['flagged_anomalies'])} runs)")
            st.dataframe(pd.DataFrame(ds_data["flagged_anomalies"]), width="stretch", hide_index=True)

        # Display generated PNG plots for this dataset
        if isinstance(plots_manifest, dict) and ds_id in plots_manifest:
            st.subheader("Generated Scientific Visualisations")
            plot_paths = [ROOT / p.replace("\\", "/") for p in plots_manifest[ds_id]]
            for idx in range(0, len(plot_paths), 2):
                cols = st.columns(2)
                for col, p_path in zip(cols, plot_paths[idx : idx + 2]):
                    if p_path.exists():
                        col.image(str(p_path), caption=p_path.name, width="stretch")
    else:
        st.warning("Experimental analysis summary JSON not found.")

    st.divider()
    with st.expander("Explore Raw Dataset Files & Worksheets"):
        if not dataset_files:
            st.warning("No readable dataset files were found.")
        else:
            dataset_names = [str(f.relative_to(DATASET_DIR)) for f in dataset_files]
            selected_name = st.selectbox("Select dataset file", dataset_names)
            selected_file = DATASET_DIR / selected_name
            try:
                if selected_file.suffix.lower() == ".csv":
                    df = pd.read_csv(selected_file, low_memory=False)
                else:
                    excel_file = pd.ExcelFile(selected_file)
                    sheet = st.selectbox("Select worksheet", excel_file.sheet_names)
                    df = pd.read_excel(selected_file, sheet_name=sheet)
                a, b = st.columns(2)
                a.metric("Rows", metric_number(len(df)))
                b.metric("Columns", metric_number(len(df.columns)))
                st.dataframe(df.head(500), width="stretch")
                st.download_button(
                    "Download Table Preview as CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{selected_file.stem}.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Dataset reading error: {exc}")


# ==========================================================
# 10. PAGE 5 — AI RESEARCH DISCOVERY AND EVIDENCE
# ==========================================================

elif selected_page == "AI Research Discovery and Evidence":
    render_page_header(
        "🧠 AI Research Discovery and Evidence",
        "Live OpenAlex/Crossref discovery, local TF-IDF RAG evidence Q&A, and pre-extracted material evidence. Works offline without Gemini.",
    )

    tab_disc, tab_rag, tab_ext = st.tabs(["Scholarly Discovery", "Local RAG Q&A", "Pre-Extracted Material Evidence"])

    with tab_disc:
        d1, d2 = st.columns([3, 1])
        search_mat = d1.text_input("Waste material to search", value=st.session_state["waste_input"].material_name)
        max_res = d2.slider("Max results per API", min_value=3, max_value=20, value=10)

        if st.button("Discover Literature (OpenAlex + Crossref)", type="primary"):
            if not search_mat.strip():
                st.session_state["live_discovery_records"] = []
                st.session_state["live_discovery_material"] = ""
                st.session_state["live_discovery_diagnostics"] = {
                    "material": "",
                    "query_valid": False,
                    "query_validation_reason": "Please enter a valid waste material name to search.",
                    "retrieved_count": 0,
                    "validated_relevant_count": 0,
                    "excluded_count": 0,
                    "relevant_records": [],
                    "excluded_records": [],
                    "source_errors": [],
                    "message": NO_RELEVANT_EVIDENCE_MESSAGE,
                }
                st.session_state["decision_report"] = None
                st.warning("Please enter a valid waste material name to search.")
            else:
                try:
                    diag = discover_research_with_diagnostics(search_mat.strip(), max_results=max_res, save_outputs=False)
                    found = diag["relevant_records"]
                    st.session_state["live_discovery_records"] = found
                    st.session_state["live_discovery_material"] = diag["material"]
                    st.session_state["live_discovery_diagnostics"] = diag
                    st.session_state["decision_report"] = None
                    if found:
                        st.success(
                            f"Retrieved {diag['retrieved_count']} unique record(s); "
                            f"validated {len(found)} material-relevant record(s) for '{diag['material']}' "
                            f"({diag['excluded_count']} excluded as irrelevant)."
                        )
                    else:
                        st.warning(NO_RELEVANT_EVIDENCE_MESSAGE)
                except Exception as exc:
                    st.warning(f"Discovery failed gracefully: {exc}")

        live_recs = st.session_state.get("live_discovery_records", [])
        live_diag = st.session_state.get("live_discovery_diagnostics")
        if live_diag is not None:
            st.subheader(f"Live Discovery Results: {st.session_state.get('live_discovery_material', '') or 'Invalid Query'}")
            abs_cnt = sum(1 for r in live_recs if str(r.get("abstract") or "").strip())
            meta_cnt = len(live_recs) - abs_cnt
            rc1, rc2, rc3, rc4, rc5 = st.columns(5)
            rc1.metric("Total Retrieved", int(live_diag.get("retrieved_count", 0)))
            rc2.metric("Validated Relevant", len(live_recs))
            rc3.metric("Excluded (Irrelevant)", int(live_diag.get("excluded_count", 0)))
            rc4.metric("Abstract-Only", abs_cnt)
            rc5.metric("Metadata-Only", meta_cnt)

            if not live_diag.get("query_valid", True) and live_diag.get("query_validation_reason"):
                st.info(f"Input validation: {live_diag['query_validation_reason']}")
            if live_diag.get("source_errors"):
                st.caption("Source warnings: " + "; ".join(live_diag["source_errors"]))

            if live_recs:
                live_df = pd.DataFrame(live_recs)
                if "relevant_pathways" in live_df.columns:
                    live_df["relevant_pathways"] = live_df["relevant_pathways"].apply(
                        lambda p: ", ".join(p) if isinstance(p, list) and p else "General valorization only"
                    )
                cols_show = [c for c in ["title", "year", "source", "doi", "evidence_level", "full_text_status", "relevant_pathways", "relevance_score"] if c in live_df.columns]
                st.dataframe(live_df[cols_show], width="stretch", hide_index=True)

                for rec in live_recs:
                    ev_lvl = str(rec.get("evidence_level") or "Evidence level unverified")
                    ft_stat = str(rec.get("full_text_status") or "Full text not established")
                    doi_val = str(rec.get("doi") or "").strip()
                    doi_link = f"https://doi.org/{doi_val}" if doi_val and not doi_val.startswith("http") else doi_val
                    badge_cls = "badge-amber" if "abstract" in ev_lvl.lower() or "metadata" in ev_lvl.lower() else "badge-green"
                    pathways_list = rec.get("relevant_pathways") or []
                    pathway_badge = (
                        f"Pathways: {', '.join(pathways_list)}"
                        if pathways_list
                        else "General valorization / compound recovery only"
                    )
                    with st.expander(f"{rec.get('title')} ({rec.get('year') or 'n.d.'}) — {ev_lvl}"):
                        st.markdown(
                            f'<span class="{badge_cls}">{ev_lvl}</span> '
                            f'<span class="badge-purple">{ft_stat}</span> '
                            f'<span class="badge-green">{pathway_badge}</span>',
                            unsafe_allow_html=True,
                        )
                        if doi_link:
                            st.markdown(f"**DOI / Link:** [{doi_val}]({doi_link}) | **Authors:** {rec.get('authors') or 'Unavailable'}")
                        else:
                            st.write(f"**DOI:** Unavailable | **Authors:** {rec.get('authors') or 'Unavailable'}")
                        if rec.get("matched_domain_terms"):
                            st.caption("Matched valorization context: " + ", ".join(rec["matched_domain_terms"][:8]))
                        st.write(rec.get("abstract") or "Metadata-only record (no abstract returned).")
            else:
                st.info(
                    f"{NO_RELEVANT_EVIDENCE_MESSAGE} "
                    "Retrieved records without material-specific waste-valorization evidence are excluded from RAG and decision support."
                )

            if live_diag.get("excluded_records"):
                with st.expander(f"Excluded Retrieved Records ({len(live_diag['excluded_records'])}) — Unverified Search Leads (Not Used as Evidence)"):
                    st.dataframe(pd.DataFrame(live_diag["excluded_records"]), width="stretch", hide_index=True)
        elif live_recs:
            st.subheader(f"Live Discovery Results: {st.session_state.get('live_discovery_material', '')}")
            abs_cnt = sum(1 for r in live_recs if str(r.get("abstract") or "").strip())
            meta_cnt = len(live_recs) - abs_cnt
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Validated Relevant", len(live_recs))
            rc2.metric("Abstract-Only Records", abs_cnt)
            rc3.metric("Metadata-Only Records", meta_cnt)
            live_df = pd.DataFrame(live_recs)
            cols_show = [c for c in ["title", "year", "source", "doi", "evidence_level", "full_text_status", "relevance_score"] if c in live_df.columns]
            st.dataframe(live_df[cols_show], width="stretch", hide_index=True)
        elif not discovery_csv_df.empty:
            st.subheader("Previously Saved Discovery Report")
            st.dataframe(discovery_csv_df, width="stretch", hide_index=True)
            st.download_button(
                "Download Discovery CSV",
                data=discovery_csv_df.to_csv(index=False).encode("utf-8"),
                file_name="research_discovery_results.csv",
                mime="text/csv",
            )
        else:
            st.info("No saved discovery records found. Click 'Discover Literature' above to query OpenAlex and Crossref.")

        with st.expander(f"Local Literature Corpus ({len(literature_files)} files)"):
            for lf in literature_files:
                st.write(f"📄 {lf.name}")

    with tab_rag:
        session_index = _build_session_rag_index(base_rag_index, st.session_state.get("live_discovery_records", []))
        st.caption(f"Indexed corpus: {len(session_index.documents)} document(s), {len(session_index.chunks)} research chunk(s). Abstract-only and full-text statuses remain strictly labeled.")

        q1, q2 = st.columns([3, 1.5])
        rag_query = q1.text_input(
            "Ask a research evidence question",
            value=f"{st.session_state['waste_input'].material_name} conversion yield composition",
        )
        theme_opts = ["None"] + list(RESEARCH_THEMES.keys())
        chosen_theme = q2.selectbox("Research theme boost", theme_opts)
        use_gemini = st.checkbox(
            "Use Gemini grounded synthesis if GEMINI_API_KEY is set",
            value=gemini_configured,
            disabled=not gemini_configured,
        )

        if st.button("Query Evidence Index", type="primary"):
            rag_res = query_research_evidence(
                index=session_index,
                query=rag_query,
                top_k=5,
                min_score=0.05,
                theme_key=None if chosen_theme == "None" else chosen_theme,
                use_gemini=use_gemini,
            )
            interp = rag_res.interpretation
            st.markdown(
                f'<span class="badge-purple">Mode: {interp.mode}</span> '
                f'<span class="badge-green">Provenance: {interp.provenance_tag}</span>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            if interp.mode == "insufficient_evidence":
                st.warning(interp.summary)
            else:
                with st.container(border=True):
                    st.markdown(interp.summary)
                    st.caption(interp.uncertainty_disclaimer)

            if interp.source_references:
                st.markdown("**Source References**")
                st.dataframe(pd.DataFrame(interp.source_references).fillna("Unavailable"), width="stretch", hide_index=True)

            for i, item in enumerate(rag_res.evidence_items, start=1):
                with st.expander(f"Passage {i}: {item.document_title or item.source_document} [{item.evidence_level}]"):
                    doi_str = str(item.doi or "").strip()
                    if doi_str:
                        doi_href = doi_str if doi_str.startswith("http") else f"https://doi.org/{doi_str}"
                        st.markdown(f"**DOI:** [{doi_str}]({doi_href}) | **Relevance Score:** {item.relevance_score}")
                    else:
                        st.write(f"**DOI:** Unavailable | **Relevance Score:** {item.relevance_score}")
                    st.write(item.supporting_passage)
                    st.caption(item.limitations_or_uncertainty)

    with tab_ext:
        if not isinstance(evidence_report, dict) or not evidence_report.get("results"):
            st.warning("Material evidence extraction report is unavailable.")
        else:
            results_list = evidence_report["results"]
            mat_names = [r.get("material", "") for r in results_list]
            default_idx = mat_names.index(active_wi.material_name) if active_wi.material_name in mat_names else 0
            sel_mat = st.selectbox("Select catalogue material", mat_names, index=default_idx)
            sel_res = next((r for r in results_list if r.get("material") == sel_mat), None)
            if sel_res:
                st.markdown(
                    f'<span class="badge-purple">{sel_res.get("overall_evidence_status")}</span> '
                    f'<span class="badge-green">Extracted Items: {sel_res.get("total_evidence_items", 0)}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown("")
                for dim in sel_res.get("research_dimensions", []):
                    with st.expander(f"{dim.get('dimension')} ({dim.get('evidence_count', 0)} item(s))"):
                        st.caption(dim.get("evidence_status", ""))
                        for ev in dim.get("evidence", []):
                            st.markdown(f"**{ev.get('document_title') or ev.get('source_document')}** — `{ev.get('evidence_level')}`")
                            st.write(ev.get("finding", ""))
                            st.caption(f"DOI: {ev.get('doi') or 'Unavailable'} | Score: {ev.get('relevance_score')}")


# ==========================================================
# 11. PAGE 6 — MULTI-PATHWAY DECISION SUPPORT
# ==========================================================

elif selected_page == "Multi-Pathway Decision Support":
    render_page_header(
        "🧭 Multi-Pathway Valorization Decision Support",
        "Evidence-grounded 10-pathway eligibility, transparent weighted ranking, stratified dataset yields, gated HTC ML, and traceable exports.",
    )

    wi: WasteInput = st.session_state["waste_input"]
    with st.container(border=True):
        st.markdown(f"**Active Waste Material:** `{wi.material_name}` ({wi.category or 'Unspecified'})")
        with st.expander("Configure Scoring Weights (Normalized Automatically)"):
            wc1, wc2, wc3 = st.columns(3)
            w_fc = wc1.slider("Feedstock Compatibility", 0.0, 1.0, float(DEFAULT_SCORING_WEIGHTS["feedstock_compatibility"]), 0.05)
            w_ev = wc2.slider("Experimental Evidence Strength", 0.0, 1.0, float(DEFAULT_SCORING_WEIGHTS["experimental_evidence_strength"]), 0.05)
            w_pf = wc3.slider("Conversion Performance", 0.0, 1.0, float(DEFAULT_SCORING_WEIGHTS["reported_conversion_performance"]), 0.05)
            wc4, wc5, wc6 = st.columns(3)
            w_pc = wc4.slider("Process Compatibility", 0.0, 1.0, float(DEFAULT_SCORING_WEIGHTS["process_condition_compatibility"]), 0.05)
            w_env = wc5.slider("Environmental Info Availability", 0.0, 1.0, float(DEFAULT_SCORING_WEIGHTS["environmental_info_availability"]), 0.025)
            w_econ = wc6.slider("Economic Info Availability", 0.0, 1.0, float(DEFAULT_SCORING_WEIGHTS["economic_info_availability"]), 0.025)
            custom_weights = {
                "feedstock_compatibility": w_fc,
                "experimental_evidence_strength": w_ev,
                "reported_conversion_performance": w_pf,
                "process_condition_compatibility": w_pc,
                "environmental_info_availability": w_env,
                "economic_info_availability": w_econ,
            }

        run_ds = st.button("Run Multi-Pathway Decision-Support Evaluation", type="primary")

    weights_zero_fallback = sum(custom_weights.values()) <= 0
    if run_ds and weights_zero_fallback:
        st.warning("All scoring weights were set to 0. Reverted safely to default scoring weights.")

    if run_ds or st.session_state["decision_report"] is None:
        session_idx = _build_session_rag_index(base_rag_index, st.session_state.get("live_discovery_records", []))
        st.session_state["decision_report"] = evaluate_waste_valorisation(
            waste_input=wi,
            scoring_weights=DEFAULT_SCORING_WEIGHTS if weights_zero_fallback else custom_weights,
            rag_index=session_idx,
        )

    rep = st.session_state["decision_report"]
    if rep:
        char = rep["waste_characterisation"]
        comp = rep["ranked_comparison"]
        ml = rep["ml_assessment"]
        nano_sum = rep["nanotechnology_summary"]

        # Summary KPIs
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Eligible / Conditional Pathways", len(rep["eligible_pathways"]))
        k2.metric("Uncertain / Not Recommended", len(rep["excluded_or_uncertain_pathways"]))
        k3.metric("Top Ranked (Current Weights)", comp["weight_sensitivity"]["top_ranked_primary"])
        k4.metric("Input Completeness", f"{char['completeness_fraction'] * 100:.0f}%")

        cls_badges = " ".join(f'<span class="badge-green">{c}</span>' for c in char["classifications"])
        st.markdown(f"**Feedstock Classifications:** {cls_badges}", unsafe_allow_html=True)
        st.markdown("")
        for w in rep["missing_data_warnings"]:
            st.warning(w)

        # Pathway family eligibility strip
        fam_cols = st.columns(3)
        for col, fam_name in zip(fam_cols, ["Biological", "Thermochemical", "Nano-enabled"]):
            fam_rows = [r for r in comp["comparison_table"] if r["Pathway family"] == fam_name]
            elig_cnt = sum(1 for r in fam_rows if r["Eligibility status"].startswith(("Eligible", "Conditionally eligible")))
            with col:
                st.markdown(
                    f"""
                    <div class="card-panel" style="padding:12px 14px;">
                        <span class="badge-purple">{fam_name.upper()}</span>
                        <div style="margin-top:6px;font-weight:600;color:#FFFFFF;">{elig_cnt}/{len(fam_rows)} Eligible or Conditional</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Charts & Ranking
        st.subheader("Transparent Weighted Ranking")
        st.info(f"**Weight Sensitivity:** {comp['weight_sensitivity']['rank_stability']}")

        score_rows = []
        for row in comp["comparison_table"]:
            det = comp["detailed_scores"][row["Pathway"]]
            score_rows.append({
                "Rank": row["Rank"],
                "Pathway": row["Pathway"],
                "Weighted Score": det["total_weighted_score"],
                "Available-Evidence Normalized": det["available_evidence_normalized_score"],
                "Coverage (%)": round(det["evaluated_weight_fraction"] * 100, 1),
            })
        score_df = pd.DataFrame(score_rows)
        st.bar_chart(score_df.set_index("Pathway")[["Weighted Score", "Available-Evidence Normalized"]])

        # Side-by-side Comparison of All 10 Pathways
        st.subheader("Side-by-Side Comparison of All 10 Valorization Pathways")
        comp_df = pd.DataFrame(comp["comparison_table"])
        st.dataframe(comp_df, width="stretch", hide_index=True)

        t_elig, t_ml, t_nano, t_refs = st.tabs([
            "Eligibility & Score Explanations",
            "Gated HTC ML Prediction",
            "Nanotechnology Evidence",
            "Citations, DOIs & Limitations",
        ])

        with t_elig:
            ec1, ec2 = st.columns(2)
            with ec1:
                st.markdown("#### Eligible & Conditionally Eligible Pathways")
                for ep in rep["eligible_pathways"]:
                    badge = "badge-green" if ep["eligibility_status"].startswith("Eligible") else "badge-purple"
                    st.markdown(f'<span class="{badge}">{ep["family"]}</span> **{ep["pathway"]}** — *{ep["eligibility_status"]}*', unsafe_allow_html=True)
                    st.caption("; ".join(ep["conditions"]))
            with ec2:
                st.markdown("#### Uncertain or Not Recommended Pathways")
                if rep["excluded_or_uncertain_pathways"]:
                    for up in rep["excluded_or_uncertain_pathways"]:
                        badge = "badge-red" if "Not recommended" in up["eligibility_status"] else "badge-amber"
                        st.markdown(f'<span class="{badge}">{up["family"]}</span> **{up["pathway"]}** — *{up["eligibility_status"]}*', unsafe_allow_html=True)
                        st.caption("; ".join(up["reason"]))
                else:
                    st.caption("None — all 10 pathways are eligible or conditionally eligible.")

            with st.expander("Inspect Per-Pathway Dimension Scores (Missing Dimensions Preserved as Unavailable)"):
                for row in comp["comparison_table"]:
                    p_name = row["Pathway"]
                    det = comp["detailed_scores"][p_name]
                    st.markdown(
                        f"**Rank {row['Rank']}: {p_name}** — "
                        f"Weighted Total=`{det['total_weighted_score']}`, "
                        f"Available-Only Normalized=`{det['available_evidence_normalized_score']}`, "
                        f"Missing=`{', '.join(det['missing_dimensions']) or 'None'}`"
                    )
                    dim_rows = [
                        {
                            "Dimension": dk,
                            "Score": f"{dv['score']:.1f}" if dv["available"] and dv["score"] is not None else "Unavailable (not scored)",
                            "Weight": f"{dv['weight']:.3f}",
                            "Contribution": f"{dv['weighted_contribution']:.2f}",
                            "Explanation": dv["explanation"],
                        }
                        for dk, dv in det["dimensions"].items()
                    ]
                    st.dataframe(pd.DataFrame(dim_rows), width="stretch", hide_index=True)

        with t_ml:
            st.markdown(
                f'<span class="badge-purple">Provenance: {ml["provenance_tag"]}</span> '
                f'<span class="badge-amber">{ml["status"]}</span>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            if ml.get("applicable"):
                st.metric("Preliminary Predicted Hydrochar Yield (HTC Only — NOT Experimental)", f"{ml['predicted_yield_pct']} {ml['target_unit']}")
                for w in ml["warnings"]:
                    st.warning(w)
            else:
                st.info(ml["status"])
                for w in ml.get("warnings", []):
                    st.caption(w)

        with t_nano:
            nc1, nc2, nc3, nc4 = st.columns(4)
            nc1.metric("1. Dataset Catalysts", len(nano_sum["dataset_catalysts"]))
            nc2.metric("2. Verified Literature", len(nano_sum["verified_literature"]))
            nc3.metric("3. Abstract-Only Leads", len(nano_sum["abstract_leads"]))
            nc4.metric("4. Unverified Concept Tier", "Always separated")

            if nano_sum["dataset_catalysts"]:
                st.markdown("##### Tier 1 — Dataset Catalyst / Support Records")
                st.dataframe(pd.DataFrame(nano_sum["dataset_catalysts"]), width="stretch", hide_index=True)
            if nano_sum["verified_literature"]:
                st.markdown("##### Tier 2 — Manually Verified Research-Paper Evidence")
                st.dataframe(pd.DataFrame(nano_sum["verified_literature"]), width="stretch", hide_index=True)
            else:
                st.caption("Tier 2: No manually verified peer-reviewed nanotechnology entries matched this material.")
            if nano_sum["abstract_leads"]:
                st.markdown("##### Tier 3 — Abstract-Only Research Leads (Full-Text Verification Pending)")
                leads_df = pd.DataFrame(nano_sum["abstract_leads"])
                lead_cols = [c for c in ["source_title", "material_or_nanomaterial", "doi_or_url", "evidence_level"] if c in leads_df.columns]
                st.dataframe(leads_df[lead_cols], width="stretch", hide_index=True)
            st.info("Tier 4 (Unverified conceptual opportunities) is never promoted as validated performance; dosage, recovery, and toxicity require experimental proof.")

        with t_refs:
            st.markdown("#### Supporting Sources, DOIs & Licenses")
            if rep["source_references"]:
                refs_df = pd.DataFrame(rep["source_references"]).fillna("Not specified")
                st.dataframe(refs_df, width="stretch", hide_index=True)
            else:
                st.info("No matching source references found in current corpus.")
            st.markdown("#### Assumptions & Scientific Limitations")
            for lim in rep["assumptions_and_limitations"]:
                st.write(f"• {lim}")

        # Traceable Exports
        st.divider()
        st.subheader("Downloadable Traceable Reports")
        ex1, ex2, ex3, ex4 = st.columns(4)
        ex1.download_button(
            "Pathway Comparison CSV",
            data=build_pathway_comparison_export_csv(rep),
            file_name="pathway_comparison_report.csv",
            mime="text/csv",
        )
        ex2.download_button(
            "Waste Characterisation MD",
            data=build_characterisation_export_md(rep),
            file_name="waste_characterisation_report.md",
            mime="text/markdown",
        )
        ex3.download_button(
            "Evidence & Citations CSV",
            data=build_evidence_citation_export_csv(rep),
            file_name="evidence_citation_report.csv",
            mime="text/csv",
        )
        ex4.download_button(
            "Decision-Support Summary MD",
            data=build_decision_summary_md(rep),
            file_name="decision_support_summary.md",
            mime="text/markdown",
        )


# ==========================================================
# 12. PAGE 7 — ML PREDICTION
# ==========================================================

elif selected_page == "ML Prediction":
    render_page_header(
        "🤖 Machine Learning Analysis & Gated HTC Predictor",
        "Preliminary hydrochar yield prediction using the BIO4AFRICA HTC dataset. Predictions are strictly gated and are NOT experimental measurements.",
    )

    if isinstance(ml_report, dict):
        audit = ml_report.get("data_audit", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected Model", str(ml_report.get("selected_model", "N/A")))
        c2.metric("Usable Rows", metric_number(audit.get("usable_rows")))
        c3.metric("Feedstock Groups", metric_number(audit.get("feedstock_groups")))
        c4.metric("Group Overlap", metric_number(ml_report.get("group_overlap", 0)))
        st.info(ml_report.get("warning", "Single group holdout evaluation; preliminary results only."))
    else:
        st.warning("ML evaluation report is unavailable.")

    if not ml_comparison.empty:
        st.subheader("Model Comparison")
        st.dataframe(ml_comparison, width="stretch", hide_index=True)
        num_cols = ml_comparison.select_dtypes(include="number").columns.tolist()
        if num_cols:
            metric_choice = st.selectbox("Select evaluation metric", num_cols)
            st.bar_chart(ml_comparison.set_index(ml_comparison.columns[0])[metric_choice])

    if not ml_predictions.empty:
        with st.expander("Inspect Holdout Test Predictions"):
            st.dataframe(ml_predictions, width="stretch", hide_index=True)
            st.download_button(
                "Download Test Predictions CSV",
                data=ml_predictions.to_csv(index=False).encode("utf-8"),
                file_name="ml_test_predictions.csv",
                mime="text/csv",
            )

    st.divider()
    st.subheader("Interactive Gated HTC Yield Predictor")
    st.caption("All 10 BIO4AFRICA numeric input features must be valid and explicitly provided; invalid or incomplete inputs are blocked without imputation.")

    wi_ml = st.session_state["waste_input"]
    ml_cat_options = [
        "Food waste",
        "Agricultural residue",
        "Lignocellulosic biomass",
        "Herbaceous biomass",
        "Forestry biomass",
        "Algae biomass",
        "Animal manure",
        "Dairy manure",
        "Mushroom compost",
        "Sewage sludge",
        "organic municipal solid waste",
        "Unspecified",
    ]
    default_ml_cat = wi_ml.category if wi_ml.category in ml_cat_options else "Unspecified"

    with st.form("htc_ml_form"):
        m1, m2, m3 = st.columns(3)
        ml_name = m1.text_input("Feedstock Name *", value=wi_ml.material_name)
        ml_cat = m2.selectbox("Feedstock Category", ml_cat_options, index=ml_cat_options.index(default_ml_cat))
        ml_bw = m3.number_input("Biomass-to-Water Ratio (BW, 0.01-1.0)", min_value=0.0, max_value=1.0, value=wi_ml.target_biomass_to_water_ratio, placeholder="Required")

        r1, r2, r3, r4, r5 = st.columns(5)
        ml_c = r1.number_input("C_B (wt%)", value=wi_ml.carbon_wt_pct, placeholder="Required")
        ml_h = r2.number_input("H_B (wt%)", value=wi_ml.hydrogen_wt_pct, placeholder="Required")
        ml_n = r3.number_input("N_B (wt%)", value=wi_ml.nitrogen_wt_pct, placeholder="Required")
        ml_o = r4.number_input("O_B (wt%)", value=wi_ml.oxygen_wt_pct, placeholder="Required")
        ml_ash = r5.number_input("Ash_B (wt%)", value=wi_ml.ash_wt_pct, placeholder="Required")

        r6, r7, r8, r9 = st.columns(4)
        ml_vm = r6.number_input("VM_B (wt%)", value=wi_ml.volatile_matter_wt_pct, placeholder="Required")
        ml_fc = r7.number_input("FC_B (wt%)", value=wi_ml.fixed_carbon_wt_pct, placeholder="Required")
        ml_t = r8.number_input("Temperature T (degC)", value=wi_ml.target_temperature_c, placeholder="Required")
        ml_rt = r9.number_input("Residence Time RT (min)", value=wi_ml.target_residence_min, placeholder="Required")

        predict_btn = st.form_submit_button("Run Gated HTC Prediction", type="primary")

    if predict_btn:
        probe_wi = WasteInput(
            material_name=ml_name,
            category=_normalize_category(ml_cat),
            carbon_wt_pct=ml_c,
            hydrogen_wt_pct=ml_h,
            nitrogen_wt_pct=ml_n,
            oxygen_wt_pct=ml_o,
            ash_wt_pct=ml_ash,
            volatile_matter_wt_pct=ml_vm,
            fixed_carbon_wt_pct=ml_fc,
            target_biomass_to_water_ratio=ml_bw,
            target_temperature_c=ml_t,
            target_residence_min=ml_rt,
        )
        probe_char = validate_and_characterise_waste(probe_wi)
        if not probe_char["is_valid"]:
            st.error("Prediction blocked: invalid feedstock or process inputs.")
            for err in probe_char["validation_errors"]:
                st.error(err)
        else:
            for warn in probe_char["validation_warnings"]:
                st.warning(warn)
            ml_out = _predict_htc_ml_gated(probe_wi, probe_char)
            if ml_out["applicable"]:
                with st.container(border=True):
                    st.markdown(
                        f'<span class="badge-purple">Provenance: {ml_out["provenance_tag"]}</span> '
                        f'<span class="badge-amber">{ml_out["status"]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("")
                    st.metric("Predicted Hydrochar Yield (ML Estimate — Not Experimental)", f"{ml_out['predicted_yield_pct']} wt%")
                    for w in ml_out["warnings"]:
                        st.warning(w)
                    st.caption("Model scope limitation: trained only on BIO4AFRICA HTC records (Extra Trees, holdout R2=0.239, MAE=9.88 wt%); cannot be extrapolated to HTL, fermentation, or gasification.")
            else:
                st.error(ml_out["status"])
                for w in ml_out["warnings"]:
                    st.caption(w)


# ==========================================================
# 13. PAGE 8 — NANOTECHNOLOGY ASSESSMENT
# ==========================================================

elif selected_page == "Nanotechnology Assessment":
    render_page_header(
        "⚛️ Nanotechnology Assessment",
        "Four-tier evidence separation: Dataset Catalyst Records, Verified Literature, Abstract-Only Leads, and Unverified Opportunities.",
    )

    nano_data = load_cached_nano_assessment()
    tiers = nano_data.get("evidence_tiers", {})

    t1 = tiers.get("1_dataset_experimental_records", {})
    t2 = tiers.get("2_research_paper_supported_evidence", {})
    t3 = tiers.get("3_abstract_only_research_leads", {})
    t4 = tiers.get("4_unverified_opportunities", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("1. Dataset Catalyst Records", t1.get("record_count", 0))
    c2.metric("2. Verified Paper Evidence", t2.get("record_count", 0))
    c3.metric("3. Abstract-Only Leads", t3.get("record_count", 0))
    c4.metric("4. Unverified Opportunities", t4.get("record_count", 0))

    cat_assess = nano_data.get("catalogue_material_assessment", {})
    if cat_assess.get("catalogue_available"):
        cov_df = pd.DataFrame([
            {
                "Evidence Tier": "Dataset Records",
                "Materials": int(cat_assess.get("materials_with_dataset_records", 0)),
            },
            {
                "Evidence Tier": "Verified Literature",
                "Materials": int(cat_assess.get("materials_with_verified_literature", 0)),
            },
            {
                "Evidence Tier": "Abstract-Only Leads",
                "Materials": int(cat_assess.get("materials_with_abstract_leads_only", 0)),
            },
            {
                "Evidence Tier": "No Match Yet",
                "Materials": int(cat_assess.get("materials_without_matching_evidence", 0)),
            },
        ])
        st.markdown("##### 27-Material Nanotechnology Evidence Coverage")
        st.bar_chart(cov_df.set_index("Evidence Tier")["Materials"])

    tab_t1, tab_t2, tab_t3, tab_t4, tab_cat = st.tabs([
        "1. Dataset Catalysts",
        "2. Verified Literature",
        "3. Abstract-Only Leads",
        "4. Unverified Opportunities",
        "27-Material Coverage",
    ])

    with tab_t1:
        st.markdown('<span class="badge-green">TIER 1 — DATASET RECORDS (NANOSCALE VERIFICATION REQUIRED)</span>', unsafe_allow_html=True)
        st.caption(t1.get("description", ""))
        recs1 = t1.get("records", [])
        if recs1:
            st.dataframe(pd.DataFrame(recs1), width="stretch", hide_index=True)
        else:
            st.info("No dataset catalyst records found.")

    with tab_t2:
        st.markdown('<span class="badge-purple">TIER 2 — MANUALLY VERIFIED PEER-REVIEWED EVIDENCE</span>', unsafe_allow_html=True)
        st.caption(t2.get("description", ""))
        recs2 = t2.get("records", [])
        if recs2:
            st.dataframe(pd.DataFrame(recs2), width="stretch", hide_index=True)
        else:
            st.info("No manually verified peer-reviewed nanotechnology records entered yet in `data/literature/nanotechnology_evidence.csv`.")

    with tab_t3:
        st.markdown('<span class="badge-amber">TIER 3 — ABSTRACT-ONLY RESEARCH LEADS</span>', unsafe_allow_html=True)
        st.caption(t3.get("description", ""))
        recs3 = t3.get("records", [])
        if recs3:
            st.dataframe(pd.DataFrame(recs3), width="stretch", hide_index=True)
        else:
            st.info("No abstract-only nanotechnology leads found.")

    with tab_t4:
        st.markdown('<span class="badge-red">TIER 4 — UNVERIFIED CONCEPTUAL OPPORTUNITIES</span>', unsafe_allow_html=True)
        st.caption(t4.get("description", ""))
        st.dataframe(pd.DataFrame(t4.get("records", [])), width="stretch", hide_index=True)

    with tab_cat:
        mat_list = cat_assess.get("material_assessments", [])
        if mat_list:
            flat_cat = [
                {
                    "Material": m["material"],
                    "Category": m["category"],
                    "Evidence Status": m["evidence_status"],
                    "Dataset Catalysts": ", ".join(m["dataset_catalysts"]) or "None",
                    "Dataset Records": m["dataset_record_count"],
                    "Verified Lit": m["verified_literature_count"],
                    "Abstract Leads": m["abstract_lead_count"],
                    "Limitation": m["limitation_note"],
                }
                for m in mat_list
            ]
            st.dataframe(pd.DataFrame(flat_cat), width="stretch", hide_index=True)

    st.warning("Research leads and dataset catalyst records are not automatically validated nanoscale claims; dosage, recovery, and safety require primary-source verification.")


# ==========================================================
# 14. PAGE 9 — DATASET VALIDATION
# ==========================================================

elif selected_page == "Dataset Validation":
    render_page_header(
        "🔍 Dataset Validation",
        "Read-only data quality audit across all five datasets: missingness, whitespace cells, duplicates, licenses, and ML-readiness flags.",
    )

    if isinstance(validation_report, dict) and validation_report.get("datasets"):
        ds_list = validation_report["datasets"]
        all_tables = [
            {
                "Dataset": ds.get("dataset_id", ""),
                "Table": t.get("relative_path", ""),
                "Missing %": float(t.get("overall_missing_pct", 0.0) or 0.0),
                "Duplicate Rows": int(t.get("exact_duplicate_row_count", 0) or 0),
                "Whitespace Cells": int(t.get("whitespace_only_cell_count", 0) or 0),
            }
            for ds in ds_list
            for t in ds.get("tables", [])
        ]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Validated Datasets", validation_report.get("dataset_count", len(ds_list)))
        k2.metric("Tables Audited", len(all_tables))
        k3.metric("Total Duplicate Rows", sum(r["Duplicate Rows"] for r in all_tables))
        k4.metric("Total Whitespace Cells", sum(r["Whitespace Cells"] for r in all_tables))

        if all_tables:
            st.subheader("Missingness Across Audited Tables (%)")
            miss_chart_df = pd.DataFrame(all_tables)
            miss_chart_df["Label"] = miss_chart_df["Dataset"].astype(str) + " / " + miss_chart_df["Table"].astype(str).apply(lambda p: Path(p).name)
            st.bar_chart(miss_chart_df.set_index("Label")["Missing %"])

        for ds in ds_list:
            with st.expander(f"{ds.get('dataset_name')} (`{ds.get('dataset_id')}`) — {ds.get('verification_status')}"):
                ml_badge = '<span class="badge-green">ML-Ready: True</span>' if ds.get("ml_ready") else '<span class="badge-amber">ML-Ready (as-is): False</span>'
                st.markdown(
                    f'<span class="badge-purple">License: {ds.get("license")}</span> {ml_badge} '
                    f'<span class="badge-purple">Tabular Files: {len(ds.get("discovered_tabular_files", []))}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown("")
                st.write(f"**Provenance:** {ds.get('provenance_summary')}")
                if ds.get("ml_readiness_reasons"):
                    st.info("; ".join(ds["ml_readiness_reasons"]))
                if ds.get("dataset_specific_flags"):
                    st.markdown("**Dataset-Specific Flags**")
                    for flag in ds["dataset_specific_flags"]:
                        st.write(f"- {flag}")
                if ds.get("unresolved_limitations"):
                    st.markdown("**Unresolved Limitations**")
                    for lim in ds["unresolved_limitations"]:
                        st.write(f"- {lim}")
                tables = ds.get("tables", [])
                if tables:
                    t_df = pd.DataFrame([
                        {
                            "Table / File": t["relative_path"],
                            "Sheet": t["sheet_name"] or "-",
                            "Rows": t["row_count"],
                            "Cols": t["column_count"],
                            "Missing %": t["overall_missing_pct"],
                            "Duplicate Rows": t["exact_duplicate_row_count"],
                            "Whitespace Cells": t["whitespace_only_cell_count"],
                        }
                        for t in tables
                    ])
                    st.dataframe(t_df, width="stretch", hide_index=True)

        st.download_button(
            "Download Validation Report JSON",
            data=json.dumps(validation_report, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="dataset_validation_report.json",
            mime="application/json",
        )
    elif VALIDATION_SUMMARY_FILE.exists():
        st.markdown(VALIDATION_SUMMARY_FILE.read_text(encoding="utf-8"))
    else:
        st.warning("Validation reports were not found.")


# ==========================================================
# 15. FOOTER
# ==========================================================

st.divider()
st.markdown(
    """
    <p style="text-align:center;color:#9BA8C7;font-size:13px;">
    AI-Assisted Decision Support for Multi-Pathway Valorization of Food and Agricultural Waste<br>
    Evidence-First Scientific Workbench • Original Datasets & Models Preserved
    </p>
    """,
    unsafe_allow_html=True,
)
