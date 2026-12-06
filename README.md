# AI-Assisted Decision Support for Multi-Pathway Valorization of Food and Agricultural Waste

Scientifically grounded analytical workbench integrating validated experimental datasets, traceable literature retrieval, gated machine learning, four-tier nanotechnology assessment, and transparent multi-pathway decision support.

---

## Project Overview

This application evaluates food waste and agricultural residues across **10 valorization pathways** grouped into three families (**Biological**, **Thermochemical**, and **Nano-enabled**) without fabricating missing metrics, zero-filling unknown values, or pooling incompatible units and measurement bases.

### Core Scientific Safeguards

- **Non-imputation of missing data**: Blank, whitespace, and non-numeric inputs remain missing (`None` / `NaN`) and are never converted to zero.
- **Unit & basis stratification**: Incompatible yield bases (e.g., `wt% of dry feedstock` vs. `wt% of daf feedstock`, `gCOD/L`, `m3/kg biomass`) and process regimes are never pooled numerically.
- **Evidence-absent neutrality**: Missing dataset or literature evidence marks a pathway as *Uncertain* rather than *Unsuitable*.
- **Gated ML predictions**: Hydrothermal carbonization (HTC) ML predictions require all 10 explicit input features, pass range/unit validation, emit out-of-domain warnings, and are labeled as non-experimental estimates.
- **Four-tier nanotechnology separation**: Dataset catalyst compilations, manually verified peer-reviewed records, abstract-only leads, and unverified conceptual opportunities are strictly separated.

---

## Architecture and Workflow

1. **Waste Input & CSV Audit**: Structured manual form or CSV upload (`WasteInput`, `load_waste_inputs_from_csv`) allowing partial compositions.
2. **Validation & Characterisation**: Unit/range checks, non-destructive mass-closure checks, and property-based feedstock classifications (`validate_and_characterise_waste`).
3. **Research Discovery & RAG**: Live OpenAlex/Crossref discovery (`src/waste_val/research_discovery.py`) and local TF-IDF evidence retrieval (`src/waste_val/research_rag.py`) with optional Gemini synthesis.
4. **Evidence, ML & Nano Integration**: Stratified experimental summaries (`src/waste_val/experimental_stats.py`), gated BIO4AFRICA HTC model (`src/waste_val/ml_pipeline.py`), and four-tier nanotechnology assessment (`src/waste_val/nanotechnology_assessment.py`).
5. **Multi-Pathway Ranking & Export**: 10-pathway eligibility screening, normalized weighted scoring, weight-sensitivity analysis (`src/waste_val/decision_support.py`), and traceable CSV/Markdown downloads (`app.py`).

### Repository Structure

- `app.py` — 9-page Streamlit workbench and traceable report export helpers
- `src/waste_val/schemas.py` — Provenance tags, validation contracts, and `MLSuitabilityReport`
- `src/waste_val/data_validator.py` — Read-only dataset/table audit across CSV and Excel workbooks
- `src/waste_val/experimental_stats.py` — Stratified statistical summaries and anomaly/provenance tracking
- `src/waste_val/visualizations.py` — Provenance-annotated Matplotlib/Seaborn scientific plots
- `src/waste_val/waste_material_catalogue.py` — 27-material feedstock catalogue builder
- `src/waste_val/research_discovery.py` — OpenAlex/Crossref discovery with DOI/title deduplication
- `src/waste_val/research_rag.py` — Page-traceable TF-IDF RAG + optional Gemini grounded synthesis
- `src/waste_val/material_evidence_extraction.py` — Material-centred evidence extraction across 6 dimensions
- `src/waste_val/ml_pipeline.py` — Grouped-split BIO4AFRICA HTC ML pipeline (`models/hydrochar_yield_model.joblib`)
- `src/waste_val/nanotechnology_assessment.py` — Four-tier nanotechnology evidence assessment
- `src/waste_val/decision_support.py` — 10-pathway multi-criteria decision-support engine
- `tests/` — Pytest unit and Streamlit `AppTest` integration suite

---

## Nine Application Pages

1. **Overview Dashboard** — Project summary, KPIs, 5-step analytical workflow, research coverage, and module readiness status.
2. **Waste Material Catalogue** — 27 dataset-derived feedstocks enriched with literature and catalyst counts, filters, profile cards, and active-material loading.
3. **Waste Input and Validation** — Manual feedstock form and CSV uploader with non-imputation audit, validation errors/warnings, and property classification badges.
4. **Experimental Analysis** — Stratified descriptive statistics, anomalies, licenses, generated PNG figures, and raw CSV/Excel worksheet explorer.
5. **AI Research Discovery and Evidence** — Live OpenAlex/Crossref discovery, local TF-IDF RAG Q&A (with optional Gemini synthesis), and pre-extracted evidence viewer.
6. **Multi-Pathway Decision Support** — Configurable weights, pathway family eligibility, ranked comparison chart & 10-pathway table, dimension explanations, gated HTC ML, 4-tier nano evidence, citations/DOIs, and 4 downloadable reports.
7. **ML Prediction** — BIO4AFRICA model comparison metrics, holdout predictions, and strictly validated interactive HTC hydrochar yield predictor.
8. **Nanotechnology Assessment** — Four-tier evidence breakdown, 27-material coverage chart, and verification limitations.
9. **Dataset Validation** — Cross-dataset missingness chart, duplicate/whitespace audits, licenses, and ML-readiness diagnostics.

---

## Technologies Used

- **UI & Visualization**: Streamlit (`>=1.39.0`), Matplotlib (`>=3.9.0`), Seaborn (`>=0.13.0`)
- **Data & ML**: pandas (`>=2.2.0`), NumPy (`>=2.0.0`), scikit-learn (`>=1.5.0`), joblib (`>=1.4.0`), openpyxl (`>=3.1.0`)
- **Literature & Optional AI**: pypdf (`>=5.0.0`), requests (`>=2.31.0`), optional `google-genai` (`>=1.0.0`)
- **Testing**: pytest (`>=8.3.0`) + `streamlit.testing.v1.AppTest`

---

## Dataset Descriptions and Provenance

| ID | Dataset | Provenance & Scope | License | Status & Caveats |
| :--- | :--- | :--- | :--- | :--- |
| `01_biomass_hydrothermal_conversion` | Biomass Hydrothermal Conversion | Literature-derived compilation (186 DOIs, 1982–2026) across HTL, HTL_solvothermal, HTC, APR | `CC-BY-4.0` | Verified; stratified by `process_subtype` & `yield_basis` (79 bases never pooled); author-imputed flags preserved |
| `02_food_waste_hydrothermal_conversion` | Food Waste Hydrothermal Conversion | 243 Resume rows (60 primary + 183 literature) + 6 Recycle runs | `CC-BY-4.0` | Partially verified; quantitative yields excluded due to unresolved units, dry/daf ambiguity, and undocumented Method codes |
| `03_food_waste_fermentation` | Food Waste Fermentation (De Groof et al., 2020) | 100% primary experimental duplicate SBRs across 3 regimes (HH/LO, LH/LO, LH/HO) | `CC-BY-4.0` | Verified; repeated-measures time series (not i.i.d. feeds); only 3 independent operating regimes |
| `04_food_waste_gasification` | Food Waste Steam Gasification | 100% primary single-batch kitchen food waste at 700 °C & 800 °C | `CC BY NC 3.0` | Verified; non-commercial license; raw negative anomalies and sample-weight discrepancy preserved |
| `05_bio4africa_hydrochar_characterisation` | BIO4AFRICA Hydrochar Characterisation | 60 primary IHE HTC runs + 502 combined ML database rows | `CC-BY-4.0` | Verified; 4 whitespace `Yield_h` cells retained as NaN; grouped split required for ML |

---

## AI/ML and Nanotechnology Integration

- **HTC Machine Learning**: Trained on 474 complete cases across 46 feedstock groups in `Database_linked` using a `GroupShuffleSplit` (36 train / 10 test groups, 0 overlap). Selected model: **Extra Trees** (`MAE = 9.88 wt%`, `RMSE = 12.86 wt%`, `R2 = 0.239` vs. Dummy baseline `R2 = -0.016`). Applicable **only** to HTC hydrochar yield when all 10 required features pass validation.
- **Literature RAG & Optional Gemini**: Local TF-IDF cosine retrieval over `data/literature/` plus live session discovery abstracts. If `GEMINI_API_KEY` is unset, the system runs in **Offline Extractive Mode** with zero API calls.
- **Nanotechnology Assessment**: Separates Dataset 1 catalyst/support compilations (`Fe/CNSs`, `NiMo/Al2O3`, `Fe3O4`, etc.) from manually verified entries in `data/literature/nanotechnology_evidence.csv`, abstract-only leads, and conceptual opportunities.

---

## Installation and Launch Instructions

### Using the Existing Virtual Environment (Windows)

```powershell
.venv\Scripts\streamlit.exe run app.py
```

### Fresh Setup (Python >= 3.11)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,ai]"
# Or using requirements.txt:
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\streamlit.exe run app.py
```

### Optional Gemini API Configuration

See `.env.example`. Set the environment variable before launching Streamlit (optional; offline extractive mode works without a key):

```powershell
$env:GEMINI_API_KEY="your-api-key"
$env:GEMINI_MODEL="gemini-2.5-flash"
```

---

## Testing Instructions

Run the complete unit and Streamlit `AppTest` integration suite:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

---

## Current Limitations

- **Unavailable LCA & TEA indicators**: Quantitative environmental (GHG/energy/water) and techno-economic (CAPEX/OPEX/revenue) indicators are absent from the experimental datasets and remain unscored (`Unavailable`).
- **Preliminary ML generalisation**: The HTC ML model uses a single grouped holdout (`R2 = 0.239`) and does not cover HTL, fermentation, enzymatic conversion, gasification, or pyrolysis.
- **Abstract-level literature leads**: Discovered OpenAlex/Crossref records without verified full text are tagged as abstract-only or metadata-only and cannot establish experimental validity.
- **Dataset-specific constraints**: Dataset 2 yields remain excluded pending unit resolution, Dataset 3 covers only 3 SBR regimes, and Dataset 4 carries a `CC BY NC 3.0` non-commercial restriction.
