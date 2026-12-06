"""Evidence-aware nanotechnology assessment for food and agricultural waste.

Distinguishes four strictly separated tiers of evidence:
1. Dataset-documented catalyst/material records (Dataset 1 hydrothermal compilation).
2. Manually documented / research-paper-supported evidence (nanotechnology_evidence.csv).
3. Abstract-only research leads (reusing Block 4 discovery & extraction outputs).
4. Unverified conceptual nanotechnology opportunities.

Preserves original dataset terminology, avoids fabricating properties or yields,
and connects findings to the 27-material waste catalogue without interpreting
missing evidence as proof of unsuitability.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from waste_val.material_evidence_extraction import (
    _contains_material_phrase,
    material_is_supported,
)
from waste_val.research_discovery import (
    clean_text as discovery_clean_text,
    normalize_doi,
    normalize_title,
)
from waste_val.research_rag import _parse_text_or_markdown_document

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "literature"
DISCOVERED_DIR = DATA_DIR / "discovered"
REPORT_DIR = ROOT / "reports"

DATASET1_FILE = (
    ROOT
    / "data"
    / "datasets"
    / "01_biomass_hydrothermal_conversion"
    / "master_dataset.csv"
)
CATALOGUE_FILE = REPORT_DIR / "waste_material_catalogue.csv"
EXTRACTION_REPORT_FILE = REPORT_DIR / "material_evidence_extraction.json"
EVIDENCE_FILE = DATA_DIR / "nanotechnology_evidence.csv"

COLUMNS = [
    "technology",
    "application",
    "waste_type",
    "process_stage",
    "nanomaterial",
    "reported_benefit",
    "experimental_evidence",
    "source_title",
    "authors",
    "year",
    "doi_or_url",
    "limitations",
]

NANO_TERMS = [
    "nanoparticle",
    "nanoparticles",
    "nanotechnology",
    "nanomaterial",
    "nanomaterials",
    "nanocatalyst",
    "nanocatalysts",
    "nanosilica",
    "nano-silica",
    "nanosphere",
    "nanospheres",
    "nanostructure",
    "nanostructured",
    "nanocomposite",
    "nanocomposites",
    "nanoflower",
    "nanoflowers",
    "nano-sized",
]

TECHNOLOGY_RULES = {
    "Nanocatalysis": [
        "nanocatalyst",
        "nanocatalysts",
        "catalyst",
        "catalytic",
    ],
    "Nanomaterial-assisted recovery": [
        "adsorption",
        "adsorbent",
        "silica extraction",
        "recovery",
        "separation",
    ],
    "Nanoparticle-assisted pretreatment": [
        "pretreatment",
        "pre-treatment",
        "nanoparticle",
        "nanoparticles",
    ],
    "Hydrochar functionalisation": [
        "hydrochar",
        "functionalisation",
        "functionalization",
        "surface modification",
    ],
}

OPPORTUNITIES = [
    {
        "area": "Nanocatalysis",
        "stage": "Conversion",
        "description": (
            "Assess nanostructured catalysts for biomass conversion "
            "and product selectivity."
        ),
    },
    {
        "area": "Nanoparticle-assisted pretreatment",
        "stage": "Pretreatment",
        "description": (
            "Investigate nanomaterial-assisted pretreatment "
            "and feedstock characteristic changes."
        ),
    },
    {
        "area": "Nanomaterial-assisted recovery",
        "stage": "Product recovery",
        "description": (
            "Investigate nanomaterials used for separation, adsorption "
            "or recovery of valuable compounds."
        ),
    },
    {
        "area": "Hydrochar functionalisation",
        "stage": "Product upgrading",
        "description": (
            "Assess nanotechnology-based modification of hydrochar "
            "for specific applications."
        ),
    },
]

# Catalyst classification rules for Dataset 1 (preserving original strings)
DATASET1_CATALYST_PATTERN = re.compile(
    r"(?:Fe/CNS|Fe3O4|NiMo|Co/TiO2|TiO2|Al2O3|CeO2|ZnO|Fe2O3|SiO2|"
    r"SBA-15|MCM-41|ZSM-5|HZSM-5|nanosphere|nano|CNT|graphene)",
    flags=re.IGNORECASE,
)


def clean_text(value: Any) -> str:
    """Normalize whitespace in text values without inventing missing content."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return discovery_clean_text(value)


def create_evidence_template(evidence_file: Path = EVIDENCE_FILE) -> Path:
    """Ensure the manual nanotechnology evidence CSV exists with standard headers."""
    evidence_file.parent.mkdir(parents=True, exist_ok=True)
    if not evidence_file.exists():
        pd.DataFrame(columns=COLUMNS).to_csv(evidence_file, index=False)
    return evidence_file


def load_evidence(evidence_file: Path = EVIDENCE_FILE) -> pd.DataFrame:
    """Load manually documented nanotechnology evidence register safely."""
    create_evidence_template(evidence_file)
    df = pd.read_csv(evidence_file)
    missing = [column for column in COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Evidence register is missing columns: {missing}")
    return df


def extract_field(content: str, field: str) -> str:
    """Extract a ``**Field:** value`` line from Markdown content."""
    pattern = rf"\*\*{re.escape(field)}:\*\*\s*(.+)"
    match = re.search(pattern, content, flags=re.IGNORECASE)
    return clean_text(match.group(1)) if match else ""


def identify_technology(text: str) -> list[str]:
    """Identify potential nanotechnology application areas from text."""
    lower = text.lower()
    matches = [
        technology
        for technology, terms in TECHNOLOGY_RULES.items()
        if any(term in lower for term in terms)
    ]
    return matches or ["Nanotechnology relevance requires review"]


def identify_nanotechnology_materials(text: str) -> list[str]:
    """Find explicit nanotechnology keywords in text."""
    lower = text.lower()
    found: list[str] = []
    for term in NANO_TERMS:
        if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", lower) and term not in found:
            found.append(term)
    return found


def _classify_dataset1_catalyst(catalyst_name: str) -> dict[str, Any]:
    """Classify a Dataset 1 catalyst string conservatively without assuming nanoscale size."""
    lower = catalyst_name.lower()

    if "nanosphere" in lower or "nano" in lower or "fe/cnss" in lower:
        return {
            "catalyst_or_support_type": "Nanostructured carbon-supported metal catalyst (carbon nanospheres)",
            "nanoscale_confirmed_in_dataset": True,
            "classification_note": "Dataset explicitly names nanospheres/nanoscale support.",
        }
    if "sba-15" in lower or "mcm-41" in lower:
        return {
            "catalyst_or_support_type": "Ordered mesoporous silica/aluminosilicate catalyst or support",
            "nanoscale_confirmed_in_dataset": False,
            "classification_note": "Mesoporous support recorded in dataset; nanoscale particle/pore dimensions not explicitly reported.",
        }
    if "zsm-5" in lower:
        return {
            "catalyst_or_support_type": "Zeolite / aluminosilicate catalyst or support",
            "nanoscale_confirmed_in_dataset": False,
            "classification_note": "Zeolite catalyst recorded in dataset; crystal/particle size not specified in dataset.",
        }
    if "al2o3" in lower or "tio2" in lower or "ceo2" in lower or "sio2" in lower:
        return {
            "catalyst_or_support_type": "Metal-oxide supported or oxide catalyst",
            "nanoscale_confirmed_in_dataset": False,
            "classification_note": "Supported/oxide catalyst recorded in dataset; nanoscale particle size is not confirmed in dataset.",
        }
    if "fe3o4" in lower or "fe2o3" in lower or "zno" in lower:
        return {
            "catalyst_or_support_type": "Metal-oxide / magnetic iron-oxide catalyst",
            "nanoscale_confirmed_in_dataset": False,
            "classification_note": "Metal-oxide formula recorded in dataset; nanoscale particle size or synthesis route is not confirmed in dataset.",
        }
    return {
        "catalyst_or_support_type": "Catalyst / support recorded in dataset",
        "nanoscale_confirmed_in_dataset": False,
        "classification_note": "Nanoscale status not confirmed in dataset.",
    }


def _format_numeric_summary(series: pd.Series, unit: str) -> str | None:
    """Summarize non-missing numeric values cleanly; return None when all missing."""
    nums = pd.to_numeric(series, errors="coerce").dropna()
    if nums.empty:
        return None
    min_v = float(nums.min())
    max_v = float(nums.max())
    if abs(max_v - min_v) < 1e-9:
        return f"{min_v:.4g} {unit}".strip()
    return f"{min_v:.4g}-{max_v:.4g} {unit}".strip()


def extract_dataset1_catalyst_records(
    dataset1_path: Path = DATASET1_FILE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract documented catalyst records from Dataset 1 without modifying source data."""
    if not dataset1_path.exists():
        return [], {
            "dataset_present": False,
            "source_path": str(dataset1_path),
            "total_rows_inspected": 0,
            "catalyst_rows_matched": 0,
            "unique_catalyst_strings": 0,
            "duplicate_rows_detected": 0,
        }

    df = pd.read_csv(dataset1_path, low_memory=False)
    total_rows = int(len(df))
    if "catalyst" not in df.columns:
        return [], {
            "dataset_present": True,
            "source_path": str(dataset1_path),
            "total_rows_inspected": total_rows,
            "catalyst_rows_matched": 0,
            "unique_catalyst_strings": 0,
            "duplicate_rows_detected": 0,
        }

    cat_series = df["catalyst"].astype(str).str.strip()
    valid_cat_mask = (
        df["catalyst"].notna()
        & (cat_series != "")
        & (cat_series.str.lower() != "none")
        & cat_series.str.contains(DATASET1_CATALYST_PATTERN, regex=True)
    )
    matched_df = df[valid_cat_mask].copy()
    dup_count = int(matched_df.duplicated().sum()) if not matched_df.empty else 0
    if dup_count > 0:
        matched_df = matched_df.drop_duplicates().copy()

    records: list[dict[str, Any]] = []
    group_cols = [
        c for c in ["catalyst", "process_subtype", "Feedstock", "DOI", "yield_basis"]
        if c in matched_df.columns
    ]

    if not matched_df.empty and group_cols:
        # Preserve NaN group keys during grouping
        for key, grp in matched_df.groupby(group_cols, dropna=False, sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            key_map = dict(zip(group_cols, key))

            catalyst_raw = clean_text(key_map.get("catalyst"))
            subtype = clean_text(key_map.get("process_subtype")) or "Hydrothermal (subtype missing)"
            feedstock = clean_text(key_map.get("Feedstock")) or "Feedstock unspecified"
            doi_val = clean_text(key_map.get("DOI"))
            yield_basis = clean_text(key_map.get("yield_basis"))

            cat_meta = _classify_dataset1_catalyst(catalyst_raw)

            # Experimental conditions from available columns (no inference)
            cond_parts: list[str] = []
            missing_notes: list[str] = [cat_meta["classification_note"]]

            if "T_reaction_C" in grp.columns:
                t_str = _format_numeric_summary(grp["T_reaction_C"], "degC")
                if t_str:
                    cond_parts.append(f"T={t_str}")
                else:
                    missing_notes.append("Reaction temperature missing.")
            if "t_residence_min" in grp.columns:
                rt_str = _format_numeric_summary(grp["t_residence_min"], "min")
                if rt_str:
                    cond_parts.append(f"t={rt_str}")
                else:
                    missing_notes.append("Residence time missing.")
            if "cat_biomass_ratio_kg_kg" in grp.columns:
                cr_str = _format_numeric_summary(grp["cat_biomass_ratio_kg_kg"], "kg/kg")
                if cr_str:
                    cond_parts.append(f"catalyst/biomass={cr_str}")
                else:
                    missing_notes.append("Catalyst-to-biomass ratio missing.")
            if "solvent_or_medium" in grp.columns:
                solvents = sorted({clean_text(v) for v in grp["solvent_or_medium"].dropna().tolist() if clean_text(v)})
                if solvents:
                    cond_parts.append(f"medium={'; '.join(solvents[:3])}")
            if "pressure_reaction_MPa" in grp.columns:
                pressures = sorted({clean_text(v) for v in grp["pressure_reaction_MPa"].dropna().tolist() if clean_text(v)})
                if pressures:
                    cond_parts.append(f"P={'; '.join(pressures[:2])} MPa")

            # Measured outcomes strictly over non-null values
            outcome_parts: list[str] = []
            if "Yield_biooil_wt_pct" in grp.columns:
                bio_str = _format_numeric_summary(grp["Yield_biooil_wt_pct"], "%")
                if bio_str:
                    n_bio = int(pd.to_numeric(grp["Yield_biooil_wt_pct"], errors="coerce").notna().sum())
                    outcome_parts.append(f"Bio-oil yield={bio_str} (n={n_bio})")
            if "Yield_char_wt_pct" in grp.columns:
                char_str = _format_numeric_summary(grp["Yield_char_wt_pct"], "%")
                if char_str:
                    n_char = int(pd.to_numeric(grp["Yield_char_wt_pct"], errors="coerce").notna().sum())
                    outcome_parts.append(f"Char yield={char_str} (n={n_char})")
            if "HHV_biooil_MJ_per_kg" in grp.columns:
                hhv_str = _format_numeric_summary(grp["HHV_biooil_MJ_per_kg"], "MJ/kg")
                if hhv_str:
                    outcome_parts.append(f"Bio-oil HHV={hhv_str}")

            has_numeric_outcome = bool(outcome_parts)
            if not has_numeric_outcome:
                outcome_parts.append("No quantitative yield recorded in dataset")
                missing_notes.append("Bio-oil and char yields are missing (NaN) for these rows.")
            elif not any("yield=" in p.lower() for p in outcome_parts):
                missing_notes.append("Bio-oil and char yields are missing (NaN) for these rows.")

            if yield_basis:
                outcome_parts.append(f"basis={yield_basis}")
            else:
                missing_notes.append("Yield basis missing.")

            if not doi_val:
                missing_notes.append("Source DOI missing in dataset row.")

            provenance_vals = []
            if "Provenance" in grp.columns:
                provenance_vals = sorted({clean_text(v) for v in grp["Provenance"].dropna().tolist() if clean_text(v)})

            records.append({
                "material_or_nanomaterial": catalyst_raw,
                "catalyst_or_support_type": cat_meta["catalyst_or_support_type"],
                "nanoscale_confirmed_in_dataset": cat_meta["nanoscale_confirmed_in_dataset"],
                "associated_waste_feedstock": feedstock,
                "conversion_process": subtype,
                "row_count": int(len(grp)),
                "experimental_conditions": "; ".join(cond_parts) if cond_parts else "Not recorded in dataset",
                "reported_outcome": "; ".join(outcome_parts) if outcome_parts else "No quantitative yield recorded in dataset",
                "source_file_or_doi": doi_val or dataset1_path.name,
                "dataset_source": "01_biomass_hydrothermal_conversion/master_dataset.csv",
                "dataset_provenance": "; ".join(provenance_vals[:2]) if provenance_vals else "Literature-compiled dataset",
                "evidence_level": "Dataset-documented experimental compilation record",
                "verification_status": (
                    "Compiled from published DOI; primary paper and catalyst reuse/leaching check pending"
                    if doi_val
                    else "Dataset record without DOI; primary verification required"
                ),
                "missing_information_and_limitations": " ".join(missing_notes),
            })

    audit_summary = {
        "dataset_present": True,
        "source_path": str(dataset1_path),
        "total_rows_inspected": total_rows,
        "catalyst_rows_matched": int(len(matched_df)),
        "unique_catalyst_strings": int(matched_df["catalyst"].nunique()) if not matched_df.empty else 0,
        "grouped_records": len(records),
        "duplicate_rows_removed": dup_count,
    }
    return records, audit_summary


def scan_discovered_abstracts(discovered_dir: Path = DISCOVERED_DIR) -> list[dict[str, Any]]:
    """Identify nanotechnology-related discovered abstracts with deduplication."""
    candidates: list[dict[str, Any]] = []
    if not discovered_dir.exists():
        return candidates

    seen_keys: set[str] = set()

    for file_path in sorted(discovered_dir.glob("*.md")):
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        meta, research_body = _parse_text_or_markdown_document(raw_text, file_path.name)
        if not research_body.strip():
            continue

        nano_terms = identify_nanotechnology_materials(research_body)
        if not nano_terms:
            continue

        title = meta.get("title") or file_path.stem
        doi_raw = meta.get("doi") or ""
        doi_norm = normalize_doi(doi_raw)
        dedup_key = doi_norm or normalize_title(title)
        if dedup_key and dedup_key in seen_keys:
            continue
        if dedup_key:
            seen_keys.add(dedup_key)

        material_searched = extract_field(raw_text, "Material searched")
        material_supported = (
            material_is_supported(material_searched, research_body)
            if material_searched
            else False
        )
        associated_material = (
            material_searched
            if material_supported
            else "Requires full-text verification (material keyword not confirmed in abstract)"
        )

        technologies = identify_technology(research_body)

        candidates.append({
            "material_or_nanomaterial": ", ".join(nano_terms),
            "catalyst_or_support_type": ", ".join(technologies),
            "associated_waste_feedstock": associated_material,
            "conversion_process": "Unspecified in abstract-only screen (requires full-text check)",
            "experimental_conditions": "Not established in abstract-only record",
            "reported_outcome": "Abstract-only lead; quantitative outcome not verified",
            "source_file_or_doi": doi_norm or doi_raw or file_path.name,
            "source_title": title,
            "authors": meta.get("authors") or "",
            "year": meta.get("year") or "",
            "doi_or_url": doi_norm or doi_raw,
            "discovery_source": extract_field(raw_text, "Discovery source"),
            "publication_type": extract_field(raw_text, "Publication type"),
            "material_searched": material_searched,
            "material_supported_in_abstract": material_supported,
            "nanotechnology_terms": nano_terms,
            "potential_technology_areas": technologies,
            "abstract": research_body,
            "evidence_level": "Abstract-only research lead",
            "verification_status": "Full-text verification pending",
            "source_file": file_path.name,
            "missing_information_and_limitations": (
                "Automatically detected from an abstract. Nanomaterial dosage, "
                "particle size, recovery/reuse, experimental conditions, and "
                "reported benefits require full-text verification."
            ),
            "limitations": (
                "Automatically detected from an abstract. "
                "The nanotechnology application, experimental details "
                "and reported benefits require full-text verification."
            ),
        })

    return candidates


def _load_block4_nano_extraction_leads(
    extraction_report_path: Path = EXTRACTION_REPORT_FILE,
) -> list[dict[str, Any]]:
    """Reuse Block 4 material_evidence_extraction.json nanotechnology dimension safely."""
    if not extraction_report_path.exists():
        return []
    try:
        payload = json.loads(extraction_report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    leads: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for mat_entry in payload.get("results", []):
        material = clean_text(mat_entry.get("material"))
        for dim in mat_entry.get("research_dimensions", []):
            if dim.get("dimension") != "nanotechnology":
                continue
            for ev in dim.get("evidence", []):
                source_doc = clean_text(ev.get("source_document"))
                passage = clean_text(ev.get("supporting_passage"))
                if not passage:
                    continue
                nano_terms = identify_nanotechnology_materials(passage)
                if not nano_terms:
                    continue
                key = (material.lower(), source_doc.lower())
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                ev_level = clean_text(ev.get("evidence_level")) or "Abstract-only; full text not established"
                doi_val = normalize_doi(ev.get("doi")) or clean_text(ev.get("doi"))

                leads.append({
                    "material_or_nanomaterial": ", ".join(nano_terms),
                    "catalyst_or_support_type": ", ".join(identify_technology(passage)),
                    "associated_waste_feedstock": material or "Unspecified",
                    "conversion_process": "Unspecified in extracted passage",
                    "experimental_conditions": "Requires source-document verification",
                    "reported_outcome": clean_text(ev.get("finding")) or "Requires verification",
                    "source_file_or_doi": doi_val or source_doc,
                    "source_document": source_doc,
                    "source_title": clean_text(ev.get("document_title")) or source_doc,
                    "evidence_level": (
                        "Abstract-only research lead"
                        if "abstract" in ev_level.lower()
                        else ev_level
                    ),
                    "verification_status": "Source verification pending",
                    "missing_information_and_limitations": clean_text(ev.get("limitations"))
                    or "Retrieved via Block 4 TF-IDF extraction; verify methods and metrics in original source.",
                })
    return leads


def validate_evidence(df: pd.DataFrame) -> dict[str, Any]:
    """Audit manually verified evidence records and detect duplicates/missing fields."""
    if df.empty:
        return {
            "total_records": 0,
            "traceable_records": 0,
            "incomplete_records": 0,
            "duplicate_records": 0,
            "verified_records": [],
            "message": "No manually verified nanotechnology evidence has been entered.",
        }

    work = df.replace(r"^\s*$", np.nan, regex=True).copy()
    traceable_mask = (
        work["source_title"].notna()
        & work["doi_or_url"].notna()
        & work["nanomaterial"].notna()
        & work["experimental_evidence"].notna()
    )

    # Deduplicate by normalized DOI/URL + title + nanomaterial
    seen: set[tuple[str, str, str]] = set()
    duplicate_count = 0
    verified_records: list[dict[str, Any]] = []

    for idx, row in work.iterrows():
        title = clean_text(row.get("source_title"))
        doi_raw = clean_text(row.get("doi_or_url"))
        doi_key = normalize_doi(doi_raw) or doi_raw.lower()
        nano = clean_text(row.get("nanomaterial"))
        dedup_key = (doi_key, normalize_title(title), nano.lower())

        if any(dedup_key) and dedup_key in seen:
            duplicate_count += 1
            continue
        if any(dedup_key):
            seen.add(dedup_key)

        is_traceable = bool(traceable_mask.loc[idx])
        missing_fields = [
            col for col in ["nanomaterial", "waste_type", "process_stage", "experimental_evidence", "source_title", "doi_or_url"]
            if not clean_text(row.get(col))
        ]
        verified_records.append({
            "material_or_nanomaterial": nano or "Unspecified nanomaterial",
            "catalyst_or_support_type": clean_text(row.get("technology")) or "Unspecified technology",
            "associated_waste_feedstock": clean_text(row.get("waste_type")) or "Unspecified waste type",
            "conversion_process": clean_text(row.get("process_stage")) or "Unspecified stage",
            "experimental_conditions": clean_text(row.get("experimental_evidence")) or "Not provided",
            "reported_outcome": clean_text(row.get("reported_benefit")) or "Not provided",
            "source_file_or_doi": doi_key or title or "Source missing",
            "evidence_level": (
                "Research-paper-supported evidence"
                if is_traceable
                else "Incomplete manual entry (citation/evidence missing)"
            ),
            "verification_status": (
                "Manually documented with source reference; independent audit recommended"
                if is_traceable
                else "Incomplete record; missing required traceability fields"
            ),
            "missing_information_and_limitations": (
                clean_text(row.get("limitations"))
                or (f"Missing fields: {', '.join(missing_fields)}." if missing_fields else "Verify experimental boundary conditions in cited source.")
            ),
        })

    return {
        "total_records": int(len(df)),
        "traceable_records": int(traceable_mask.sum()),
        "incomplete_records": int((~traceable_mask).sum()),
        "duplicate_records": duplicate_count,
        "verified_records": verified_records,
        "message": "Traceable records still require source verification.",
    }


def _build_unverified_opportunities() -> list[dict[str, Any]]:
    """Format conceptual nanotechnology opportunities as explicitly unverified."""
    return [
        {
            "material_or_nanomaterial": opp["area"],
            "catalyst_or_support_type": opp["area"],
            "associated_waste_feedstock": "General food & agricultural waste (unassigned)",
            "conversion_process": opp["stage"],
            "experimental_conditions": "Not established (conceptual opportunity only)",
            "reported_outcome": opp["description"],
            "source_file_or_doi": "None (conceptual framework)",
            "evidence_level": "Unverified conceptual opportunity",
            "verification_status": "Requires experimental and peer-reviewed literature verification",
            "missing_information_and_limitations": (
                "Conceptual application area only; does not represent validated "
                "experimental performance for any specific waste feedstock."
            ),
        }
        for opp in OPPORTUNITIES
    ]


def assess_catalogue_materials(
    catalogue_path: Path = CATALOGUE_FILE,
    dataset_records: list[dict[str, Any]] | None = None,
    verified_literature: list[dict[str, Any]] | None = None,
    abstract_leads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Connect nanotechnology evidence tiers with the 27-material catalogue."""
    if not catalogue_path.exists():
        return {
            "catalogue_available": False,
            "materials_analysed": 0,
            "materials_with_dataset_records": 0,
            "materials_with_verified_literature": 0,
            "materials_with_abstract_leads_only": 0,
            "materials_without_matching_evidence": 0,
            "material_assessments": [],
        }

    catalogue = pd.read_csv(catalogue_path)
    ds_recs = dataset_records or []
    lit_recs = verified_literature or []
    lead_recs = abstract_leads or []

    assessments: list[dict[str, Any]] = []
    for row in catalogue.to_dict(orient="records"):
        material = clean_text(row.get("material"))
        category = clean_text(row.get("category"))
        if not material:
            continue

        mat_norm = material.lower()

        # 1. Dataset catalyst records matched strictly by feedstock phrase
        mat_ds = [
            rec for rec in ds_recs
            if _contains_material_phrase(
                clean_text(rec.get("associated_waste_feedstock")).lower(),
                mat_norm,
            )
        ]

        # 2. Manually verified research-paper evidence
        mat_lit = [
            rec for rec in lit_recs
            if rec.get("evidence_level") == "Research-paper-supported evidence"
            and _contains_material_phrase(
                clean_text(rec.get("associated_waste_feedstock")).lower(),
                mat_norm,
            )
        ]

        # 3. Abstract-only leads (deduplicated by source_file_or_doi)
        mat_leads_raw = [
            rec for rec in lead_recs
            if _contains_material_phrase(
                clean_text(rec.get("associated_waste_feedstock")).lower(),
                mat_norm,
            )
        ]
        seen_lead_sources: set[str] = set()
        mat_leads: list[dict[str, Any]] = []
        for lead in mat_leads_raw:
            src_key = clean_text(lead.get("source_file_or_doi")).lower()
            if src_key and src_key in seen_lead_sources:
                continue
            if src_key:
                seen_lead_sources.add(src_key)
            mat_leads.append(lead)

        if mat_lit:
            status = "Research-paper-supported evidence available (verification recommended)"
        elif mat_ds and mat_leads:
            status = "Dataset catalyst records and abstract-only leads available"
        elif mat_ds:
            status = "Dataset catalyst records available (nanoscale/primary verification required)"
        elif mat_leads:
            status = "Abstract-only research leads only (full-text verification pending)"
        else:
            status = "No matching nanotechnology evidence in current corpus"

        assessments.append({
            "material": material,
            "category": category,
            "evidence_status": status,
            "dataset_record_count": len(mat_ds),
            "verified_literature_count": len(mat_lit),
            "abstract_lead_count": len(mat_leads),
            "dataset_catalysts": sorted({rec["material_or_nanomaterial"] for rec in mat_ds}),
            "dataset_records": mat_ds,
            "verified_literature": mat_lit,
            "abstract_leads": mat_leads,
            "limitation_note": (
                "No matching nanotechnology evidence in the current corpus does NOT "
                "indicate that nanotechnology is unsuitable for this material."
                if not (mat_ds or mat_lit or mat_leads)
                else "Dataset catalyst records and abstract-only leads require verification of nanoscale dimensions, dosage, recovery, and safety."
            ),
        })

    return {
        "catalogue_available": True,
        "materials_analysed": len(assessments),
        "materials_with_dataset_records": sum(1 for a in assessments if a["dataset_record_count"] > 0),
        "materials_with_verified_literature": sum(1 for a in assessments if a["verified_literature_count"] > 0),
        "materials_with_abstract_leads_only": sum(
            1 for a in assessments
            if a["abstract_lead_count"] > 0 and a["dataset_record_count"] == 0 and a["verified_literature_count"] == 0
        ),
        "materials_without_matching_evidence": sum(
            1 for a in assessments
            if a["dataset_record_count"] == 0 and a["verified_literature_count"] == 0 and a["abstract_lead_count"] == 0
        ),
        "material_assessments": assessments,
    }


def _deduplicate_abstract_leads(
    scanned_leads: list[dict[str, Any]],
    block4_leads: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine discovered abstract leads and Block 4 extraction leads without duplicates."""
    combined: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for lead in scanned_leads + block4_leads:
        src = clean_text(lead.get("source_file_or_doi")).lower()
        title_key = normalize_title(lead.get("source_title"))
        feed = clean_text(lead.get("associated_waste_feedstock")).lower()
        key = (src or title_key, feed)
        if key in seen:
            continue
        seen.add(key)
        combined.append(lead)
    return combined


def build_assessment(
    dataset1_path: Path = DATASET1_FILE,
    evidence_file: Path = EVIDENCE_FILE,
    discovered_dir: Path = DISCOVERED_DIR,
    catalogue_path: Path = CATALOGUE_FILE,
    extraction_report_path: Path = EXTRACTION_REPORT_FILE,
    output_json: Path | None = None,
    output_csv: Path | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Generate a structured, four-tier, evidence-aware nanotechnology assessment."""
    evidence_df = load_evidence(evidence_file=evidence_file)
    audit = validate_evidence(evidence_df)

    dataset_records, dataset_audit = extract_dataset1_catalyst_records(dataset1_path=dataset1_path)
    scanned_leads = scan_discovered_abstracts(discovered_dir=discovered_dir)
    block4_leads = _load_block4_nano_extraction_leads(extraction_report_path=extraction_report_path)
    abstract_leads = _deduplicate_abstract_leads(scanned_leads, block4_leads)
    unverified_opportunities = _build_unverified_opportunities()

    catalogue_assessment = assess_catalogue_materials(
        catalogue_path=catalogue_path,
        dataset_records=dataset_records,
        verified_literature=audit["verified_records"],
        abstract_leads=abstract_leads,
    )

    assessment = {
        "project": "AI-Driven Food and Agricultural Waste Valorisation",
        "assessment_type": (
            "Dataset catalyst audit, Block 4 literature-lead reuse, "
            "and four-tier evidence-aware nanotechnology assessment"
        ),
        "evidence_tiers": {
            "1_dataset_experimental_records": {
                "description": (
                    "Catalyst and support records documented in Dataset 1 "
                    "(literature-derived experimental hydrothermal compilation)."
                ),
                "audit": dataset_audit,
                "record_count": len(dataset_records),
                "records": dataset_records,
            },
            "2_research_paper_supported_evidence": {
                "description": (
                    "Manually documented peer-reviewed nanotechnology evidence "
                    "from the project evidence register."
                ),
                "audit": {k: v for k, v in audit.items() if k != "verified_records"},
                "record_count": len(audit["verified_records"]),
                "records": audit["verified_records"],
            },
            "3_abstract_only_research_leads": {
                "description": (
                    "Automatically screened abstract-only leads from Block 4 "
                    "discovery and evidence extraction (not experimentally validated)."
                ),
                "abstracts_scanned": len(list(discovered_dir.glob("*.md"))) if discovered_dir.exists() else 0,
                "record_count": len(abstract_leads),
                "records": abstract_leads,
            },
            "4_unverified_opportunities": {
                "description": (
                    "Conceptual nanotechnology application areas requiring "
                    "experimental and peer-reviewed validation."
                ),
                "record_count": len(unverified_opportunities),
                "records": unverified_opportunities,
            },
        },
        "catalogue_material_assessment": catalogue_assessment,
        # Preserve legacy top-level keys for backwards compatibility
        "opportunities": OPPORTUNITIES,
        "abstract_screening": {
            "abstracts_scanned": len(list(discovered_dir.glob("*.md"))) if discovered_dir.exists() else 0,
            "nanotechnology_candidates": len(scanned_leads),
            "candidate_records": scanned_leads,
        },
        "manually_documented_evidence_audit": {
            k: v for k, v in audit.items() if k != "verified_records"
        },
        "manually_documented_evidence": evidence_df.to_dict(orient="records"),
        "scientific_limitations": [
            "Dataset 1 catalyst entries (e.g., Fe3O4, NiMo/Al2O3, Co/TiO2) are compiled from published studies and often omit particle-size confirmation; nanoscale status is not assumed unless explicitly documented (e.g., Fe/CNSs).",
            "Automatically detected abstracts are research leads, not independently verified findings.",
            "Abstract-only records do not establish complete experimental methods, dosage, or limitations.",
            "Nanotechnology benefits must not be inferred from keyword matches or missing-evidence gaps.",
            "Results from different feedstocks, solvents, and conversion processes must not be treated as directly comparable.",
            "Nanomaterial dosage, particle characteristics, catalyst recovery/reuse, and environmental toxicity require verification.",
            "Absence of matching evidence in the current corpus does not prove nanotechnology is unsuitable for a waste material.",
        ],
    }

    if save_outputs:
        out_json = output_json or (REPORT_DIR / "nanotechnology_assessment.json")
        out_csv = output_csv or (REPORT_DIR / "nanotechnology_research_candidates.csv")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_csv.parent.mkdir(parents=True, exist_ok=True)

        with open(out_json, "w", encoding="utf-8") as file:
            json.dump(assessment, file, indent=4, ensure_ascii=False)

        if scanned_leads:
            pd.DataFrame(scanned_leads).drop(
                columns=["abstract"],
                errors="ignore",
            ).to_csv(out_csv, index=False)
        else:
            pd.DataFrame(
                columns=[
                    "source_title",
                    "authors",
                    "year",
                    "doi_or_url",
                    "nanotechnology_terms",
                    "potential_technology_areas",
                    "evidence_level",
                    "verification_status",
                ]
            ).to_csv(out_csv, index=False)

    return assessment


if __name__ == "__main__":
    result = build_assessment()
    tiers = result["evidence_tiers"]
    cat_sum = result["catalogue_material_assessment"]
    print("\nNANOTECHNOLOGY ASSESSMENT")
    print("Dataset 1 catalyst records:", tiers["1_dataset_experimental_records"]["record_count"])
    print("Verified literature records:", tiers["2_research_paper_supported_evidence"]["record_count"])
    print("Abstract-only leads:", tiers["3_abstract_only_research_leads"]["record_count"])
    print("Unverified opportunities:", tiers["4_unverified_opportunities"]["record_count"])
    print("Catalogue materials analysed:", cat_sum.get("materials_analysed", 0))
