"""Material-centred research evidence extraction engine.

Uses the local RAG corpus to retrieve traceable evidence for food and
agricultural waste materials.

Metadata headers and boilerplate disclaimers are excluded from retrieval,
ranking, and material matching. Abstract-only documents propagate their
document-level evidence classification to all chunks, and unrelated abstracts
are rejected even when the material name appears in the title.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from waste_val.research_rag import (
    BOILERPLATE_LIMITATION_MARKERS,
    METADATA_LINE_PREFIXES,
    ResearchEvidenceIndex,
    classify_document_evidence_level,
    ingest_literature_directories,
    query_research_evidence,
)

ROOT = Path(__file__).resolve().parents[2]

CATALOGUE_FILE = ROOT / "reports" / "waste_material_catalogue.csv"
REPORT_DIR = ROOT / "reports"

OUTPUT_JSON = REPORT_DIR / "material_evidence_extraction.json"
OUTPUT_CSV = REPORT_DIR / "material_evidence_extraction.csv"

RESEARCH_DIMENSIONS = {
    "composition": (
        "composition characteristics cellulose hemicellulose lignin "
        "moisture ash carbon nitrogen minerals physical properties"
    ),
    "valuable_compounds": (
        "valuable compounds chemical constituents silica phenolics "
        "organic acids sugars cellulose lignin minerals"
    ),
    "potential_products": (
        "products biofuel bio-oil biogas biochar hydrochar silica "
        "biochemicals adsorbents materials"
    ),
    "valorisation_routes": (
        "valorisation valorization applications recovery conversion "
        "fermentation pyrolysis hydrothermal gasification extraction"
    ),
    "experimental_findings": (
        "experimental methodology conditions results yield performance "
        "characterisation measured findings limitations"
    ),
    "nanotechnology": (
        "nanotechnology nanoparticles nanomaterials nanocatalysts "
        "nanosilica nanocomposites nanostructures"
    ),
}

# Lines containing retrieval metadata must never establish material relevance.
IGNORED_METADATA_PREFIXES = METADATA_LINE_PREFIXES + (
    "# ",
    "## evidence limitations",
)


def normalize(value: Any) -> str:
    """Normalize text for consistent matching."""
    return " ".join(str(value or "").lower().split())


def _strip_non_research_lines(passage: str) -> str:
    """Remove metadata headers, headings, and disclaimer boilerplate from a passage."""
    content_lines: list[str] = []
    for line in str(passage or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        plain = re.sub(r"^\*\*|\*\*$", "", cleaned).replace(":**", ":").lower()
        if plain.startswith(IGNORED_METADATA_PREFIXES) or cleaned.startswith("#"):
            continue
        if any(marker in plain for marker in BOILERPLATE_LIMITATION_MARKERS):
            continue
        content_lines.append(cleaned)
    return normalize(" ".join(content_lines))


def _contains_material_phrase(text: str, material: str) -> bool:
    """Match the complete material name (allowing simple plural 's') with word boundaries."""
    mat = normalize(material)
    if not mat or not text:
        return False
    suffix = "s?" if len(mat) >= 4 and not mat.endswith("s") else ""
    pattern = r"(?<!\w)" + re.escape(mat) + suffix + r"(?!\w)"
    return bool(re.search(pattern, text))


def material_is_supported(material: str, passage: str) -> bool:
    """Match material names in research content only, excluding metadata and titles."""
    mat = normalize(material)
    if not mat:
        return False
    research_content = _strip_non_research_lines(passage)
    return _contains_material_phrase(research_content, mat)


def assess_passage_relevance(
    material: str,
    passage: str,
    document_title: str | None = None,
    base_score: float = 0.0,
) -> tuple[bool, float]:
    """Assess relevance using abstract/research content and document title.

    Title-only matches where the material is absent from the research content
    (abstract/body) are rejected as unrelated. When the research content
    supports the material, title alignment contributes to ranking score.
    """
    if not material_is_supported(material, passage):
        return False, 0.0

    score = float(base_score)
    if document_title and _contains_material_phrase(normalize(document_title), material):
        score = round(score + 0.05, 4)
    return True, round(score, 4)


def get_evidence_level(
    passage: str,
    document_evidence_level: str | None = None,
) -> str:
    """Return document-level evidence classification so all chunks inherit the same level."""
    if document_evidence_level:
        classified = classify_document_evidence_level(document_evidence_level, passage)
        if classified != "Full-text status not established":
            return classified
        # Preserve explicit document-level label when not abstract-only
        if "abstract" in document_evidence_level.lower():
            return "Abstract-only; full text not established"
        return document_evidence_level

    return classify_document_evidence_level(None, passage)


def load_catalogue(catalogue_path: Path = CATALOGUE_FILE) -> pd.DataFrame:
    if not catalogue_path.exists():
        raise FileNotFoundError(f"Material catalogue not found: {catalogue_path}")

    catalogue = pd.read_csv(catalogue_path)
    required = ["material", "category"]
    missing = [column for column in required if column not in catalogue.columns]
    if missing:
        raise ValueError(f"Catalogue is missing columns: {missing}")

    return catalogue


def build_research_index(
    literature_dir: Path | None = None,
) -> tuple[ResearchEvidenceIndex, list[Any], list[Any]]:
    kwargs = {"literature_dir": literature_dir} if literature_dir is not None else {}
    documents, chunks = ingest_literature_directories(**kwargs)
    index = ResearchEvidenceIndex(documents=documents, chunks=chunks)
    return index, documents, chunks


def extract_material_evidence(
    material: str,
    category: str,
    index: ResearchEvidenceIndex,
) -> dict[str, Any]:
    """Retrieve evidence separately for each scientific dimension."""
    material_results: list[dict[str, Any]] = []

    for dimension, keywords in RESEARCH_DIMENSIONS.items():
        query = f"{material} {keywords}"

        result = query_research_evidence(
            index=index,
            query=query,
            top_k=5,
            min_score=0.05,
            use_gemini=False,
        )

        matched: list[dict[str, Any]] = []
        for item in result.evidence_items:
            passage = item.supporting_passage
            is_relevant, combined_score = assess_passage_relevance(
                material=material,
                passage=passage,
                document_title=item.document_title,
                base_score=item.relevance_score,
            )
            if not is_relevant:
                continue

            evidence_level = get_evidence_level(
                passage,
                document_evidence_level=item.evidence_level,
            )

            matched.append({
                "provenance": item.provenance_tag,
                "evidence_level": evidence_level,
                "document_title": item.document_title or item.source_document,
                "doi": item.doi,
                "authors": item.authors,
                "year": item.year,
                "source_info": item.source_info,
                "finding": item.finding,
                "source_document": item.source_document,
                "page_number": item.page_number,
                "supporting_passage": passage,
                "relevance_score": combined_score,
                "tfidf_score": item.relevance_score,
                "limitations": item.limitations_or_uncertainty,
            })

        matched.sort(key=lambda entry: entry["relevance_score"], reverse=True)

        material_results.append({
            "dimension": dimension,
            "query": query,
            "evidence_status": (
                "Evidence retrieved; source verification required"
                if matched
                else "No matching evidence found in current corpus"
            ),
            "evidence_count": len(matched),
            "evidence": matched,
        })

    total_evidence = sum(item["evidence_count"] for item in material_results)

    return {
        "material": material,
        "category": category,
        "overall_evidence_status": (
            "Research evidence retrieved; verification required"
            if total_evidence
            else "Evidence not available in current corpus"
        ),
        "total_evidence_items": total_evidence,
        "research_dimensions": material_results,
        "interpretation_limitations": [
            "Retrieved passages are source evidence, not independently "
            "verified scientific conclusions.",
            "Abstract-only sources cannot establish full experimental "
            "methods or results.",
            "Full-text status is not assumed unless explicitly established.",
            "Missing evidence must not be interpreted as absence "
            "of scientific research.",
            "Findings must not be transferred between different "
            "waste materials without supporting evidence.",
            "TF-IDF retrieval identifies candidate passages and does "
            "not establish scientific validity.",
            "Repeated passages from one source are not independent "
            "research studies.",
            "AI-generated interpretation is not included in this "
            "retrieval-only extraction stage.",
        ],
    }


def build_extraction_report(
    catalogue_path: Path = CATALOGUE_FILE,
    literature_dir: Path | None = None,
    output_json: Path = OUTPUT_JSON,
    output_csv: Path = OUTPUT_CSV,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Build evidence reports for every catalogue material."""
    catalogue = load_catalogue(catalogue_path=catalogue_path)
    index, documents, chunks = build_research_index(literature_dir=literature_dir)

    all_results: list[dict[str, Any]] = []
    for row in catalogue.to_dict(orient="records"):
        material = str(row["material"]).strip()
        category = str(row["category"]).strip()
        result = extract_material_evidence(
            material=material,
            category=category,
            index=index,
        )
        all_results.append(result)

    report = {
        "project": "AI-Driven Food and Agricultural Waste Valorisation",
        "engine": "Material-centred research evidence retrieval",
        "retrieval_method": (
            "TF-IDF retrieval over research content with title + abstract relevance "
            "assessment; retrieval metadata and boilerplate excluded"
        ),
        "materials_analysed": len(all_results),
        "source_documents": len(documents),
        "searchable_chunks": len(chunks),
        "materials_with_evidence": sum(
            item["total_evidence_items"] > 0 for item in all_results
        ),
        "materials_without_matching_evidence": sum(
            item["total_evidence_items"] == 0 for item in all_results
        ),
        "results": all_results,
    }

    if save_outputs:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_csv.parent.mkdir(parents=True, exist_ok=True)

        with open(output_json, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        flat_rows: list[dict[str, Any]] = []
        for material_result in all_results:
            for dimension_result in material_result["research_dimensions"]:
                if not dimension_result["evidence"]:
                    flat_rows.append({
                        "material": material_result["material"],
                        "category": material_result["category"],
                        "dimension": dimension_result["dimension"],
                        "evidence_status": dimension_result["evidence_status"],
                        "document_title": "",
                        "doi": "",
                        "authors": "",
                        "year": "",
                        "source_info": "",
                        "source_document": "",
                        "evidence_level": "",
                        "page_number": "",
                        "finding": "",
                        "supporting_passage": "",
                        "relevance_score": "",
                    })
                    continue

                for evidence in dimension_result["evidence"]:
                    flat_rows.append({
                        "material": material_result["material"],
                        "category": material_result["category"],
                        "dimension": dimension_result["dimension"],
                        "evidence_status": dimension_result["evidence_status"],
                        "document_title": evidence["document_title"],
                        "doi": evidence["doi"] or "",
                        "authors": evidence["authors"] or "",
                        "year": evidence["year"] or "",
                        "source_info": evidence["source_info"] or "",
                        "source_document": evidence["source_document"],
                        "evidence_level": evidence["evidence_level"],
                        "page_number": evidence["page_number"],
                        "finding": evidence["finding"],
                        "supporting_passage": evidence["supporting_passage"],
                        "relevance_score": evidence["relevance_score"],
                    })

        pd.DataFrame(flat_rows).to_csv(output_csv, index=False)

    return report


if __name__ == "__main__":
    summary = build_extraction_report()
    print(
        f"Extraction complete: {summary['materials_analysed']} materials, "
        f"{summary['materials_with_evidence']} with evidence."
    )
