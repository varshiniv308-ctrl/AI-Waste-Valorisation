"""Dynamic research discovery for food and agricultural waste.

Sources:
- OpenAlex
- Crossref

Discovers scholarly records, merges duplicates (by normalized DOI and title),
applies material-specific title + abstract relevance screening, and saves
traceable research reports.

Abstracts are exported separately for abstract-level RAG retrieval.
This module does not claim to verify peer review status, promise unrestricted
full-text access, or scrape publisher sites.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports"
LITERATURE_DIR = ROOT / "data" / "literature" / "discovered"
CATALOGUE_FILE = REPORT_DIR / "waste_material_catalogue.csv"

OPENALEX_URL = "https://api.openalex.org/works"
CROSSREF_URL = "https://api.crossref.org/works"

HEADERS = {
    "User-Agent": "AI-Waste-Valorisation-Research/1.0 (mailto:research@example.org)"
}

TIMEOUT = 30

OUTPUT_COLUMNS = [
    "material",
    "title",
    "authors",
    "year",
    "source",
    "journal",
    "doi",
    "publication_type",
    "abstract",
    "evidence_access",
    "evidence_level",
    "doi_status",
    "open_access",
    "full_text_url",
    "full_text_status",
    "landing_page",
    "relevance_score",
]

DOMAIN_TERMS = [
    "valorization",
    "valorisation",
    "waste",
    "biomass",
    "residue",
    "residues",
    "by-product",
    "byproduct",
    "hydrochar",
    "biochar",
    "bio-oil",
    "biocrude",
    "nanoparticle",
    "nanoparticles",
    "nanotechnology",
    "nanosilica",
    "adsorption",
    "recovery",
    "conversion",
    "pyrolysis",
    "hydrothermal",
    "fermentation",
    "gasification",
    "silica",
    "lignin",
    "cellulose",
    "hemicellulose",
    "lactic acid",
    "ethanol",
    "syngas",
    "compost",
    "digestate",
    "extraction",
    "feedstock",
]


def clean_text(value: Any) -> str:
    """Normalize text and unescape HTML entities without altering meaning."""
    if value is None:
        return ""
    text = html.unescape(str(value))
    return re.sub(r"\s+", " ", text).strip()


def normalize_doi(doi: Any) -> str:
    """Normalize DOI strings by stripping resolver URL prefixes and case."""
    cleaned = clean_text(doi).lower()
    if not cleaned:
        return ""
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned)
    cleaned = re.sub(r"^doi:\s*", "", cleaned)
    return cleaned.strip("/")


def normalize_title(title: Any) -> str:
    """Create a normalized title key for duplicate detection."""
    return re.sub(r"[^a-z0-9]", "", clean_text(title).lower())


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct an OpenAlex abstract from its word-position index."""
    if not inverted_index:
        return ""

    words: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    return clean_text(" ".join(words[i] for i in sorted(words)))


def _contains_material(text: str, material: str) -> bool:
    """Match material phrase with word boundaries (allowing optional plural 's')."""
    mat = clean_text(material).lower()
    if not mat:
        return False
    haystack = clean_text(text).lower()
    if not haystack:
        return False
    suffix = "s?" if len(mat) >= 4 and not mat.endswith("s") else ""
    pattern = r"(?<!\w)" + re.escape(mat) + suffix + r"(?!\w)"
    return bool(re.search(pattern, haystack))


def search_openalex(material: str, max_results: int = 10) -> tuple[list[dict[str, Any]], str | None]:
    """Retrieve scholarly work metadata from OpenAlex."""
    try:
        response = requests.get(
            OPENALEX_URL,
            params={
                "search": material,
                "per-page": max_results,
                "sort": "relevance_score:desc",
            },
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        response.raise_for_status()

        results = response.json().get("results", [])
        papers: list[dict[str, Any]] = []

        for item in results:
            title = clean_text(item.get("title"))
            if not title:
                continue

            authors = [
                clean_text((author.get("author") or {}).get("display_name", ""))
                for author in (item.get("authorships") or [])
            ]

            open_access = item.get("open_access") or {}
            primary_location = item.get("primary_location") or {}
            source_info = primary_location.get("source") or {}

            landing_page = clean_text(
                primary_location.get("landing_page_url")
                or item.get("id")
                or ""
            )

            doi_norm = normalize_doi(item.get("doi"))

            papers.append({
                "title": title,
                "authors": "; ".join(filter(None, authors)),
                "year": item.get("publication_year"),
                "source": "OpenAlex",
                "doi": doi_norm or clean_text(item.get("doi")),
                "publication_type": clean_text(item.get("type")),
                "abstract": reconstruct_abstract(item.get("abstract_inverted_index")),
                "open_access": bool(open_access.get("is_oa", False)),
                "full_text_url": clean_text(
                    open_access.get("oa_url")
                    or primary_location.get("pdf_url")
                    or ""
                ),
                "landing_page": landing_page,
                "journal": clean_text(source_info.get("display_name")),
            })

        return papers, None

    except Exception as exc:
        return [], f"OpenAlex error: {exc}"


def search_crossref(material: str, max_results: int = 10) -> tuple[list[dict[str, Any]], str | None]:
    """Retrieve scholarly metadata from Crossref."""
    try:
        response = requests.get(
            CROSSREF_URL,
            params={
                "query.bibliographic": material,
                "rows": max_results,
                "select": (
                    "title,author,published,DOI,type,abstract,"
                    "URL,container-title"
                ),
            },
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        response.raise_for_status()

        items = response.json().get("message", {}).get("items", [])
        papers: list[dict[str, Any]] = []

        for item in items:
            title_list = item.get("title") or []
            title = clean_text(title_list[0] if title_list else "")
            if not title:
                continue

            author_names: list[str] = []
            for author in (item.get("author") or []):
                name = " ".join(
                    filter(
                        None,
                        [
                            clean_text(author.get("given", "")),
                            clean_text(author.get("family", "")),
                        ],
                    )
                )
                if name:
                    author_names.append(name)

            published = (item.get("published") or {}).get("date-parts", [[]])
            year = published[0][0] if published and published[0] else None

            raw_abs = re.sub(r"<[^>]+>", " ", item.get("abstract", "") or "")
            abstract = clean_text(raw_abs)
            abstract = re.sub(r"^Abstract[:\s]+", "", abstract, flags=re.IGNORECASE).strip()

            container = item.get("container-title") or []
            doi_norm = normalize_doi(item.get("DOI"))

            papers.append({
                "title": title,
                "authors": "; ".join(author_names),
                "year": year,
                "source": "Crossref",
                "doi": doi_norm or clean_text(item.get("DOI")),
                "publication_type": clean_text(item.get("type")),
                "abstract": abstract,
                "open_access": False,
                "full_text_url": "",
                "landing_page": clean_text(item.get("URL")),
                "journal": clean_text(container[0] if container else ""),
            })

        return papers, None

    except Exception as exc:
        return [], f"Crossref error: {exc}"


def material_match(paper: dict[str, Any], material: str) -> bool:
    """Assess relevance using title and abstract content.

    If an abstract is present, the searched material must appear in the abstract
    itself so unrelated abstracts whose titles happen to contain the material
    name are rejected. Metadata-only records (no abstract) require a title match
    and exclude figure/table component fragments.
    """
    title = clean_text(paper.get("title"))
    abstract = clean_text(paper.get("abstract"))
    pub_type = clean_text(paper.get("publication_type")).lower()

    if not title:
        return False
    if pub_type == "component" and not abstract:
        return False

    if abstract:
        return _contains_material(abstract, material)

    return _contains_material(title, material)


def relevance_score(paper: dict[str, Any], material: str) -> int:
    """Calculate a transparent lexical relevance score over title and abstract."""
    if not material_match(paper, material):
        return 0

    title = clean_text(paper.get("title"))
    abstract = clean_text(paper.get("abstract"))

    score = 10
    if _contains_material(title, material):
        score += 8
    if _contains_material(abstract, material):
        score += 10
        score += 3  # Prefer records carrying actual abstract text over metadata-only items

    combined_text = f"{title} {abstract}".lower()
    for term in DOMAIN_TERMS:
        if term in combined_text:
            score += 1

    return score


def merge_duplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge duplicate records using normalized DOI and normalized title."""
    merged: list[dict[str, Any]] = []
    by_doi: dict[str, int] = {}
    by_title: dict[str, int] = {}

    for paper in records:
        doi_key = normalize_doi(paper.get("doi"))
        title_key = normalize_title(paper.get("title"))

        if not doi_key and not title_key:
            continue

        existing_idx: int | None = None
        if doi_key and doi_key in by_doi:
            existing_idx = by_doi[doi_key]
        elif title_key and title_key in by_title:
            existing_idx = by_title[title_key]

        if existing_idx is None:
            record = paper.copy()
            if doi_key:
                record["doi"] = doi_key
            idx = len(merged)
            merged.append(record)
            if doi_key:
                by_doi[doi_key] = idx
            if title_key:
                by_title[title_key] = idx
            continue

        existing = merged[existing_idx]
        if doi_key and not existing.get("doi"):
            existing["doi"] = doi_key
            by_doi[doi_key] = existing_idx
        if title_key and title_key not in by_title:
            by_title[title_key] = existing_idx

        for field_name in [
            "abstract",
            "authors",
            "year",
            "doi",
            "full_text_url",
            "landing_page",
            "journal",
            "publication_type",
        ]:
            if not existing.get(field_name) and paper.get(field_name):
                existing[field_name] = (
                    doi_key if field_name == "doi" and doi_key else paper[field_name]
                )

        # Prefer longer/richer abstract if both exist
        if paper.get("abstract") and len(clean_text(paper.get("abstract"))) > len(clean_text(existing.get("abstract"))):
            existing["abstract"] = clean_text(paper.get("abstract"))

        sources = {s.strip() for s in clean_text(existing.get("source")).split(";") if s.strip()}
        sources.update(s.strip() for s in clean_text(paper.get("source")).split(";") if s.strip())
        existing["source"] = "; ".join(sorted(sources))

        existing["open_access"] = (
            existing.get("open_access") is True
            or paper.get("open_access") is True
        )

    return merged


def _annotate_evidence_record(paper: dict[str, Any], material: str, score: int) -> dict[str, Any]:
    """Attach explicit evidence-level and access-status disclaimers to a record."""
    annotated = paper.copy()
    has_abstract = bool(clean_text(annotated.get("abstract")))
    has_doi = bool(normalize_doi(annotated.get("doi")))
    has_oa_url = bool(clean_text(annotated.get("full_text_url")))

    annotated["material"] = material
    annotated["relevance_score"] = score
    annotated["evidence_access"] = "Abstract available" if has_abstract else "Metadata only"
    annotated["evidence_level"] = "ABSTRACT ONLY" if has_abstract else "METADATA ONLY"
    annotated["doi_status"] = (
        "DOI supplied; resolution not independently checked"
        if has_doi
        else "DOI unavailable"
    )
    annotated["full_text_status"] = (
        "Open-access URL reported by metadata; unrestricted access and full text not verified"
        if has_oa_url
        else "Full text not established"
    )
    return annotated


def export_abstracts_to_literature(
    papers: list[dict[str, Any]],
    output_dir: Path = LITERATURE_DIR,
) -> int:
    """Export abstract-only records as traceable Markdown documents.

    Metadata-only records without abstracts are never exported into the RAG corpus.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = 0

    for paper in papers:
        abstract = clean_text(paper.get("abstract"))
        if not abstract:
            continue

        title = clean_text(paper.get("title")) or "Untitled research"
        material = clean_text(paper.get("material")) or "Unspecified material"
        doi = clean_text(paper.get("doi"))
        authors = clean_text(paper.get("authors"))
        year = clean_text(paper.get("year"))
        source = clean_text(paper.get("source"))

        safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", title)[:75].strip("_") or "untitled"
        identifier = doi or f"{title}_{year}"
        identifier = re.sub(r"[^a-zA-Z0-9_-]+", "_", identifier)[-35:].strip("_") or "record"

        filename = f"{safe_title}_{identifier}.md"
        output_path = output_dir / filename

        content = f"""# {title}

**Material searched:** {material}

**Authors:** {authors or "Not available"}

**Year:** {year or "Not available"}

**Discovery source:** {source or "Not available"}

**Journal/source title:** {clean_text(paper.get("journal")) or "Not available"}

**DOI:** {doi or "Not available"}

**Publication type:** {clean_text(paper.get("publication_type")) or "Not established"}

**Evidence level:** ABSTRACT ONLY

**Full-text status:** {clean_text(paper.get("full_text_status")) or "Full text not established"}

**Landing page:** {clean_text(paper.get("landing_page")) or "Not available"}

## Abstract

{abstract}

## Evidence limitations

This document contains an abstract, not verified full text.
Any analysis based on this document must be labelled as abstract-level evidence.

Do not infer experimental methods, numerical results, or limitations
that are not explicitly stated in the abstract.

Peer-review status and full-text availability have not been independently
verified by this export.
"""
        output_path.write_text(content, encoding="utf-8")
        exported += 1

    return exported


def discover_research(
    material: str,
    max_results: int = 10,
    output_csv: Path | None = None,
    literature_dir: Path | None = None,
    save_outputs: bool = True,
    openalex_fn: Callable[[str, int], tuple[list[dict[str, Any]], str | None]] | None = None,
    crossref_fn: Callable[[str, int], tuple[list[dict[str, Any]], str | None]] | None = None,
) -> list[dict[str, Any]]:
    """Discover, merge, screen and optionally export research records for one material."""
    oa_search = openalex_fn or search_openalex
    cr_search = crossref_fn or search_crossref

    openalex_records, openalex_error = oa_search(material, max_results)
    crossref_records, crossref_error = cr_search(material, max_results)

    all_papers = list(openalex_records) + list(crossref_records)
    source_errors = [err for err in (openalex_error, crossref_error) if err]

    merged = merge_duplicate_records(all_papers)

    relevant: list[dict[str, Any]] = []
    for paper in merged:
        score = relevance_score(paper, material)
        if score <= 0:
            continue
        relevant.append(_annotate_evidence_record(paper, material, score))

    relevant.sort(key=lambda paper: paper["relevance_score"], reverse=True)

    if save_outputs:
        csv_path = output_csv or (REPORT_DIR / "research_discovery_results.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(relevant, columns=OUTPUT_COLUMNS).to_csv(csv_path, index=False)

        lit_dir = literature_dir or LITERATURE_DIR
        export_abstracts_to_literature(relevant, output_dir=lit_dir)

    if source_errors:
        for error in source_errors:
            print(f"[discovery warning] {material}: {error}")

    return relevant


def load_catalogue_materials(catalogue_path: Path = CATALOGUE_FILE) -> list[str]:
    """Load material names from the waste material catalogue CSV."""
    if not catalogue_path.exists():
        raise FileNotFoundError(f"Material catalogue not found: {catalogue_path}")
    df = pd.read_csv(catalogue_path)
    if "material" not in df.columns:
        raise ValueError("Material catalogue is missing the 'material' column.")
    materials = [clean_text(m) for m in df["material"].dropna().tolist()]
    return [m for m in materials if m]


def discover_batch_for_catalogue(
    materials: list[str] | None = None,
    catalogue_path: Path = CATALOGUE_FILE,
    max_results_per_material: int = 10,
    output_csv: Path | None = None,
    literature_dir: Path | None = None,
    save_outputs: bool = True,
    openalex_fn: Callable[[str, int], tuple[list[dict[str, Any]], str | None]] | None = None,
    crossref_fn: Callable[[str, int], tuple[list[dict[str, Any]], str | None]] | None = None,
) -> dict[str, Any]:
    """Run parameterised discovery across a list of materials or the full catalogue."""
    target_materials = (
        [clean_text(m) for m in materials if clean_text(m)]
        if materials is not None
        else load_catalogue_materials(catalogue_path)
    )

    oa_search = openalex_fn or search_openalex
    cr_search = crossref_fn or search_crossref

    all_relevant: list[dict[str, Any]] = []
    per_material_counts: dict[str, int] = {}
    source_errors: list[str] = []

    for mat in target_materials:
        oa_records, oa_err = oa_search(mat, max_results_per_material)
        cr_records, cr_err = cr_search(mat, max_results_per_material)
        if oa_err:
            source_errors.append(f"{mat}: {oa_err}")
        if cr_err:
            source_errors.append(f"{mat}: {cr_err}")

        merged = merge_duplicate_records(list(oa_records) + list(cr_records))
        mat_relevant: list[dict[str, Any]] = []
        for paper in merged:
            score = relevance_score(paper, mat)
            if score > 0:
                mat_relevant.append(_annotate_evidence_record(paper, mat, score))

        mat_relevant.sort(key=lambda p: p["relevance_score"], reverse=True)
        per_material_counts[mat] = len(mat_relevant)
        all_relevant.extend(mat_relevant)

    # Cross-batch deduplication while preserving material provenance
    deduped = merge_duplicate_records(all_relevant)
    # Re-associate best material label and score from all_relevant
    score_lookup: dict[str, tuple[str, int]] = {}
    for rec in all_relevant:
        key = normalize_doi(rec.get("doi")) or normalize_title(rec.get("title"))
        prev = score_lookup.get(key)
        if prev is None or rec["relevance_score"] > prev[1]:
            score_lookup[key] = (rec["material"], rec["relevance_score"])

    for rec in deduped:
        key = normalize_doi(rec.get("doi")) or normalize_title(rec.get("title"))
        best_mat, best_score = score_lookup.get(key, (rec.get("material", ""), rec.get("relevance_score", 0)))
        annotated = _annotate_evidence_record(rec, best_mat, best_score)
        rec.update(annotated)

    deduped.sort(key=lambda p: p.get("relevance_score", 0), reverse=True)

    exported_count = 0
    if save_outputs:
        csv_path = output_csv or (REPORT_DIR / "research_discovery_results.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(deduped, columns=OUTPUT_COLUMNS).to_csv(csv_path, index=False)

        lit_dir = literature_dir or LITERATURE_DIR
        exported_count = export_abstracts_to_literature(deduped, output_dir=lit_dir)

    abstract_count = sum(1 for r in deduped if r.get("evidence_access") == "Abstract available")
    metadata_count = len(deduped) - abstract_count

    return {
        "materials_searched": len(target_materials),
        "total_unique_records": len(deduped),
        "abstract_records": abstract_count,
        "metadata_only_records": metadata_count,
        "exported_abstract_files": exported_count,
        "per_material_counts": per_material_counts,
        "source_errors": source_errors,
        "records": deduped,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scholarly waste valorisation discovery (OpenAlex & Crossref).")
    parser.add_argument("--material", type=str, default=None, help="Single waste material to search.")
    parser.add_argument("--batch", action="store_true", help="Run batch discovery across waste material catalogue.")
    parser.add_argument("--max-results", type=int, default=10, help="Max results per source per material.")
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE_FILE, help="Path to catalogue CSV.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.batch:
        summary = discover_batch_for_catalogue(
            catalogue_path=args.catalogue,
            max_results_per_material=args.max_results,
        )
        print(
            f"Batch discovery complete: {summary['materials_searched']} materials, "
            f"{summary['total_unique_records']} unique records "
            f"({summary['abstract_records']} abstract-only, {summary['metadata_only_records']} metadata-only)."
        )
    else:
        target = args.material or "rice husk"
        found = discover_research(target, max_results=args.max_results)
        print(f"Discovery complete for '{target}': {len(found)} relevant records.")
