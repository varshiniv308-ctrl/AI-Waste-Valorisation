"""Research-grounded evidence retrieval and optional grounded AI interpretation.

Ingests local PDF, TXT, and Markdown documents (default ``data/literature/``),
extracts page-traceable text via ``pypdf`` without inventing missing content,
retrieves supporting passages via local TF-IDF (strictly separated from AI
interpretation), and provides an offline extractive fallback alongside optional
Gemini API synthesis when an API key is configured.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from waste_val.schemas import ProvenanceTag

SUPPORTED_DOC_SUFFIXES = {".pdf", ".txt", ".md"}

RESEARCH_THEMES: dict[str, dict[str, str]] = {
    "waste_characteristics": {
        "label": "Food & Agricultural Waste Characteristics",
        "keywords": "lignin cellulose hemicellulose proximate ultimate moisture ash volatile solids feedstock",
    },
    "hydrothermal_conversion": {
        "label": "Hydrothermal Liquefaction & Carbonisation",
        "keywords": "hydrothermal liquefaction carbonisation HTL HTC subcritical water reaction temperature residence time",
    },
    "fermentation_gasification": {
        "label": "Fermentation & Gasification",
        "keywords": "anaerobic fermentation carboxylic acids VFA HRT OLR steam gasification syngas hydrogen tar",
    },
    "valorisation_products": {
        "label": "Bio-oil, Biocrude, Hydrochar, Syngas & Products",
        "keywords": "bio-oil biocrude hydrochar biochar syngas hydrogen lactic acid ethanol carboxylic acids HHV",
    },
    "process_conditions_yields": {
        "label": "Process Conditions & Conversion Yields",
        "keywords": "yield wt% mass yield energy recovery carbon yield temperature pressure catalyst loading",
    },
    "nanotechnology_catalysis": {
        "label": "Nanotechnology, Nanocatalysts, Pretreatment & Recovery",
        "keywords": "nanoparticle nanocatalyst carbon nanospheres Fe3O4 TiO2 immobilization pretreatment adsorption recovery",
    },
    "machine_learning_applications": {
        "label": "Machine Learning in Waste Valorisation",
        "keywords": "machine learning random forest gradient boosting cross-validation feature importance prediction",
    },
    "limitations_future_directions": {
        "label": "Research Limitations & Future Directions",
        "keywords": "limitation uncertainty mass balance closure scale-up repeatability future work challenges",
    },
}


@dataclass(frozen=True)
class IngestedDocument:
    """Audit record for one discovered research document."""

    filename: str
    relative_path: str
    file_type: str
    status: str  # "ok", "partial_scanned", "scanned_or_empty", "empty", "unreadable"
    total_pages: int | None
    readable_pages: int | None
    empty_pages: list[int] = field(default_factory=list)
    total_characters: int = 0
    error_message: str | None = None
    title: str | None = None
    authors: str | None = None
    year: str | None = None
    doi: str | None = None
    source_info: str | None = None
    evidence_level: str = "Full-text status not established"
    full_text_status: str | None = None


@dataclass(frozen=True)
class DocumentChunk:
    """Traceable text segment linked back to its source document and page."""

    chunk_id: str
    source_filename: str
    source_path: str
    file_type: str
    page_number: int | None
    chunk_index_on_page: int
    text: str
    document_title: str | None = None
    doi: str | None = None
    authors: str | None = None
    year: str | None = None
    source_info: str | None = None
    evidence_level: str = "Full-text status not established"


@dataclass(frozen=True)
class EvidenceItem:
    """Single retrieved research evidence unit with explicit attribution and caveats."""

    provenance_tag: str
    finding: str
    source_document: str
    page_number: int | None
    supporting_passage: str
    relevance_score: float
    limitations_or_uncertainty: str
    document_title: str | None = None
    doi: str | None = None
    authors: str | None = None
    year: str | None = None
    source_info: str | None = None
    evidence_level: str = "Full-text status not established"


@dataclass(frozen=True)
class AIInterpretation:
    """Separate AI/extractive synthesis layer distinct from TF-IDF retrieval."""

    provenance_tag: str
    mode: str  # "offline_extractive_fallback", "gemini_grounded", "insufficient_evidence"
    model_name: str | None
    summary: str
    cited_sources: list[str]
    uncertainty_disclaimer: str
    source_references: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceQueryResult:
    """Full structured output separating lexical TF-IDF retrieval from AI interpretation."""

    query: str
    retrieval_method: str
    corpus_document_count: int
    corpus_chunk_count: int
    evidence_items: list[EvidenceItem]
    interpretation: AIInterpretation
    ingestion_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return asdict(self)


def _split_words_into_chunks(text: str, chunk_words: int = 160, overlap_words: int = 35) -> list[str]:
    """Split text into overlapping word windows while preserving verbatim tokens."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    words = cleaned.split(" ")
    if len(words) <= chunk_words:
        return [cleaned]

    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks


def _extract_leading_finding(passage: str, query: str) -> str:
    """Extract the most query-relevant verbatim sentence as a concise finding lead."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
    if not sentences:
        return passage[:220]
    query_terms = {t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) > 2}
    if not query_terms:
        return sentences[0][:240]

    best_sent = sentences[0]
    best_hits = -1
    for sent in sentences:
        tokens = set(re.findall(r"[A-Za-z0-9_]+", sent.lower()))
        hits = len(query_terms.intersection(tokens))
        if hits > best_hits:
            best_hits = hits
            best_sent = sent
    return best_sent[:260]


METADATA_LINE_PREFIXES = (
    "material searched:",
    "search query:",
    "retrieval query:",
    "authors:",
    "year:",
    "discovery source:",
    "journal/source title:",
    "doi:",
    "publication type:",
    "evidence level:",
    "full-text status:",
    "landing page:",
    "retrieval method:",
    "relevance score:",
)

BOILERPLATE_LIMITATION_MARKERS = (
    "this document contains an abstract, not verified full text.",
    "any analysis based on this document must be labelled as abstract-level evidence.",
    "do not infer experimental methods, numerical results, or limitations",
    "that are not explicitly stated in the abstract.",
    "peer-review status and full-text availability have not been independently",
    "verified by this export.",
)


def _clean_meta_value(value: str | None) -> str | None:
    """Return stripped metadata string or None for placeholder values."""
    if not value:
        return None
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    if not cleaned or cleaned.lower() in {"not available", "not established", "none", "n/a"}:
        return None
    return cleaned


def _extract_markdown_field(raw_text: str, field_name: str) -> str | None:
    """Extract a ``**Field:** value`` metadata entry from Markdown text."""
    pattern = rf"^\*\*{re.escape(field_name)}:\*\*\s*(.+)$"
    match = re.search(pattern, raw_text, flags=re.IGNORECASE | re.MULTILINE)
    return _clean_meta_value(match.group(1)) if match else None


def classify_document_evidence_level(
    raw_evidence_label: str | None = None,
    document_text: str | None = None,
) -> str:
    """Classify document-level evidence status without ever upgrading abstract-only records."""
    label = (raw_evidence_label or "").lower()
    body = (document_text or "").lower()

    if "abstract only" in label or "abstract-only" in label or "abstract_only" in label:
        return "Abstract-only; full text not established"
    if "this document contains an abstract, not verified full text" in body:
        return "Abstract-only; full text not established"
    if ("full text verified" in label or "full-text verified" in label) and "not" not in label:
        return "Full-text verified"
    return "Full-text status not established"


def _strip_metadata_and_boilerplate(raw_text: str) -> str:
    """Remove retrieval metadata headers and export limitation boilerplate from text."""
    lines = raw_text.splitlines()
    kept: list[str] = []
    in_boilerplate_section = False

    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()

        if re.match(r"^##\s+evidence limitations\b", lower):
            in_boilerplate_section = True
            continue
        if in_boilerplate_section:
            if re.match(r"^#{1,6}\s+", stripped):
                in_boilerplate_section = False
            else:
                continue

        # Strip **Key:** Value metadata lines (common in exported discovery Markdown)
        plain_key = re.sub(r"^\*\*|\*\*$", "", stripped)
        plain_key = plain_key.replace(":**", ":").lower()
        if any(plain_key.startswith(prefix) for prefix in METADATA_LINE_PREFIXES):
            continue

        if any(marker in lower for marker in BOILERPLATE_LIMITATION_MARKERS):
            continue

        kept.append(line)

    return "\n".join(kept).strip()


def _parse_text_or_markdown_document(raw_text: str, filename: str) -> tuple[dict[str, str | None], str]:
    """Extract document metadata and clean research content for indexing."""
    title_match = re.search(r"^#\s+(.+)$", raw_text, flags=re.MULTILINE)
    title = _clean_meta_value(title_match.group(1)) if title_match else Path(filename).stem

    authors = _extract_markdown_field(raw_text, "Authors")
    year = _extract_markdown_field(raw_text, "Year")
    doi = _extract_markdown_field(raw_text, "DOI")
    journal = _extract_markdown_field(raw_text, "Journal/source title")
    discovery_source = _extract_markdown_field(raw_text, "Discovery source")
    raw_ev_level = _extract_markdown_field(raw_text, "Evidence level")
    full_text_status = _extract_markdown_field(raw_text, "Full-text status")

    evidence_level = classify_document_evidence_level(raw_ev_level, raw_text)
    source_info = journal or discovery_source

    # If this is a structured abstract export (has ## Abstract), index ONLY the research body
    # under ## Abstract (excluding title/metadata headers and ## Evidence limitations) so
    # title-only keyword collisions and disclaimer boilerplate never enter TF-IDF chunks.
    abstract_match = re.search(
        r"^##\s+Abstract\s*\n(.*?)(?=^##\s+|\Z)",
        raw_text,
        flags=re.DOTALL | re.MULTILINE | re.IGNORECASE,
    )
    if abstract_match:
        research_body = _strip_metadata_and_boilerplate(abstract_match.group(1))
    else:
        research_body = _strip_metadata_and_boilerplate(raw_text)

    meta = {
        "title": title,
        "authors": authors,
        "year": year,
        "doi": doi,
        "source_info": source_info,
        "evidence_level": evidence_level,
        "full_text_status": full_text_status,
    }
    return meta, research_body


def ingest_single_document(
    file_path: Path,
    base_dir: Path | None = None,
    chunk_words: int = 160,
    overlap_words: int = 35,
) -> tuple[IngestedDocument, list[DocumentChunk]]:
    """Extract text from a PDF, TXT, or Markdown file with page-level traceability."""
    rel_path = str(file_path.relative_to(base_dir)).replace("\\", "/") if base_dir else file_path.name
    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_DOC_SUFFIXES:
        raise ValueError(f"Unsupported document type '{suffix}' for {file_path}")

    if suffix in {".txt", ".md"}:
        try:
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return (
                IngestedDocument(
                    filename=file_path.name,
                    relative_path=rel_path,
                    file_type=suffix.lstrip("."),
                    status="unreadable",
                    total_pages=None,
                    readable_pages=None,
                    error_message=str(exc),
                ),
                [],
            )
        if not raw_text.strip():
            return (
                IngestedDocument(
                    filename=file_path.name,
                    relative_path=rel_path,
                    file_type=suffix.lstrip("."),
                    status="empty",
                    total_pages=None,
                    readable_pages=0,
                    total_characters=0,
                    error_message="Text document is empty or whitespace-only.",
                ),
                [],
            )
        doc_meta, research_content = _parse_text_or_markdown_document(raw_text, file_path.name)
        if not research_content.strip():
            return (
                IngestedDocument(
                    filename=file_path.name,
                    relative_path=rel_path,
                    file_type=suffix.lstrip("."),
                    status="empty",
                    total_pages=None,
                    readable_pages=0,
                    total_characters=0,
                    error_message="Document contains only metadata/boilerplate with no research content.",
                    title=doc_meta["title"],
                    authors=doc_meta["authors"],
                    year=doc_meta["year"],
                    doi=doc_meta["doi"],
                    source_info=doc_meta["source_info"],
                    evidence_level=doc_meta["evidence_level"] or "Full-text status not established",
                    full_text_status=doc_meta["full_text_status"],
                ),
                [],
            )

        piece_texts = _split_words_into_chunks(research_content, chunk_words=chunk_words, overlap_words=overlap_words)
        ev_level = doc_meta["evidence_level"] or "Full-text status not established"
        chunks = [
            DocumentChunk(
                chunk_id=f"{rel_path}#c{idx}",
                source_filename=file_path.name,
                source_path=rel_path,
                file_type=suffix.lstrip("."),
                page_number=None,
                chunk_index_on_page=idx,
                text=txt,
                document_title=doc_meta["title"],
                doi=doc_meta["doi"],
                authors=doc_meta["authors"],
                year=doc_meta["year"],
                source_info=doc_meta["source_info"],
                evidence_level=ev_level,
            )
            for idx, txt in enumerate(piece_texts)
        ]
        return (
            IngestedDocument(
                filename=file_path.name,
                relative_path=rel_path,
                file_type=suffix.lstrip("."),
                status="ok",
                total_pages=None,
                readable_pages=1,
                total_characters=len(research_content),
                title=doc_meta["title"],
                authors=doc_meta["authors"],
                year=doc_meta["year"],
                doi=doc_meta["doi"],
                source_info=doc_meta["source_info"],
                evidence_level=ev_level,
                full_text_status=doc_meta["full_text_status"],
            ),
            chunks,
        )

    # PDF ingestion via pypdf
    try:
        reader = PdfReader(str(file_path))
        pdf_evidence_level = "Full-text status not established"

        if getattr(reader, "is_encrypted", False):
            return (
                IngestedDocument(
                    filename=file_path.name,
                    relative_path=rel_path,
                    file_type="pdf",
                    status="unreadable",
                    total_pages=len(reader.pages),
                    readable_pages=0,
                    error_message="PDF is encrypted and cannot be read without decryption.",
                    title=file_path.stem,
                    evidence_level=pdf_evidence_level,
                ),
                [],
            )

        pdf_title = file_path.stem
        pdf_authors = None
        try:
            pdf_meta = getattr(reader, "metadata", None) or {}
            pdf_title = (
                _clean_meta_value(
                    getattr(pdf_meta, "title", None)
                    or (pdf_meta.get("/Title") if isinstance(pdf_meta, dict) else None)
                )
                or file_path.stem
            )
            pdf_authors = _clean_meta_value(
                getattr(pdf_meta, "author", None)
                or (pdf_meta.get("/Author") if isinstance(pdf_meta, dict) else None)
            )
        except Exception:
            pass
        total_pages = len(reader.pages)
        chunks: list[DocumentChunk] = []
        empty_pages: list[int] = []
        total_chars = 0
        readable_pages = 0

        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if not page_text.strip():
                empty_pages.append(page_idx)
                continue
            readable_pages += 1
            total_chars += len(page_text)
            for c_idx, txt in enumerate(
                _split_words_into_chunks(page_text, chunk_words=chunk_words, overlap_words=overlap_words)
            ):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rel_path}#p{page_idx}c{c_idx}",
                        source_filename=file_path.name,
                        source_path=rel_path,
                        file_type="pdf",
                        page_number=page_idx,
                        chunk_index_on_page=c_idx,
                        text=txt,
                        document_title=pdf_title,
                        authors=pdf_authors,
                        evidence_level=pdf_evidence_level,
                    )
                )

        if readable_pages == 0:
            status = "scanned_or_empty"
            err = "No extractable text found in PDF (possibly scanned images or empty)."
        elif empty_pages:
            status = "partial_scanned"
            err = f"Pages with no extractable text: {empty_pages[:10]}."
        else:
            status = "ok"
            err = None

        return (
            IngestedDocument(
                filename=file_path.name,
                relative_path=rel_path,
                file_type="pdf",
                status=status,
                total_pages=total_pages,
                readable_pages=readable_pages,
                empty_pages=empty_pages,
                total_characters=total_chars,
                error_message=err,
                title=pdf_title,
                authors=pdf_authors,
                evidence_level=pdf_evidence_level,
            ),
            chunks,
        )
    except Exception as exc:
        return (
            IngestedDocument(
                filename=file_path.name,
                relative_path=rel_path,
                file_type="pdf",
                status="unreadable",
                total_pages=None,
                readable_pages=0,
                error_message=f"Failed to read PDF: {exc}",
            ),
            [],
        )


def ingest_literature_directories(
    literature_dir: Path = Path("data/literature"),
    extra_dirs: list[Path] | None = None,
    chunk_words: int = 160,
    overlap_words: int = 35,
) -> tuple[list[IngestedDocument], list[DocumentChunk]]:
    """Discover and ingest all supported research documents from local directories."""
    search_roots = [literature_dir] + list(extra_dirs or [])
    docs: list[IngestedDocument] = []
    chunks: list[DocumentChunk] = []
    seen_paths: set[Path] = set()

    for root in search_roots:
        if not root.exists():
            continue
        files = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_DOC_SUFFIXES and not p.name.startswith(".")
        )
        for fp in files:
            resolved = fp.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            doc_rec, doc_chunks = ingest_single_document(
                fp, base_dir=root, chunk_words=chunk_words, overlap_words=overlap_words
            )
            docs.append(doc_rec)
            chunks.extend(doc_chunks)

    return docs, chunks


class ResearchEvidenceIndex:
    """Local TF-IDF retrieval engine strictly separated from AI interpretation."""

    def __init__(self, documents: list[IngestedDocument], chunks: list[DocumentChunk]) -> None:
        self.documents = documents
        self.chunks = chunks
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None
        if self.chunks:
            # Handle minimal vocabularies cleanly (token_pattern allows >=2 chars)
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                token_pattern=r"(?u)\b[A-Za-z0-9][A-Za-z0-9_\-]+\b",
            )
            try:
                self._matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])
            except ValueError:
                # Fallback if all tokens were stop words
                self._vectorizer = TfidfVectorizer(ngram_range=(1, 1), stop_words=None)
                try:
                    self._matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])
                except ValueError:
                    self._vectorizer = None
                    self._matrix = None

    @classmethod
    def from_directories(
        cls,
        literature_dir: Path = Path("data/literature"),
        extra_dirs: list[Path] | None = None,
        chunk_words: int = 160,
        overlap_words: int = 35,
    ) -> ResearchEvidenceIndex:
        """Build a TF-IDF index from local literature directories."""
        docs, chunks = ingest_literature_directories(
            literature_dir=literature_dir,
            extra_dirs=extra_dirs,
            chunk_words=chunk_words,
            overlap_words=overlap_words,
        )
        return cls(documents=docs, chunks=chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
        theme_key: str | None = None,
    ) -> list[EvidenceItem]:
        """Retrieve ranked verbatim passages matching the query (no generative AI)."""
        if not self.chunks or self._vectorizer is None or self._matrix is None:
            return []
        effective_query = query.strip()
        if theme_key and theme_key in RESEARCH_THEMES:
            effective_query = f"{effective_query} {RESEARCH_THEMES[theme_key]['keywords']}".strip()
        if not effective_query:
            return []

        q_vec = self._vectorizer.transform([effective_query])
        if q_vec.nnz == 0:
            return []

        scores = cosine_similarity(q_vec, self._matrix).ravel()
        ranked_idx = np.argsort(scores)[::-1]

        doc_map = {d.relative_path: d for d in self.documents}
        items: list[EvidenceItem] = []
        for idx in ranked_idx:
            score = float(scores[idx])
            if score < min_score:
                break
            chunk = self.chunks[int(idx)]
            doc_info = doc_map.get(chunk.source_path)
            doc_title = chunk.document_title or (doc_info.title if doc_info else None) or chunk.source_filename
            doc_doi = chunk.doi or (doc_info.doi if doc_info else None)
            doc_authors = chunk.authors or (doc_info.authors if doc_info else None)
            doc_year = chunk.year or (doc_info.year if doc_info else None)
            doc_source_info = chunk.source_info or (doc_info.source_info if doc_info else None)
            doc_ev_level = (doc_info.evidence_level if doc_info else None) or chunk.evidence_level

            caveats = [
                "Retrieved via TF-IDF lexical similarity only; verify experimental context and units in the original paper."
            ]
            if doc_ev_level == "Abstract-only; full text not established":
                caveats.append("Abstract-only evidence; full experimental methods and complete results are not verified.")
            if doc_info and doc_info.status == "partial_scanned":
                caveats.append(f"Source PDF has unreadable/scanned pages ({len(doc_info.empty_pages)} page(s) empty).")
            if chunk.page_number is None:
                caveats.append("Plain text/Markdown source has no PDF page numbers.")

            items.append(
                EvidenceItem(
                    provenance_tag=ProvenanceTag.PUBLISHED_RESEARCH.value,
                    finding=_extract_leading_finding(chunk.text, query),
                    source_document=chunk.source_filename,
                    page_number=chunk.page_number,
                    supporting_passage=chunk.text,
                    relevance_score=round(score, 4),
                    limitations_or_uncertainty=" ".join(caveats),
                    document_title=doc_title,
                    doi=doc_doi,
                    authors=doc_authors,
                    year=doc_year,
                    source_info=doc_source_info,
                    evidence_level=doc_ev_level,
                )
            )
            if len(items) >= top_k:
                break
        return items


def _format_citation(item: EvidenceItem) -> str:
    if item.page_number is not None:
        return f"[{item.source_document}, p. {item.page_number}]"
    return f"[{item.source_document}]"


def _build_source_references(items: list[EvidenceItem]) -> list[dict[str, Any]]:
    """Build deduplicated source-linked reference records including title, DOI, and evidence level."""
    refs: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None]] = set()
    for item in items:
        key = (item.source_document, item.page_number)
        if key in seen:
            continue
        seen.add(key)
        refs.append({
            "citation": _format_citation(item),
            "source_document": item.source_document,
            "document_title": item.document_title or item.source_document,
            "doi": item.doi,
            "authors": item.authors,
            "year": item.year,
            "source_info": item.source_info,
            "page_number": item.page_number,
            "evidence_level": item.evidence_level,
        })
    return refs


def _build_extractive_fallback(query: str, items: list[EvidenceItem], reason_prefix: str = "") -> AIInterpretation:
    """Construct a deterministic extractive synthesis strictly from retrieved passages."""
    if not items:
        return AIInterpretation(
            provenance_tag=ProvenanceTag.AI_INTERPRETATION.value,
            mode="insufficient_evidence",
            model_name=None,
            summary=(
                "Insufficient evidence in the indexed local literature to answer this query. "
                "No supporting passages met the relevance threshold, and no claims or citations were generated."
            ),
            cited_sources=[],
            uncertainty_disclaimer=(
                "Empty retrieval result. Add relevant primary research documents or refine keywords; "
                "the system will not fabricate findings."
            ),
            source_references=[],
        )

    citations = []
    bullets = []
    for item in items:
        cite = _format_citation(item)
        if cite not in citations:
            citations.append(cite)
        title_label = item.document_title or item.source_document
        doi_label = item.doi or "DOI unavailable"
        bullets.append(
            f"- {cite} (Title: {title_label} | DOI: {doi_label} | Evidence level: {item.evidence_level} "
            f"| score={item.relevance_score:.3f}): \"{item.finding}\""
        )

    header = (
        f"Offline extractive summary of {len(items)} retrieved passage(s) for query '{query}' "
        f"(no generative AI model invoked):"
    )
    if reason_prefix:
        header = f"{reason_prefix} {header}"

    return AIInterpretation(
        provenance_tag=ProvenanceTag.AI_INTERPRETATION.value,
        mode="offline_extractive_fallback",
        model_name=None,
        summary=header + "\n" + "\n".join(bullets),
        cited_sources=citations,
        uncertainty_disclaimer=(
            "Extractive fallback quotes retrieved passages verbatim without independent scientific reasoning. "
            "Verify experimental boundary conditions, units, and applicability in each cited document."
        ),
        source_references=_build_source_references(items),
    )


def _call_gemini_grounded(
    query: str,
    items: list[EvidenceItem],
    api_key: str,
    model_name: str,
) -> str:
    """Invoke Gemini API strictly grounded in retrieved passages (never called on empty retrieval)."""
    from google import genai  # imported lazily so offline mode has zero dependency on API availability

    context_blocks = []
    for idx, item in enumerate(items, start=1):
        cite = _format_citation(item)
        title_label = item.document_title or item.source_document
        doi_label = item.doi or "DOI unavailable"
        context_blocks.append(
            f"Passage {idx} {cite} (Title: {title_label} | DOI: {doi_label} | "
            f"Evidence level: {item.evidence_level} | TF-IDF score={item.relevance_score:.3f}):\n"
            f"{item.supporting_passage}"
        )

    prompt = (
        "You are a scientific research assistant analyzing food and agricultural waste valorisation.\n"
        "STRICT RULES:\n"
        "1. Base every factual claim ONLY on the retrieved passages below.\n"
        "2. Attach the exact source citation (e.g., [filename.pdf, p. 3]), document title, DOI (if available), "
        "and evidence level after evidence-based statements.\n"
        "3. Do NOT extrapolate beyond what the passages state, do NOT invent citations, numbers, or nanotechnology claims.\n"
        "4. Explicitly state any gaps or limitations in the retrieved evidence (including abstract-only status).\n\n"
        f"USER QUERY: {query}\n\n"
        "RETRIEVED PASSAGES:\n" + "\n\n".join(context_blocks)
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model_name, contents=prompt)
    text = getattr(response, "text", None)
    if not text or not str(text).strip():
        raise RuntimeError("Gemini returned an empty response.")
    return str(text).strip()


def query_research_evidence(
    index: ResearchEvidenceIndex,
    query: str,
    top_k: int = 5,
    min_score: float = 0.05,
    theme_key: str | None = None,
    use_gemini: bool = True,
    gemini_model: str | None = None,
    gemini_fn: Callable[[str, list[EvidenceItem], str, str], str] | None = None,
) -> EvidenceQueryResult:
    """Execute TF-IDF passage retrieval and separate grounded interpretation."""
    passages = index.retrieve(query=query, top_k=top_k, min_score=min_score, theme_key=theme_key)

    ingestion_warnings = [
        f"{d.filename} [{d.status}]: {d.error_message}"
        for d in index.documents
        if d.status != "ok" and d.error_message
    ]

    if not passages:
        interpretation = _build_extractive_fallback(query, passages)
    else:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        model = gemini_model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        if use_gemini and api_key:
            try:
                fn = gemini_fn or _call_gemini_grounded
                text = fn(query, passages, api_key, model)
                citations = []
                for item in passages:
                    c = _format_citation(item)
                    if c not in citations:
                        citations.append(c)
                interpretation = AIInterpretation(
                    provenance_tag=ProvenanceTag.AI_INTERPRETATION.value,
                    mode="gemini_grounded",
                    model_name=model,
                    summary=text,
                    cited_sources=citations,
                    uncertainty_disclaimer=(
                        "AI-generated interpretation grounded in retrieved passages. Generative models can "
                        "misstate nuance or omit caveats; verify all claims against the cited source passages."
                    ),
                    source_references=_build_source_references(passages),
                )
            except Exception as exc:
                # Never expose api_key in error messages
                safe_err = str(exc).replace(api_key, "[REDACTED]")
                interpretation = _build_extractive_fallback(
                    query,
                    passages,
                    reason_prefix=f"Gemini interpretation unavailable ({safe_err}); using extractive fallback.",
                )
        else:
            interpretation = _build_extractive_fallback(query, passages)

    return EvidenceQueryResult(
        query=query,
        retrieval_method="TF-IDF lexical passage retrieval (non-generative)",
        corpus_document_count=len(index.documents),
        corpus_chunk_count=len(index.chunks),
        evidence_items=passages,
        interpretation=interpretation,
        ingestion_warnings=ingestion_warnings,
    )
