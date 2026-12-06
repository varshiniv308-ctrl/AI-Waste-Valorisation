"""Synthetic unit tests for waste_val.research_rag."""

from __future__ import annotations

from pathlib import Path

from waste_val.research_rag import (
    RESEARCH_THEMES,
    ResearchEvidenceIndex,
    ingest_single_document,
    query_research_evidence,
)
from waste_val.schemas import ProvenanceTag


def _build_minimal_pdf(pages_text: list[str]) -> bytes:
    """Create a valid multi-page PDF with extractable Helvetica text per page."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for txt in pages_text:
        escaped = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if escaped:
            stream_data = f"BT /F1 11 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        else:
            stream_data = b""
        content_body = (
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )
        content_id = add_obj(content_body)
        page_body = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_body))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def test_pdf_and_text_ingestion_with_page_tracking_and_chunking(tmp_path: Path) -> None:
    # 2-page synthetic PDF
    pdf_path = tmp_path / "htl_nanocatalyst_study.pdf"
    page1 = (
        "Hydrothermal liquefaction of lignocellulosic agricultural waste at 320 C "
        "produced bio-oil yields of 34 wt% on a dry feedstock basis without catalyst."
    )
    page2 = (
        "Iron nanoparticles supported on carbon nanospheres Fe/CNSs acted as a "
        "heterogeneous nanocatalyst during hydrodeoxygenation, lowering oxygen content."
    )
    pdf_path.write_bytes(_build_minimal_pdf([page1, page2]))

    # Long markdown file (> 200 words) to verify overlapping chunk creation
    md_path = tmp_path / "fermentation_notes.md"
    repeated_words = " ".join(["anaerobic fermentation lactic acid chain elongation VFA"] * 45)
    md_path.write_text(f"# Fermentation Summary\n\n{repeated_words}\n", encoding="utf-8")

    index = ResearchEvidenceIndex.from_directories(
        literature_dir=tmp_path, chunk_words=60, overlap_words=15
    )

    assert len(index.documents) == 2
    assert len(index.chunks) >= 4  # 2 PDF pages + >=2 MD chunks

    res = query_research_evidence(
        index,
        query="Fe/CNSs nanocatalyst carbon nanospheres hydrodeoxygenation",
        top_k=3,
        use_gemini=False,
    )
    assert res.retrieval_method.startswith("TF-IDF")
    assert len(res.evidence_items) >= 1
    top = res.evidence_items[0]
    assert top.provenance_tag == ProvenanceTag.PUBLISHED_RESEARCH.value
    assert top.source_document == "htl_nanocatalyst_study.pdf"
    assert top.page_number == 2
    assert top.relevance_score > 0.1
    assert "Fe/CNSs" in top.supporting_passage
    assert res.interpretation.mode == "offline_extractive_fallback"
    assert "[htl_nanocatalyst_study.pdf, p. 2]" in res.interpretation.cited_sources


def test_empty_scanned_and_unreadable_documents_handled_transparently(tmp_path: Path) -> None:
    empty_txt = tmp_path / "empty_notes.txt"
    empty_txt.write_text("   \n\t  ", encoding="utf-8")

    scanned_pdf = tmp_path / "scanned_blank.pdf"
    scanned_pdf.write_bytes(_build_minimal_pdf(["", ""]))

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a real pdf binary header %%%")

    doc_empty, chunks_empty = ingest_single_document(empty_txt, base_dir=tmp_path)
    assert doc_empty.status == "empty"
    assert chunks_empty == []

    doc_scanned, chunks_scanned = ingest_single_document(scanned_pdf, base_dir=tmp_path)
    assert doc_scanned.status == "scanned_or_empty"
    assert doc_scanned.total_pages == 2
    assert doc_scanned.readable_pages == 0
    assert chunks_scanned == []

    doc_corrupt, chunks_corrupt = ingest_single_document(corrupt_pdf, base_dir=tmp_path)
    assert doc_corrupt.status == "unreadable"
    assert doc_corrupt.error_message is not None
    assert chunks_corrupt == []


def test_no_evidence_response_blocks_generation(tmp_path: Path, monkeypatch) -> None:
    txt = tmp_path / "gasification.txt"
    txt.write_text("Steam gasification of kitchen food waste at 800 C produces hydrogen-rich syngas.", encoding="utf-8")
    index = ResearchEvidenceIndex.from_directories(literature_dir=tmp_path)

    called = {"count": 0}

    def should_not_be_called(*args, **kwargs):
        called["count"] += 1
        return "Should never run"

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-12345")
    res = query_research_evidence(
        index,
        query="quantum superconductivity superconductor magnets",
        use_gemini=True,
        gemini_fn=should_not_be_called,
    )
    assert res.evidence_items == []
    assert res.interpretation.mode == "insufficient_evidence"
    assert res.interpretation.cited_sources == []
    assert called["count"] == 0


def test_gemini_grounded_mode_and_key_redaction_on_failure(tmp_path: Path, monkeypatch) -> None:
    doc = tmp_path / "biochar_hc.txt"
    doc.write_text(
        "Hydrothermal carbonisation (HTC) at 215 C for 12 h yielded 40% hydrochar with BET surface area 9.27 m2/g.",
        encoding="utf-8",
    )
    index = ResearchEvidenceIndex.from_directories(literature_dir=tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-KEY-98765")

    def fake_gemini(query, items, api_key, model_name):
        assert api_key == "SECRET-KEY-98765"
        return f"Based on [{items[0].source_document}], HTC at 215 C produced 40% hydrochar."

    res_ok = query_research_evidence(
        index,
        query="hydrochar yield BET surface area",
        theme_key="hydrothermal_conversion",
        use_gemini=True,
        gemini_fn=fake_gemini,
    )
    assert res_ok.interpretation.mode == "gemini_grounded"
    assert res_ok.interpretation.provenance_tag == ProvenanceTag.AI_INTERPRETATION.value
    assert "[biochar_hc.txt]" in res_ok.interpretation.cited_sources
    assert "SECRET-KEY-98765" not in res_ok.interpretation.summary
    assert "verify" in res_ok.interpretation.uncertainty_disclaimer.lower()

    def failing_gemini(query, items, api_key, model_name):
        raise RuntimeError(f"Auth failure using {api_key}")

    res_fail = query_research_evidence(
        index,
        query="hydrochar yield",
        use_gemini=True,
        gemini_fn=failing_gemini,
    )
    assert res_fail.interpretation.mode == "offline_extractive_fallback"
    assert "SECRET-KEY-98765" not in res_fail.interpretation.summary
    assert "[REDACTED]" in res_fail.interpretation.summary
    assert len(RESEARCH_THEMES) == 8


def test_structured_abstract_md_excludes_metadata_and_propagates_evidence_level(tmp_path: Path) -> None:
    abstract_body = " ".join(
        [
            "Rice husk contains amorphous silica that can be extracted using citric acid leaching.",
            "Characterization by SEM and XRD confirmed porous nanostructured silica particles.",
        ]
        * 12
    )
    md_path = tmp_path / "rice_husk_silica_abstract.md"
    md_path.write_text(
        f"""# Silica Extraction from Rice Husk

**Material searched:** rice husk

**Authors:** A. Researcher; B. Scientist

**Year:** 2024

**Discovery source:** OpenAlex

**Journal/source title:** Biomass Valorisation Journal

**DOI:** 10.1234/rh.2024.001

**Publication type:** article

**Evidence level:** ABSTRACT ONLY

**Full-text status:** Full text not established

**Landing page:** https://doi.org/10.1234/rh.2024.001

## Abstract

{abstract_body}

## Evidence limitations

This document contains an abstract, not verified full text.
Any analysis based on this document must be labelled as abstract-level evidence.
Do not infer experimental methods, numerical results, or limitations
that are not explicitly stated in the abstract.
""",
        encoding="utf-8",
    )

    doc, chunks = ingest_single_document(md_path, base_dir=tmp_path, chunk_words=40, overlap_words=10)
    assert doc.status == "ok"
    assert doc.title == "Silica Extraction from Rice Husk"
    assert doc.doi == "10.1234/rh.2024.001"
    assert doc.authors == "A. Researcher; B. Scientist"
    assert doc.year == "2024"
    assert doc.evidence_level == "Abstract-only; full text not established"
    assert len(chunks) >= 2

    # Every chunk (including later chunks) must inherit document-level evidence_level
    # and must NOT contain metadata headers or boilerplate disclaimer text.
    for chunk in chunks:
        assert chunk.evidence_level == "Abstract-only; full text not established"
        assert "**Material searched:**" not in chunk.text
        assert "Do not infer experimental methods" not in chunk.text

    index = ResearchEvidenceIndex(documents=[doc], chunks=chunks)
    res = query_research_evidence(
        index,
        query="citric acid silica leaching rice husk",
        top_k=3,
        use_gemini=False,
    )
    assert len(res.evidence_items) >= 1
    first = res.evidence_items[0]
    assert first.document_title == "Silica Extraction from Rice Husk"
    assert first.doi == "10.1234/rh.2024.001"
    assert first.evidence_level == "Abstract-only; full text not established"

    refs = res.interpretation.source_references
    assert len(refs) >= 1
    assert refs[0]["document_title"] == "Silica Extraction from Rice Husk"
    assert refs[0]["doi"] == "10.1234/rh.2024.001"
    assert refs[0]["evidence_level"] == "Abstract-only; full text not established"
    assert "10.1234/rh.2024.001" in res.interpretation.summary
    assert "Abstract-only" in res.interpretation.summary
