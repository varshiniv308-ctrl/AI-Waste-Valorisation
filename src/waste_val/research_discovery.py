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
import email.utils
import html
import os
import re
import time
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

# Set WASTE_RESEARCH_CONTACT_EMAIL in Streamlit Secrets or the environment.
# A project contact helps scholarly providers identify requests from this app.
CONTACT_EMAIL = os.getenv("WASTE_RESEARCH_CONTACT_EMAIL", "").strip()
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "").strip()
USER_AGENT = "AI-Waste-Valorisation-Research/1.1"
if CONTACT_EMAIL and "@" in CONTACT_EMAIL:
    USER_AGENT += f" (mailto:{CONTACT_EMAIL})"
HEADERS = {"User-Agent": USER_AGENT}

TIMEOUT = 20
DEFAULT_RETRIES = 2
MAX_RETRY_DELAY = 20.0
_PROVIDER_COOLDOWNS: dict[str, float] = {}


def _requested_retry_after(response: requests.Response) -> float | None:
    """Parse Retry-After as seconds or an HTTP date."""
    raw = clean_text((getattr(response, "headers", {}) or {}).get("Retry-After"))
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        try:
            retry_at = email.utils.parsedate_to_datetime(raw)
            return max(0.0, retry_at.timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return None


def _retry_delay(response: requests.Response, attempt: int) -> float:
    """Return a bounded delay, honouring both numeric and HTTP-date Retry-After."""
    raw = clean_text((getattr(response, "headers", {}) or {}).get("Retry-After"))
    if raw:
        try:
            delay = float(raw)
        except ValueError:
            try:
                retry_at = email.utils.parsedate_to_datetime(raw)
                delay = max(0.0, retry_at.timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                delay = min(2.0 ** attempt, MAX_RETRY_DELAY)
    else:
        delay = min(2.0 ** attempt, MAX_RETRY_DELAY)
    return min(max(delay, 0.0), MAX_RETRY_DELAY)


def _get_with_rate_limit_retry(
    url: str,
    *,
    params: dict[str, Any],
    max_retries: int = DEFAULT_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """GET with bounded backoff and a provider-wide in-process cooldown."""
    cooldown_remaining = _PROVIDER_COOLDOWNS.get(url, 0.0) - time.monotonic()
    if cooldown_remaining > 0:
        raise requests.HTTPError(
            f"HTTP 429 provider cooldown active; retry in about "
            f"{int(cooldown_remaining) + 1} second(s)."
        )

    for attempt in range(max_retries + 1):
        response = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        status = response.status_code
        if status not in (429, 500, 502, 503, 504):
            response.raise_for_status()
            _PROVIDER_COOLDOWNS.pop(url, None)
            return response

        retry_after = _requested_retry_after(response)
        delay = _retry_delay(response, attempt)
        if status in (429, 503):
            # Retain a short local cooldown after throttling so repeated users'
            # button clicks do not immediately hit the same provider again.
            cooldown = retry_after if retry_after is not None else delay
            _PROVIDER_COOLDOWNS[url] = time.monotonic() + max(cooldown, 1.0)

        if retry_after is not None and retry_after > MAX_RETRY_DELAY:
            raise requests.HTTPError(
                f"HTTP {status} (Retry-After={retry_after:g}s); "
                "provider cooldown exceeds the automatic retry limit."
            )
        if attempt >= max_retries:
            retry_text = f" (Retry-After={retry_after:g}s)" if retry_after is not None else ""
            raise requests.HTTPError(
                f"HTTP {status}{retry_text} after {max_retries} retries."
            )
        sleep_fn(delay)

    raise requests.HTTPError("Request retry loop ended unexpectedly.")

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

NO_RELEVANT_EVIDENCE_MESSAGE = "No sufficiently relevant scholarly evidence found for this material."

PLACEHOLDER_QUERY_TOKENS = {
    "abc",
    "abcd",
    "abcde",
    "xyz",
    "test",
    "testing",
    "sample",
    "dummy",
    "asdf",
    "qwerty",
    "foo",
    "bar",
    "baz",
    "none",
    "null",
    "unknown",
    "na",
    "aaa",
    "bbb",
    "xxx",
    "zzz",
}

INHERENT_BYPRODUCT_NOUNS = {
    "husk",
    "husks",
    "bagasse",
    "pomace",
    "stover",
    "straw",
    "bran",
    "chaff",
    "sludge",
    "digestate",
    "wastewater",
    "silverskin",
    "corncob",
    "corncobs",
    "residue",
    "residues",
    "waste",
    "wastes",
    "byproduct",
    "by-product",
    "byproducts",
    "by-products",
}

VALORIZATION_PROCESS_TERMS = [
    "valorization",
    "valorisation",
    "pyrolysis",
    "hydrothermal",
    "htl",
    "htc",
    "hydrochar",
    "biochar",
    "bio-oil",
    "biocrude",
    "gasification",
    "syngas",
    "fermentation",
    "anaerobic digestion",
    "biogas",
    "methane",
    "enzymatic",
    "hydrolysis",
    "saccharification",
    "compost",
    "composting",
    "digestate",
    "torrefaction",
    "transesterification",
    "pretreatment",
    "pre-treatment",
    "acid leaching",
    "leaching",
    "delignification",
    "extraction",
    "adsorption",
    "adsorbent",
    "biosorbent",
    "biosorption",
    "activated carbon",
    "bioethanol",
    "ethanol",
    "lactic acid",
    "volatile fatty acid",
    "vfa",
    "pectin",
    "nanocellulose",
    "cellulose",
    "hemicellulose",
    "lignin",
    "nanosilica",
    "nano-silica",
    "silica",
    "nanoparticle",
    "nanoparticles",
    "nanocomposite",
    "nanocomposites",
    "nanocatalyst",
    "nanocatalysts",
    "nanomaterial",
    "nanomaterials",
    "nanotechnology",
    "catalyst",
    "catalytic",
    "biopolymer",
    "bioplastic",
    "composite",
    "composites",
    "cement",
    "concrete",
    "brick",
    "bricks",
    "fertilizer",
    "fertiliser",
    "soil amendment",
    "antioxidant",
    "polyphenol",
    "polyphenols",
    "phenolic",
    "phenolics",
    "flavonoid",
    "flavonoids",
    "quercetin",
    "essential oil",
    "biofuel",
    "bioenergy",
    "wastewater",
    "dye removal",
    "heavy metal",
    "proximate",
    "ultimate analysis",
    "thermogravimetric",
    "calorific",
    "hhv",
    "surface area",
    "porosity",
    "yield",
    "recovery",
    "conversion",
    "characterization",
    "characterisation",
    "synthesis",
]

BIOMASS_CONTEXT_TERMS = [
    "waste",
    "wastes",
    "by-product",
    "byproduct",
    "by-products",
    "byproducts",
    "residue",
    "residues",
    "biomass",
    "feedstock",
    "lignocellulosic",
    "agro-waste",
    "agrowaste",
    "agro-industrial",
    "agricultural",
    "food waste",
    "biowaste",
    "organic waste",
    "upcycling",
    "circular economy",
    "biorefinery",
]

OFF_TOPIC_TERMS = [
    "insect",
    "insects",
    "weevil",
    "weevils",
    "larva",
    "larvae",
    "beetle",
    "beetles",
    "aphid",
    "aphids",
    "moth",
    "caterpillar",
    "nematode",
    "nematodes",
    "pest",
    "pests",
    "infestation",
    "oviposition",
    "entomology",
    "entomological",
    "herbivore",
    "herbivory",
    "parasitoid",
    "cosmopolites",
    "odoiporus",
    "panama disease",
    "mosaic virus",
    "blight",
    "root rot",
    "patient",
    "patients",
    "clinical trial",
    "hospital",
    "carcinoma",
    "tumor",
    "tumour",
    "chemotherapy",
    "pediatric",
    "cardiovascular",
    "diabetes",
    "dermatitis",
    "allergy",
    "abc transporter",
    "abc transporters",
    "artificial bee colony",
    "activity-based costing",
    "phylogenetic",
    "phylogeny",
    "taxonomic",
    "taxonomy",
    "transcriptome",
    "genome-wide",
    "gwas",
    "culinary",
    "recipe",
]

DOMAIN_TERMS = sorted(set(VALORIZATION_PROCESS_TERMS + BIOMASS_CONTEXT_TERMS))

RECOGNIZED_MATERIAL_ACRONYMS: dict[str, str] = {
    "MSW": "Municipal Solid Waste",
}

MATERIAL_SYNONYMS: dict[str, list[str]] = {
    "msw": ["municipal solid waste", "organic municipal solid waste"],
    "municipal solid waste": ["msw", "organic municipal solid waste"],
    "banana stem": ["banana pseudostem", "banana pseudo-stem", "musa pseudostem"],
    "banana pseudostem": ["banana stem", "banana pseudo-stem"],
    "sugarcane bagasse": ["sugar cane bagasse"],
    "orange peel": ["orange peels", "orange rind", "sweet orange peel"],
    "onion peel": ["onion peels", "onion skin", "onion skins", "onion tunic"],
    "rice husk": ["rice husks", "rice hull", "rice hulls"],
    "corncob": ["corn cob", "corn cobs", "corncobs"],
    "coffee silverskin": ["coffee silver skin"],
}

PATHWAY_EVIDENCE_TERMS: dict[str, list[str]] = {
    "Anaerobic digestion": [
        "anaerobic digestion",
        "anaerobic co-digestion",
        "biogas",
        "biochemical methane potential",
        "methanogenesis",
        "methane yield",
        "bmp",
    ],
    "Fermentation": [
        "fermentation",
        "fermentative",
        "bioethanol",
        "ethanol production",
        "lactic acid",
        "dark fermentation",
        "acidogenic",
        "volatile fatty acid",
        "vfa",
    ],
    "Enzymatic conversion": [
        "enzymatic hydrolysis",
        "enzymatic conversion",
        "enzymatic saccharification",
        "enzyme hydrolysis",
        "cellulase",
        "saccharification",
        "reducing sugar",
    ],
    "Hydrothermal liquefaction (HTL)": [
        "hydrothermal liquefaction",
        "htl",
        "biocrude",
        "bio-crude",
    ],
    "Hydrothermal carbonization (HTC)": [
        "hydrothermal carbonization",
        "hydrothermal carbonisation",
        "htc",
        "hydrochar",
    ],
    "Gasification": [
        "gasification",
        "gasifier",
        "syngas",
        "synthesis gas",
        "producer gas",
        "steam gasification",
    ],
    "Pyrolysis": [
        "pyrolysis",
        "pyrolytic",
        "pyrolyzed",
        "pyrolysed",
        "biochar",
        "fast pyrolysis",
        "slow pyrolysis",
        "torrefaction",
    ],
    "Catalyst-assisted conversion": [
        "nanocatalyst",
        "nanocatalysts",
        "catalytic pyrolysis",
        "catalytic liquefaction",
        "catalytic gasification",
        "catalytic hydrothermal",
        "catalytic conversion",
        "catalytic upgrading",
        "catalyst",
        "catalytic",
    ],
    "Nanomaterial-assisted processing": [
        "nanoparticle",
        "nanoparticles",
        "nanosilica",
        "nano-silica",
        "nanocomposite",
        "nanocomposites",
        "nanocellulose",
        "nanomaterial",
        "nanomaterials",
        "nanosphere",
        "nanospheres",
        "nanostructured",
        "mesoporous silica",
        "nanoadsorbent",
        "nano-adsorbent",
    ],
    "Supported catalytic systems": [
        "catalyst support",
        "supported catalyst",
        "catalyst carrier",
        "zeolite",
        "alumina",
        "al2o3",
        "tio2",
        "ceo2",
        "nio/rha",
        "fe/cns",
        "ash-supported",
        "biochar-supported",
        "char-supported",
    ],
}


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


def expand_recognized_material_acronym(material: str) -> str:
    """Expand a recognized waste-material acronym while leaving other queries unchanged."""
    cleaned = clean_text(material)
    if not cleaned:
        return ""
    return RECOGNIZED_MATERIAL_ACRONYMS.get(cleaned.upper(), cleaned)


def get_material_variants(material: str) -> list[str]:
    """Return normalized query text along with safe spacing/plural/synonym/acronym variants."""
    cleaned = clean_text(material).lower()
    if not cleaned:
        return []
    variants: list[str] = [cleaned]
    expanded = RECOGNIZED_MATERIAL_ACRONYMS.get(cleaned.upper(), "").lower()
    if expanded and expanded not in variants:
        variants.append(expanded)
    for key in (cleaned, expanded):
        for syn in MATERIAL_SYNONYMS.get(key, []):
            if syn not in variants:
                variants.append(syn)
    return variants


def _contains_material(text: str, material: str) -> bool:
    """Match material phrase or safe synonym with word boundaries (allowing spaces/hyphens and optional plural 's')."""
    variants = get_material_variants(material)
    if not variants:
        return False
    haystack = clean_text(text).lower()
    if not haystack:
        return False
    for variant in variants:
        tokens = [t for t in re.split(r"[\s-]+", variant) if t]
        if not tokens:
            continue
        escaped_parts = [re.escape(t) for t in tokens]
        last = escaped_parts[-1]
        if len(tokens[-1]) >= 4 and not tokens[-1].endswith("s"):
            escaped_parts[-1] = last + "s?"
        phrase_pattern = r"[\s-]+".join(escaped_parts)
        pattern = r"(?<!\w)" + phrase_pattern + r"(?!\w)"
        if re.search(pattern, haystack):
            return True
    return False


def _compile_term_patterns(terms: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    """Compile word-boundary patterns for domain and off-topic term matching."""
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for term in terms:
        parts = [re.escape(p) for p in re.split(r"[\s-]+", term.lower()) if p]
        if not parts:
            continue
        pat = re.compile(r"(?<!\w)" + r"[\s-]+".join(parts) + r"(?!\w)")
        compiled.append((term, pat))
    return compiled


_PROCESS_PATTERNS = _compile_term_patterns(VALORIZATION_PROCESS_TERMS)
_CONTEXT_PATTERNS = _compile_term_patterns(BIOMASS_CONTEXT_TERMS)
_OFF_TOPIC_PATTERNS = _compile_term_patterns(OFF_TOPIC_TERMS)
_PATHWAY_PATTERNS = {
    pathway: _compile_term_patterns(terms)
    for pathway, terms in PATHWAY_EVIDENCE_TERMS.items()
}


def validate_material_query(material: str) -> tuple[bool, str | None]:
    """Validate that the query is a plausible material name rather than a meaningless token."""
    cleaned = clean_text(material)
    if not cleaned:
        return False, "Search query is empty."

    if cleaned.upper() in RECOGNIZED_MATERIAL_ACRONYMS:
        return True, None

    alpha_tokens = re.findall(r"[A-Za-z]+", cleaned)
    if not alpha_tokens:
        return False, f"'{cleaned}' contains no alphabetic material terms."

    total_alpha_len = sum(len(tok) for tok in alpha_tokens)
    if len(cleaned) < 3 or total_alpha_len < 3:
        return False, f"'{cleaned}' is too short to identify a waste or biomass material."

    if all(tok.lower() in PLACEHOLDER_QUERY_TOKENS for tok in alpha_tokens):
        return False, f"'{cleaned}' is a placeholder/non-material token rather than a waste material."

    if len(alpha_tokens) == 1 and alpha_tokens[0].isupper() and len(alpha_tokens[0]) <= 5:
        return False, f"'{cleaned}' appears to be a short acronym rather than a food or agricultural waste material."

    if len(alpha_tokens) == 1 and not re.search(r"[aeiouyAEIOUY]", alpha_tokens[0]):
        return False, f"'{cleaned}' does not appear to be a valid material name."

    return True, None


def _extract_metadata_text(paper: dict[str, Any]) -> str:
    """Combine available keywords, topics, concepts, and journal metadata into text."""
    parts: list[str] = []
    for key in ("keywords", "topics", "concepts", "subjects"):
        val = paper.get(key)
        if isinstance(val, list):
            parts.extend(clean_text(v) for v in val if clean_text(v))
        elif isinstance(val, str) and clean_text(val):
            parts.append(clean_text(val))
    journal = clean_text(paper.get("journal"))
    if journal:
        parts.append(journal)
    return " ".join(parts)


def search_openalex(
    material: str,
    max_results: int = 10,
    max_retries: int = DEFAULT_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], str | None]:
    """Retrieve scholarly work metadata from OpenAlex with bounded rate-limit retries."""
    try:
        openalex_params: dict[str, Any] = {
            "search": material,
            "per-page": max_results,
            "sort": "relevance_score:desc",
        }
        if OPENALEX_API_KEY:
            openalex_params["api_key"] = OPENALEX_API_KEY
        if CONTACT_EMAIL:
            openalex_params["mailto"] = CONTACT_EMAIL
        response = _get_with_rate_limit_retry(
            OPENALEX_URL,
            params=openalex_params,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )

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

            keywords = [
                clean_text(kw.get("display_name"))
                for kw in (item.get("keywords") or [])
                if isinstance(kw, dict) and clean_text(kw.get("display_name"))
            ]
            topics = [
                clean_text(tp.get("display_name"))
                for tp in (item.get("topics") or item.get("concepts") or [])
                if isinstance(tp, dict) and clean_text(tp.get("display_name"))
            ]

            papers.append({
                "title": title,
                "authors": "; ".join(filter(None, authors)),
                "year": item.get("publication_year"),
                "source": "OpenAlex",
                "doi": doi_norm or clean_text(item.get("doi")),
                "publication_type": clean_text(item.get("type")),
                "abstract": reconstruct_abstract(item.get("abstract_inverted_index")),
                "keywords": keywords,
                "topics": topics,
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


def search_crossref(
    material: str,
    max_results: int = 10,
    max_retries: int = 1,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], str | None]:
    """Retrieve scholarly metadata from Crossref while respecting rate limits and Retry-After."""
    try:
        crossref_params: dict[str, Any] = {
            "query.bibliographic": material,
            "rows": max_results,
            "select": (
                "title,author,published,DOI,type,abstract,"
                "URL,container-title,subject"
            ),
        }
        if CONTACT_EMAIL:
            crossref_params["mailto"] = CONTACT_EMAIL
        response = _get_with_rate_limit_retry(
            CROSSREF_URL,
            params=crossref_params,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )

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
                "keywords": [clean_text(s) for s in (item.get("subject") or []) if clean_text(s)],
                "topics": [],
                "open_access": False,
                "full_text_url": "",
                "landing_page": clean_text(item.get("URL")),
                "journal": clean_text(container[0] if container else ""),
            })

        return papers, None

    except Exception as exc:
        return [], f"Crossref error: {exc}"


def identify_relevant_pathways(paper: dict[str, Any]) -> list[str]:
    """Identify which valorization pathways are explicitly supported by paper text/metadata."""
    title = clean_text(paper.get("title"))
    abstract = clean_text(paper.get("abstract"))
    metadata_text = _extract_metadata_text(paper)
    combined = f"{title} {abstract} {metadata_text}".lower()
    if not combined.strip():
        return []

    matched: list[str] = []
    for pathway, patterns in _PATHWAY_PATTERNS.items():
        if any(pat.search(combined) for _, pat in patterns):
            matched.append(pathway)
    return matched


def assess_pathway_relevance(
    paper: dict[str, Any],
    pathway_name: str,
    material: str | None = None,
) -> dict[str, Any]:
    """Check whether a record specifically supports a target valorization pathway."""
    if material is not None:
        rel = assess_record_relevance(paper, material)
        if not rel["is_relevant"]:
            return {
                "is_pathway_relevant": False,
                "matched_pathway_terms": [],
                "reason": rel["exclusion_reason"] or "Record failed material/valorization relevance check.",
            }

    title = clean_text(paper.get("title"))
    abstract = clean_text(paper.get("abstract"))
    metadata_text = _extract_metadata_text(paper)
    combined = f"{title} {abstract} {metadata_text}".lower()
    patterns = _PATHWAY_PATTERNS.get(pathway_name, [])
    hits = [term for term, pat in patterns if pat.search(combined)]
    if not hits:
        return {
            "is_pathway_relevant": False,
            "matched_pathway_terms": [],
            "reason": f"Record does not contain explicit evidence for '{pathway_name}'.",
        }
    return {
        "is_pathway_relevant": True,
        "matched_pathway_terms": hits,
        "reason": None,
    }


def assess_record_relevance(paper: dict[str, Any], material: str) -> dict[str, Any]:
    """Assess material-specific, valorization, and pathway-level relevance.

    Returns a structured diagnostic dict distinguishing:
    - material_relevant (bool)
    - valorization_relevant (bool)
    - is_relevant (bool): True only when both material and valorization relevance hold
    - relevant_pathways (list[str]): subset of the 10 pathways explicitly evidenced
    - score (int)
    - exclusion_reason (str | None)
    """
    query_ok, query_reason = validate_material_query(material)
    if not query_ok:
        return {
            "is_relevant": False,
            "material_relevant": False,
            "valorization_relevant": False,
            "relevant_pathways": [],
            "score": 0,
            "exclusion_reason": query_reason,
            "matched_process_terms": [],
            "matched_context_terms": [],
            "matched_off_topic_terms": [],
        }

    title = clean_text(paper.get("title"))
    abstract = clean_text(paper.get("abstract"))
    pub_type = clean_text(paper.get("publication_type")).lower()
    metadata_text = _extract_metadata_text(paper)

    if not title:
        return {
            "is_relevant": False,
            "material_relevant": False,
            "valorization_relevant": False,
            "relevant_pathways": [],
            "score": 0,
            "exclusion_reason": "Missing document title.",
            "matched_process_terms": [],
            "matched_context_terms": [],
            "matched_off_topic_terms": [],
        }

    if pub_type == "component" and not abstract:
        return {
            "is_relevant": False,
            "material_relevant": False,
            "valorization_relevant": False,
            "relevant_pathways": [],
            "score": 0,
            "exclusion_reason": "Figure/table component fragment without abstract.",
            "matched_process_terms": [],
            "matched_context_terms": [],
            "matched_off_topic_terms": [],
        }

    title_hit = _contains_material(title, material)
    abstract_hit = _contains_material(abstract, material) if abstract else False
    keyword_hit = _contains_material(metadata_text, material) if metadata_text else False

    if abstract and not abstract_hit:
        return {
            "is_relevant": False,
            "material_relevant": False,
            "valorization_relevant": False,
            "relevant_pathways": [],
            "score": 0,
            "exclusion_reason": f"Abstract does not mention '{clean_text(material)}' (title/metadata-only mention rejected).",
            "matched_process_terms": [],
            "matched_context_terms": [],
            "matched_off_topic_terms": [],
        }

    if not abstract and not title_hit:
        return {
            "is_relevant": False,
            "material_relevant": False,
            "valorization_relevant": False,
            "relevant_pathways": [],
            "score": 0,
            "exclusion_reason": f"Metadata-only record title does not mention '{clean_text(material)}'.",
            "matched_process_terms": [],
            "matched_context_terms": [],
            "matched_off_topic_terms": [],
        }

    combined = f"{title} {abstract} {metadata_text}".lower()
    process_hits = [term for term, pat in _PROCESS_PATTERNS if pat.search(combined)]
    context_hits = [term for term, pat in _CONTEXT_PATTERNS if pat.search(combined)]
    off_topic_hits = [term for term, pat in _OFF_TOPIC_PATTERNS if pat.search(combined)]

    expanded_material = expand_recognized_material_acronym(material)
    mat_tokens = {
        t.lower()
        for text_src in (clean_text(material), expanded_material)
        for t in re.split(r"[\s-]+", text_src)
        if t
    }
    has_inherent_byproduct = bool(mat_tokens & INHERENT_BYPRODUCT_NOUNS)

    # Reject off-topic studies (e.g., entomology/pest/clinical/CS) unless dominated by clear valorization process terms
    if off_topic_hits and not (len(process_hits) >= 2 and len(process_hits) > len(off_topic_hits)):
        return {
            "is_relevant": False,
            "material_relevant": True,
            "valorization_relevant": False,
            "relevant_pathways": [],
            "score": 0,
            "exclusion_reason": (
                f"Off-topic domain indicators ({', '.join(off_topic_hits[:4])}) "
                "without sufficient waste-valorization process evidence."
            ),
            "matched_process_terms": process_hits,
            "matched_context_terms": context_hits,
            "matched_off_topic_terms": off_topic_hits,
        }

    if abstract:
        # Abstract-bearing records must establish waste/biomass/valorization or characterization relevance
        if not process_hits and len(context_hits) < 2:
            return {
                "is_relevant": False,
                "material_relevant": True,
                "valorization_relevant": False,
                "relevant_pathways": [],
                "score": 0,
                "exclusion_reason": "Mentions material but lacks waste valorization, conversion, recovery, or characterization evidence.",
                "matched_process_terms": process_hits,
                "matched_context_terms": context_hits,
                "matched_off_topic_terms": off_topic_hits,
            }
    else:
        # Metadata-only records require valorization/waste context unless material name itself is an explicit byproduct noun
        if not process_hits and not context_hits and not has_inherent_byproduct:
            return {
                "is_relevant": False,
                "material_relevant": True,
                "valorization_relevant": False,
                "relevant_pathways": [],
                "score": 0,
                "exclusion_reason": "Metadata-only record lacks valorization or waste-context indicators in title/keywords/metadata.",
                "matched_process_terms": process_hits,
                "matched_context_terms": context_hits,
                "matched_off_topic_terms": off_topic_hits,
            }

    relevant_pathways = identify_relevant_pathways(paper)
    score = 10
    if title_hit:
        score += 8
    if abstract_hit:
        score += 13  # 10 for abstract material match + 3 for carrying abstract text
    if keyword_hit:
        score += 3
    score += 2 * len(process_hits) + len(context_hits)
    if off_topic_hits:
        score = max(1, score - 3 * len(off_topic_hits))

    return {
        "is_relevant": True,
        "material_relevant": True,
        "valorization_relevant": True,
        "relevant_pathways": relevant_pathways,
        "score": score,
        "exclusion_reason": None,
        "matched_process_terms": process_hits,
        "matched_context_terms": context_hits,
        "matched_off_topic_terms": off_topic_hits,
    }


def material_match(paper: dict[str, Any], material: str) -> bool:
    """Assess material-specific and waste-valorization relevance across title, abstract, keywords, and metadata."""
    return bool(assess_record_relevance(paper, material)["is_relevant"])


def relevance_score(paper: dict[str, Any], material: str) -> int:
    """Calculate a transparent relevance score over title, abstract, keywords, and metadata."""
    return int(assess_record_relevance(paper, material)["score"])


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

        for list_field in ("keywords", "topics"):
            existing_vals = list(existing.get(list_field) or [])
            seen_vals = {clean_text(v).lower() for v in existing_vals if clean_text(v)}
            for v in (paper.get(list_field) or []):
                cv = clean_text(v)
                if cv and cv.lower() not in seen_vals:
                    existing_vals.append(cv)
                    seen_vals.add(cv.lower())
            if existing_vals:
                existing[list_field] = existing_vals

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


def discover_research_with_diagnostics(
    material: str,
    max_results: int = 10,
    output_csv: Path | None = None,
    literature_dir: Path | None = None,
    save_outputs: bool = True,
    openalex_fn: Callable[[str, int], tuple[list[dict[str, Any]], str | None]] | None = None,
    crossref_fn: Callable[[str, int], tuple[list[dict[str, Any]], str | None]] | None = None,
) -> dict[str, Any]:
    """Discover, screen, and return both validated relevant records and retrieval diagnostics."""
    cleaned_material = clean_text(material)
    query_ok, query_reason = validate_material_query(cleaned_material)
    if not query_ok:
        if save_outputs:
            csv_path = output_csv or (REPORT_DIR / "research_discovery_results.csv")
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([], columns=OUTPUT_COLUMNS).to_csv(csv_path, index=False)
        return {
            "material": cleaned_material,
            "query_valid": False,
            "query_validation_reason": query_reason,
            "retrieved_count": 0,
            "openalex_retrieved_count": 0,
            "crossref_retrieved_count": 0,
            "validated_relevant_count": 0,
            "excluded_count": 0,
            "relevant_records": [],
            "excluded_records": [],
            "source_errors": [],
            "message": NO_RELEVANT_EVIDENCE_MESSAGE,
        }

    oa_search = openalex_fn or search_openalex
    cr_search = crossref_fn or search_crossref

    api_query = expand_recognized_material_acronym(cleaned_material)
    expanded_query = api_query if api_query.lower() != cleaned_material.lower() else None

    openalex_records, openalex_error = oa_search(api_query, max_results)
    crossref_records, crossref_error = cr_search(api_query, max_results)

    all_papers = list(openalex_records) + list(crossref_records)
    source_errors = [err for err in (openalex_error, crossref_error) if err]

    merged = merge_duplicate_records(all_papers)

    relevant: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for paper in merged:
        assessment = assess_record_relevance(paper, cleaned_material)
        if not assessment["is_relevant"]:
            excluded.append({
                "title": clean_text(paper.get("title")),
                "source": clean_text(paper.get("source")),
                "doi": clean_text(paper.get("doi")),
                "evidence_level": "ABSTRACT ONLY" if clean_text(paper.get("abstract")) else "METADATA ONLY",
                "exclusion_reason": assessment["exclusion_reason"] or "Failed material relevance validation.",
            })
            continue
        annotated = _annotate_evidence_record(paper, cleaned_material, int(assessment["score"]))
        annotated["matched_domain_terms"] = assessment["matched_process_terms"] + assessment["matched_context_terms"]
        annotated["relevant_pathways"] = assessment["relevant_pathways"]
        annotated["valorization_scope"] = (
            "Pathway-specific"
            if assessment["relevant_pathways"]
            else "General valorization / compound recovery only"
        )
        relevant.append(annotated)

    relevant.sort(key=lambda paper: paper["relevance_score"], reverse=True)

    if save_outputs:
        csv_path = output_csv or (REPORT_DIR / "research_discovery_results.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(relevant, columns=OUTPUT_COLUMNS).to_csv(csv_path, index=False)

        lit_dir = literature_dir or LITERATURE_DIR
        export_abstracts_to_literature(relevant, output_dir=lit_dir)

    if source_errors:
        for error in source_errors:
            print(f"[discovery warning] {cleaned_material}: {error}")

    return {
        "material": cleaned_material,
        "expanded_query": expanded_query,
        "query_valid": True,
        "query_validation_reason": None,
        "retrieved_count": len(merged),
        "openalex_retrieved_count": len(openalex_records),
        "crossref_retrieved_count": len(crossref_records),
        "validated_relevant_count": len(relevant),
        "excluded_count": len(excluded),
        "relevant_records": relevant,
        "excluded_records": excluded,
        "source_errors": source_errors,
        "message": None if relevant else NO_RELEVANT_EVIDENCE_MESSAGE,
    }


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
    diag = discover_research_with_diagnostics(
        material=material,
        max_results=max_results,
        output_csv=output_csv,
        literature_dir=literature_dir,
        save_outputs=save_outputs,
        openalex_fn=openalex_fn,
        crossref_fn=crossref_fn,
    )
    return list(diag["relevant_records"])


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
    seen_queries: set[str] = set()

    for mat in target_materials:
        norm_mat = mat.lower()
        if norm_mat in seen_queries:
            continue
        seen_queries.add(norm_mat)
        query_ok, _ = validate_material_query(mat)
        if not query_ok:
            per_material_counts[mat] = 0
            continue

        api_query = expand_recognized_material_acronym(mat)
        oa_records, oa_err = oa_search(api_query, max_results_per_material)
        cr_records, cr_err = cr_search(api_query, max_results_per_material)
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
