"""PMC JATS XML → Structured article data with sentence-level citation mappings."""

import re
from dataclasses import dataclass, field, asdict
from typing import Optional

from lxml import etree
from nltk.tokenize import sent_tokenize


# ─── Data Classes ────────────────────────────────────────────────

@dataclass
class CitedReference:
    ref_id: str
    title: str
    authors: list[str]
    year: Optional[str]
    journal: Optional[str]
    doi: Optional[str]
    pmid: Optional[str]


@dataclass
class AnnotatedSentence:
    section: str
    sentence_index: int
    sentence_text: str
    sentence_text_with_markers: str
    cited_ref_ids: list[str]
    cited_references: list[CitedReference]


@dataclass
class ParsedArticle:
    pmcid: str
    title: str
    authors: list[str]
    year: Optional[str]
    journal: Optional[str]
    doi: Optional[str]
    abstract: Optional[str]
    sections: list[AnnotatedSentence] = field(default_factory=list)
    bibliography: dict[str, CitedReference] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


# ─── Section Detection ──────────────────────────────────────────

RELEVANT_SECTION_PATTERN = re.compile(
    r"^("
    r"introduction|background|related\s*work|literature\s*review|"
    r"previous\s*work|state\s*of\s*the\s*art|overview|"
    r"(?:\d+\.?\s*)?introduction|(?:\d+\.?\s*)?background|"
    r"(?:\d+\.?\s*)?related\s*work|(?:\d+\.?\s*)?literature\s*review|"
    r"(?:\d+\.?\s*)?previous\s*work|"
    r"(?:i+\.?\s*)?introduction|(?:i+\.?\s*)?background"
    r")$",
    re.IGNORECASE,
)


def is_relevant_section(title_text: str) -> bool:
    """Check if a section title is a citation-heavy section."""
    return bool(RELEVANT_SECTION_PATTERN.match(title_text.strip()))


# ─── Reference Parser ───────────────────────────────────────────

def parse_ref(ref_elem) -> Optional[CitedReference]:
    """Parse a single <ref> element into a CitedReference."""
    ref_id = ref_elem.get("id", "")

    citation = ref_elem.find(".//element-citation")
    if citation is None:
        citation = ref_elem.find(".//mixed-citation")
    if citation is None:
        return None

    authors = []
    for name in citation.findall(".//person-group/name"):
        surname = name.findtext("surname", "")
        given = name.findtext("given-names", "")
        full = f"{surname}, {given}".strip(", ")
        if full:
            authors.append(full)

    doi = None
    pmid = None
    for pub_id in citation.findall(".//pub-id"):
        if pub_id.get("pub-id-type") == "doi":
            doi = pub_id.text
        elif pub_id.get("pub-id-type") == "pmid":
            pmid = pub_id.text

    return CitedReference(
        ref_id=ref_id,
        title=(
            citation.findtext("article-title", "")
            or citation.findtext("chapter-title", "")
        ),
        authors=authors,
        year=citation.findtext("year"),
        journal=citation.findtext("source"),
        doi=doi,
        pmid=pmid,
    )


def build_ref_lookup(root) -> dict[str, CitedReference]:
    """Build a dictionary mapping ref IDs to parsed references."""
    lookup = {}
    for ref in root.findall(".//back//ref-list//ref"):
        parsed = parse_ref(ref)
        if parsed:
            lookup[parsed.ref_id] = parsed
    return lookup


# ─── Extract text + citation positions from a <p> element ────────

def extract_paragraph_with_citations(p_elem) -> tuple:
    """Walk through a <p> element, extracting text and citation positions.

    Returns:
        (text_with_markers, clean_text, citation_positions)
        where citation_positions is list of (char_pos, char_pos, ref_id)
    """
    text_with_markers = ""
    clean_text = ""
    citation_positions = []

    def walk(elem, include_tail=True):
        nonlocal text_with_markers, clean_text, citation_positions

        if elem.tag == "xref" and elem.get("ref-type") == "bibr":
            rid = elem.get("rid", "")
            marker = f"[{rid}]"
            pos = len(clean_text)
            citation_positions.append((pos, pos, rid))
            text_with_markers += marker
        elif elem.tag == "xref":
            if elem.text:
                text_with_markers += elem.text
                clean_text += elem.text
        else:
            if elem.text:
                text_with_markers += elem.text
                clean_text += elem.text
            for child in elem:
                walk(child, include_tail=True)

        if include_tail and elem.tail:
            text_with_markers += elem.tail
            clean_text += elem.tail

    if p_elem.text:
        text_with_markers += p_elem.text
        clean_text += p_elem.text

    for child in p_elem:
        walk(child, include_tail=True)

    return text_with_markers.strip(), clean_text.strip(), citation_positions


# ─── Handle implicit citation ranges ────────────────────────────

def expand_citation_ranges(citation_positions: list, ref_lookup: dict) -> list:
    """Expand implicit citation ranges like [B4]–[B6] into [B4],[B5],[B6]."""
    expanded = []
    sorted_positions = sorted(citation_positions, key=lambda x: x[0])

    i = 0
    while i < len(sorted_positions):
        pos, end, rid = sorted_positions[i]
        expanded.append((pos, end, rid))

        if i + 1 < len(sorted_positions):
            next_pos, next_end, next_rid = sorted_positions[i + 1]
            num_match = re.search(r"(\d+)$", rid)
            next_num_match = re.search(r"(\d+)$", next_rid)

            if num_match and next_num_match:
                prefix = rid[: num_match.start()]
                start_num = int(num_match.group(1))
                end_num = int(next_num_match.group(1))

                if 1 < end_num - start_num <= 20:
                    for n in range(start_num + 1, end_num):
                        intermediate_rid = f"{prefix}{n}"
                        if intermediate_rid in ref_lookup:
                            expanded.append((pos, end, intermediate_rid))
        i += 1

    return expanded


# ─── Map sentences to citations ──────────────────────────────────

def map_sentences_to_citations(
    text_with_markers: str,
    clean_text: str,
    citation_positions: list,
    ref_lookup: dict,
) -> list[dict]:
    """Tokenize clean text into sentences and assign citations to each."""
    sentences = sent_tokenize(clean_text)
    results = []

    char_offset = 0
    for sent_idx, sentence in enumerate(sentences):
        sent_start = clean_text.find(sentence, char_offset)
        if sent_start == -1:
            sent_start = char_offset
        sent_end = sent_start + len(sentence)

        cited_ref_ids = []
        for pos, _end, rid in citation_positions:
            if sent_start <= pos <= sent_end + 2:
                cited_ref_ids.append(rid)

        seen = set()
        unique_ref_ids = []
        cited_refs = []
        for rid in cited_ref_ids:
            if rid not in seen and rid in ref_lookup:
                seen.add(rid)
                unique_ref_ids.append(rid)
                cited_refs.append(ref_lookup[rid])

        results.append(
            {
                "sentence_index": sent_idx,
                "sentence_text": sentence,
                "cited_ref_ids": unique_ref_ids,
                "cited_references": cited_refs,
            }
        )

        char_offset = sent_end

    return results


# ─── Metadata extraction ────────────────────────────────────────

def extract_metadata(root) -> dict:
    """Extract article metadata from <front>."""
    meta = {}

    # PMCID
    pmcid = ""
    for aid in root.findall(".//front//article-id"):
        if aid.get("pub-id-type") in ("pmc", "pmcid"):
            pmcid = aid.text or ""
            if not pmcid.startswith("PMC"):
                pmcid = f"PMC{pmcid}"
            break
    meta["pmcid"] = pmcid

    # Title
    meta["title"] = root.findtext(".//front//article-title", "") or ""

    # Authors
    authors = []
    for contrib in root.findall(".//front//contrib"):
        if contrib.get("contrib-type") != "author":
            continue
        name_elem = contrib.find("name")
        if name_elem is not None:
            surname = name_elem.findtext("surname", "")
            given = name_elem.findtext("given-names", "")
            full = f"{surname}, {given}".strip(", ")
            if full:
                authors.append(full)
    meta["authors"] = authors

    # Year (prefer epub, then ppub, then any pub-date)
    year = None
    for pub_date in root.findall(".//front//pub-date"):
        y = pub_date.findtext("year")
        if y:
            pub_type = pub_date.get("pub-type", "")
            date_type = pub_date.get("date-type", "")
            if pub_type == "epub" or date_type == "pub":
                year = y
                break
            if year is None:
                year = y
    meta["year"] = year

    # Journal
    meta["journal"] = root.findtext(".//front//journal-title", "") or ""

    # DOI
    doi = None
    for aid in root.findall(".//front//article-id"):
        if aid.get("pub-id-type") == "doi":
            doi = aid.text
            break
    meta["doi"] = doi

    # Abstract (handle structured abstracts with nested <sec>)
    abstract_parts = []
    abstract_elem = root.find(".//front//abstract")
    if abstract_elem is not None:
        for p in abstract_elem.iter("p"):
            text = "".join(p.itertext()).strip()
            if text:
                abstract_parts.append(text)
    meta["abstract"] = " ".join(abstract_parts) if abstract_parts else None

    return meta


# ─── Main entry point ───────────────────────────────────────────

def parse_article_xml(xml_bytes: bytes) -> ParsedArticle:
    """Parse a PMC JATS XML article from raw bytes into a ParsedArticle.

    Args:
        xml_bytes: Raw XML content as bytes

    Returns:
        ParsedArticle with sentence-level citation mappings
    """
    root = etree.fromstring(xml_bytes)

    # Strip namespace prefixes
    for elem in root.iter():
        if isinstance(elem.tag, str) and "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]

    # Extract metadata
    meta = extract_metadata(root)

    # Build reference lookup
    ref_lookup = build_ref_lookup(root)

    # Find relevant sections and extract sentences
    annotated_sentences = []
    global_sent_idx = 0

    for sec in root.findall(".//body//sec"):
        title_elem = sec.find("title")
        if title_elem is None:
            continue

        section_title = (title_elem.text or "").strip()
        if not is_relevant_section(section_title):
            continue

        for p in sec.findall(".//p"):
            text_with_markers, clean_text, citation_positions = (
                extract_paragraph_with_citations(p)
            )
            if not clean_text.strip():
                continue

            citation_positions = expand_citation_ranges(
                citation_positions, ref_lookup
            )

            sentence_data = map_sentences_to_citations(
                text_with_markers, clean_text, citation_positions, ref_lookup
            )

            for sd in sentence_data:
                annotated_sentences.append(
                    AnnotatedSentence(
                        section=section_title,
                        sentence_index=global_sent_idx,
                        sentence_text=sd["sentence_text"],
                        sentence_text_with_markers=text_with_markers,
                        cited_ref_ids=sd["cited_ref_ids"],
                        cited_references=sd["cited_references"],
                    )
                )
                global_sent_idx += 1

    return ParsedArticle(
        pmcid=meta["pmcid"],
        title=meta["title"],
        authors=meta["authors"],
        year=meta["year"],
        journal=meta["journal"],
        doi=meta["doi"],
        abstract=meta["abstract"],
        sections=annotated_sentences,
        bibliography=ref_lookup,
    )
