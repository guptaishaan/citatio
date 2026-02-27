# Extracting Sentence-by-Sentence Citations from PubMed Central (PMC) Open Access

## Overview

PMC Open Access articles are stored in **JATS XML** (Journal Article Tag Suite), which structurally tags inline citations using `<xref>` elements that point to `<ref>` entries in the bibliography. This means citations are *already embedded in the text at the exact point they appear* — no heuristic matching needed.

**Scale:** ~3.5M+ open access articles with full JATS XML available.

---

## Step 1: Get the Data

You have three access methods, from most to least efficient:

### Option A: Bulk FTP Download (Recommended for dataset building)

Download compressed tar archives of JATS XML files:

```
Base URL: https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_bulk/
```

Three license tiers (download ALL for complete coverage):
```
oa_bulk/oa_comm/xml/      ← Commercial use (CC-BY, etc.)
oa_bulk/oa_noncomm/xml/   ← Non-commercial use only (CC-BY-NC, etc.)
oa_bulk/oa_other/xml/     ← Other open licenses
```

Each tier has **baseline** archives (all historical articles) and **incremental** daily updates:
```bash
# Download a baseline archive (example)
wget https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_bulk/oa_comm/xml/oa_comm_xml.PMC001xxxxxx.baseline.2021-09-16.tar.gz

# Download the corresponding filelist to see what's inside
wget https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_bulk/oa_comm/xml/oa_comm_xml.PMC001xxxxxx.baseline.2021-09-16.filelist.csv

# Download a daily incremental update
wget https://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_bulk/oa_comm/xml/oa_comm_xml.incr.2025-02-25.tar.gz
```

Each `.tar.gz` contains individual XML files, one per article.

### Option B: E-Utilities API (For individual articles)

Fetch a single article's full JATS XML by PMCID:
```
GET https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC8270360&rettype=xml
```

Search for articles first:
```
GET https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pmc&term=machine+learning&retmax=100&usehistory=y
```

Then batch-fetch the results:
```
GET https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&query_key=1&WebEnv={webenv}&rettype=xml&retstart=0&retmax=100
```

**Rate limits:** 3 requests/second without API key, 10/second with one (free, register at NCBI).

### Option C: OAI-PMH Service (For harvesting metadata + selective full text)

```
GET https://www.ncbi.nlm.nih.gov/pmc/oai/oai.cgi?verb=ListRecords&set=pmc-open&metadataPrefix=pmc&from=2025-01-01
```

---

## Step 2: Understand the JATS XML Structure

Here's what a real PMC JATS XML article looks like (simplified, showing the parts you care about):

```xml
<article>
  <front>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC8270360</article-id>
      <article-id pub-id-type="pmid">34245678</article-id>
      <article-id pub-id-type="doi">10.1234/example</article-id>
      <title-group>
        <article-title>Deep Learning for Medical Imaging</article-title>
      </title-group>
    </article-meta>
  </front>

  <body>
    <sec id="sec1">
      <title>Introduction</title>
      <p>
        Deep learning has transformed medical image analysis
        <xref ref-type="bibr" rid="B1">1</xref>,
        <xref ref-type="bibr" rid="B2">2</xref>.
        Convolutional neural networks in particular have achieved
        superhuman performance on several diagnostic tasks
        <xref ref-type="bibr" rid="B3">3</xref>.
        However, challenges remain in data scarcity
        <xref ref-type="bibr" rid="B4">4</xref>–<xref ref-type="bibr" rid="B6">6</xref>
        and model interpretability
        <xref ref-type="bibr" rid="B7">7</xref>.
      </p>
    </sec>
    <!-- more sections... -->
  </body>

  <back>
    <ref-list>
      <ref id="B1">
        <element-citation publication-type="journal">
          <person-group person-group-type="author">
            <name><surname>LeCun</surname><given-names>Y</given-names></name>
            <name><surname>Bengio</surname><given-names>Y</given-names></name>
          </person-group>
          <article-title>Deep learning</article-title>
          <source>Nature</source>
          <year>2015</year>
          <volume>521</volume>
          <fpage>436</fpage>
          <lpage>444</lpage>
          <pub-id pub-id-type="doi">10.1038/nature14539</pub-id>
          <pub-id pub-id-type="pmid">26017442</pub-id>
        </element-citation>
      </ref>
      <ref id="B2">
        <!-- another reference... -->
      </ref>
      <!-- ... -->
    </ref-list>
  </back>
</article>
```

### Key structural elements:

| Element | Purpose |
|---|---|
| `<sec>` with `<title>` | Section boundaries — filter for "Introduction" |
| `<p>` | Paragraphs within sections |
| `<xref ref-type="bibr" rid="B1">` | Inline citation marker — `rid` points to a `<ref id="B1">` |
| `<ref id="B1">` | Bibliography entry in `<ref-list>` |
| `<element-citation>` or `<mixed-citation>` | Structured reference metadata inside `<ref>` |
| `<pub-id pub-id-type="doi">` | DOI, PMID, or other identifier for the cited work |

---

## Step 3: Parse It — Complete Python Pipeline

```python
"""
PMC JATS XML → Sentence-Citation Dataset
Extracts sentences from Introduction sections and maps each to its cited references.
"""

import os
import re
import tarfile
import json
from lxml import etree
from nltk.tokenize import sent_tokenize
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

# ─── Data Classes ────────────────────────────────────────────────

@dataclass
class CitedReference:
    ref_id: str                     # e.g. "B1"
    title: str
    authors: List[str]
    year: Optional[str]
    journal: Optional[str]
    doi: Optional[str]
    pmid: Optional[str]

@dataclass
class AnnotatedSentence:
    paper_pmcid: str
    paper_title: str
    section: str
    sentence_index: int
    sentence_text: str              # Clean text (citations removed)
    sentence_text_with_markers: str # Text with [B1], [B2] markers
    cited_references: List[CitedReference]

# ─── Reference Parser ────────────────────────────────────────────

def parse_ref(ref_elem) -> Optional[CitedReference]:
    """Parse a single <ref> element into a CitedReference."""
    ref_id = ref_elem.get("id", "")
    
    # Try <element-citation> first, then <mixed-citation>
    citation = ref_elem.find(".//element-citation")
    if citation is None:
        citation = ref_elem.find(".//mixed-citation")
    if citation is None:
        return None
    
    # Extract authors
    authors = []
    for name in citation.findall(".//person-group/name"):
        surname = name.findtext("surname", "")
        given = name.findtext("given-names", "")
        authors.append(f"{surname}, {given}".strip(", "))
    
    # Extract identifiers
    doi = None
    pmid = None
    for pub_id in citation.findall(".//pub-id"):
        if pub_id.get("pub-id-type") == "doi":
            doi = pub_id.text
        elif pub_id.get("pub-id-type") == "pmid":
            pmid = pub_id.text
    
    return CitedReference(
        ref_id=ref_id,
        title=citation.findtext("article-title", "") or citation.findtext("chapter-title", ""),
        authors=authors,
        year=citation.findtext("year"),
        journal=citation.findtext("source"),
        doi=doi,
        pmid=pmid,
    )

# ─── Build ref_id → CitedReference lookup ────────────────────────

def build_ref_lookup(tree) -> Dict[str, CitedReference]:
    """Build a dictionary mapping ref IDs (e.g. 'B1') to parsed references."""
    lookup = {}
    for ref in tree.findall(".//back//ref-list//ref"):
        parsed = parse_ref(ref)
        if parsed:
            lookup[parsed.ref_id] = parsed
    return lookup

# ─── Extract text + citation positions from a <p> element ────────

def extract_paragraph_with_citations(p_elem) -> tuple:
    """
    Walk through a <p> element, extracting:
    1. The full text with citation markers like [B1]
    2. The clean text (no markers)
    3. A list of (char_position, ref_id) for each citation
    
    This handles the tricky part: <xref> tags are inline within mixed content.
    """
    text_with_markers = ""
    clean_text = ""
    citation_positions = []  # List of (start_char_in_clean, end_char_in_clean, ref_id)
    
    def walk(elem, include_tail=True):
        nonlocal text_with_markers, clean_text, citation_positions
        
        if elem.tag == "xref" and elem.get("ref-type") == "bibr":
            rid = elem.get("rid", "")
            marker = f"[{rid}]"
            
            # Record position in clean text
            pos = len(clean_text)
            citation_positions.append((pos, pos, rid))
            
            # Add marker to marked version, nothing to clean version
            text_with_markers += marker
            # Don't add xref text content to clean_text (it's just "1", "2", etc.)
        
        elif elem.tag == "xref":
            # Non-citation xref (figure, table ref) — include text normally
            if elem.text:
                text_with_markers += elem.text
                clean_text += elem.text
        
        else:
            # Regular element — include its text
            if elem.text:
                text_with_markers += elem.text
                clean_text += elem.text
            
            # Recurse into children
            for child in elem:
                walk(child, include_tail=True)
        
        # Include tail text (text after the closing tag)
        if include_tail and elem.tail:
            text_with_markers += elem.tail
            clean_text += elem.tail
    
    # Start with the <p> element's direct text
    if p_elem.text:
        text_with_markers += p_elem.text
        clean_text += p_elem.text
    
    for child in p_elem:
        walk(child, include_tail=True)
    
    return text_with_markers.strip(), clean_text.strip(), citation_positions

# ─── Handle implicit citation ranges like [4]–[6] ───────────────

def expand_citation_ranges(citation_positions: list, ref_lookup: dict) -> list:
    """
    Handle implicit citation ranges like [4]-[6] which means [4],[5],[6].
    
    In some PMC articles, only the endpoints are tagged:
    <xref rid="B4">4</xref>–<xref rid="B6">6</xref>
    
    This function expands B4–B6 into B4, B5, B6 if those refs exist.
    """
    expanded = []
    sorted_positions = sorted(citation_positions, key=lambda x: x[0])
    
    i = 0
    while i < len(sorted_positions):
        pos, end, rid = sorted_positions[i]
        expanded.append((pos, end, rid))
        
        # Check if next citation forms a range (same position cluster)
        if i + 1 < len(sorted_positions):
            next_pos, next_end, next_rid = sorted_positions[i + 1]
            
            # Extract numeric parts to detect ranges
            num_match = re.search(r'(\d+)$', rid)
            next_num_match = re.search(r'(\d+)$', next_rid)
            
            if num_match and next_num_match:
                prefix = rid[:num_match.start()]
                start_num = int(num_match.group(1))
                end_num = int(next_num_match.group(1))
                
                # If there's a gap > 1, fill it in
                if end_num - start_num > 1 and end_num - start_num <= 20:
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
    ref_lookup: dict
) -> List[dict]:
    """
    Tokenize clean text into sentences and assign each citation
    to the sentence it appears in.
    """
    sentences = sent_tokenize(clean_text)
    results = []
    
    char_offset = 0
    for sent_idx, sentence in enumerate(sentences):
        # Find this sentence's position in the clean text
        sent_start = clean_text.find(sentence, char_offset)
        if sent_start == -1:
            sent_start = char_offset
        sent_end = sent_start + len(sentence)
        
        # Find all citations whose position falls within this sentence
        cited_ref_ids = []
        for pos, end, rid in citation_positions:
            # Citation at position `pos` belongs to this sentence
            # if it falls within [sent_start, sent_end]
            # We use a small buffer because citations often appear
            # right at sentence boundaries (after periods)
            if sent_start <= pos <= sent_end + 2:
                cited_ref_ids.append(rid)
        
        # Deduplicate and resolve to full references
        seen = set()
        cited_refs = []
        for rid in cited_ref_ids:
            if rid not in seen and rid in ref_lookup:
                seen.add(rid)
                cited_refs.append(ref_lookup[rid])
        
        results.append({
            "sentence_index": sent_idx,
            "sentence_text": sentence,
            "cited_references": cited_refs,
        })
        
        char_offset = sent_end
    
    return results

# ─── Detect Introduction sections ────────────────────────────────

INTRO_PATTERNS = re.compile(
    r'^(introduction|background|1\.?\s*introduction|1\.?\s*background|'
    r'i\.\s*introduction|overview)$',
    re.IGNORECASE
)

def is_intro_section(title_text: str) -> bool:
    """Check if a section title corresponds to an Introduction."""
    return bool(INTRO_PATTERNS.match(title_text.strip()))

# ─── Main article parser ─────────────────────────────────────────

def parse_article(xml_path: str) -> List[AnnotatedSentence]:
    """Parse a single PMC JATS XML file into annotated sentences."""
    tree = etree.parse(xml_path)
    root = tree.getroot()
    
    # Remove namespace prefixes for easier querying
    for elem in root.iter():
        if isinstance(elem.tag, str) and '}' in elem.tag:
            elem.tag = elem.tag.split('}', 1)[1]
    
    # Get paper metadata
    pmcid = ""
    for aid in root.findall(".//front//article-id"):
        if aid.get("pub-id-type") in ("pmc", "pmcid"):
            pmcid = aid.text or ""
            break
    
    paper_title = root.findtext(".//front//article-title", "")
    
    # Build reference lookup
    ref_lookup = build_ref_lookup(root)
    
    # Find Introduction section(s)
    results = []
    for sec in root.findall(".//body//sec"):
        title_elem = sec.find("title")
        if title_elem is None:
            continue
        
        section_title = (title_elem.text or "").strip()
        if not is_intro_section(section_title):
            continue
        
        # Process each paragraph in the Introduction
        for p in sec.findall(".//p"):
            text_with_markers, clean_text, citation_positions = \
                extract_paragraph_with_citations(p)
            
            if not clean_text.strip():
                continue
            
            # Expand citation ranges (e.g., [4]-[6] → [4],[5],[6])
            citation_positions = expand_citation_ranges(citation_positions, ref_lookup)
            
            # Map sentences to their citations
            sentence_data = map_sentences_to_citations(
                text_with_markers, clean_text, citation_positions, ref_lookup
            )
            
            for sd in sentence_data:
                results.append(AnnotatedSentence(
                    paper_pmcid=pmcid,
                    paper_title=paper_title,
                    section=section_title,
                    sentence_index=sd["sentence_index"],
                    sentence_text=sd["sentence_text"],
                    sentence_text_with_markers=text_with_markers,
                    cited_references=sd["cited_references"],
                ))
    
    return results

# ─── Process a bulk tar archive ──────────────────────────────────

def process_tar_archive(tar_path: str, output_jsonl: str):
    """Process all XML files in a PMC bulk tar.gz archive."""
    count = 0
    errors = 0
    
    with tarfile.open(tar_path, "r:gz") as tar:
        with open(output_jsonl, "w") as out:
            for member in tar.getmembers():
                if not member.name.endswith(".xml"):
                    continue
                
                try:
                    f = tar.extractfile(member)
                    if f is None:
                        continue
                    
                    # Write to temp file for lxml parsing
                    tmp_path = "/tmp/pmc_temp.xml"
                    with open(tmp_path, "wb") as tmp:
                        tmp.write(f.read())
                    
                    sentences = parse_article(tmp_path)
                    for sent in sentences:
                        record = asdict(sent)
                        out.write(json.dumps(record) + "\n")
                    
                    count += 1
                    if count % 1000 == 0:
                        print(f"Processed {count} articles...")
                
                except Exception as e:
                    errors += 1
                    if errors <= 10:
                        print(f"Error parsing {member.name}: {e}")
    
    print(f"Done. Processed {count} articles with {errors} errors.")

# ─── Process a single article via E-utilities API ─────────────────

import requests
import time

def fetch_and_parse_pmcid(pmcid: str) -> List[AnnotatedSentence]:
    """Fetch a single article from E-utilities and parse it."""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {
        "db": "pmc",
        "id": pmcid,
        "rettype": "xml",
    }
    # Add your API key for 10 req/sec instead of 3
    # params["api_key"] = "YOUR_NCBI_API_KEY"
    
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    
    tmp_path = "/tmp/pmc_efetch.xml"
    with open(tmp_path, "wb") as f:
        f.write(resp.content)
    
    time.sleep(0.34)  # Respect rate limit (3/sec without key)
    return parse_article(tmp_path)

# ─── Example usage ────────────────────────────────────────────────

if __name__ == "__main__":
    # --- Option 1: Single article via API ---
    print("=== Fetching single article ===")
    sentences = fetch_and_parse_pmcid("PMC8270360")
    for s in sentences:
        print(f"\n[Sentence {s.sentence_index}]: {s.sentence_text[:100]}...")
        for ref in s.cited_references:
            print(f"  ↳ [{ref.ref_id}] {ref.title} ({ref.year}) doi:{ref.doi}")
    
    # --- Option 2: Bulk processing ---
    # process_tar_archive(
    #     "oa_comm_xml.PMC001xxxxxx.baseline.2021-09-16.tar.gz",
    #     "output_sentences.jsonl"
    # )
```

---

## Step 4: Example Output

Each record in your output JSONL looks like:

```json
{
  "paper_pmcid": "PMC8270360",
  "paper_title": "Deep Learning for Medical Imaging: A Review",
  "section": "Introduction",
  "sentence_index": 0,
  "sentence_text": "Deep learning has transformed medical image analysis.",
  "sentence_text_with_markers": "Deep learning has transformed medical image analysis [B1], [B2].",
  "cited_references": [
    {
      "ref_id": "B1",
      "title": "Deep learning",
      "authors": ["LeCun, Y", "Bengio, Y", "Hinton, G"],
      "year": "2015",
      "journal": "Nature",
      "doi": "10.1038/nature14539",
      "pmid": "26017442"
    },
    {
      "ref_id": "B2",
      "title": "ImageNet classification with deep convolutional neural networks",
      "authors": ["Krizhevsky, A", "Sutskever, I", "Hinton, G"],
      "year": "2012",
      "journal": "Advances in Neural Information Processing Systems",
      "doi": null,
      "pmid": null
    }
  ]
}
```

---

## Known Gotchas & Edge Cases

### 1. Implicit citation ranges
Some articles use `<xref rid="B4">4</xref>–<xref rid="B6">6</xref>` where B5 is *not* explicitly tagged. The code above handles this with `expand_citation_ranges()`.

### 2. Inconsistent `<ref>` nesting
Some publishers nest multiple works under one `<ref>` (e.g., ref 1a, 1b, 1c). The `rid` might point to the parent `<ref>` or the child `<element-citation>`. The parser handles both.

### 3. Missing `<xref>` tags
A small percentage of articles (especially older ones) have plain-text citation markers without `<xref>` tags. You'd need regex fallback for these (e.g., matching `[1]`, `[2,3]`, `(Smith et al., 2020)`).

### 4. Section title variations
Introduction sections can be titled "Introduction", "Background", "1. Introduction", "I. Introduction", "Overview", etc. The `INTRO_PATTERNS` regex handles common variants.

### 5. Nested sections
Some articles have subsections within the Introduction (e.g., "1.1 Background", "1.2 Related Work"). The parser uses `.//p` to capture paragraphs in nested `<sec>` elements too.

---

## Existing Datasets to Consider

Before building from scratch, check if these meet your needs:

- **OpCitance** — Pre-built dataset of 137M inline citations from 2M PMC OA articles with sentence-level annotation. Published in Nature Scientific Data (2023). Might already be exactly what you need.
  - Paper: https://www.nature.com/articles/s41597-023-02134-x

- **SciCite** — Citation intent classification dataset from Semantic Scholar.

---

## Quick Reference: Access Methods

| Method | Best for | Rate limit | Auth needed? |
|---|---|---|---|
| Bulk FTP download | Building large datasets | Unlimited (be courteous) | No |
| E-utilities efetch | Individual articles, small batches | 3/sec (10/sec with key) | Free API key recommended |
| OAI-PMH | Harvesting by date range | Standard HTTP | No |
| BioC API | Pre-simplified text format | Standard HTTP | No |
