"""PDF text extraction utilities."""

import re
from pathlib import Path
from typing import Optional

try:
    import pdfplumber
except ImportError:
    pdfplumber = None


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract all text from a PDF file.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Extracted text as a string

    Raises:
        ImportError: If pdfplumber is not installed
        FileNotFoundError: If PDF file doesn't exist
        RuntimeError: If PDF extraction fails
    """
    if pdfplumber is None:
        raise ImportError(
            "pdfplumber is required for PDF extraction. "
            "Install it with: pip install pdfplumber"
        )

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    try:
        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n\n".join(text_parts)
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from PDF {pdf_path}: {e}")


def extract_intro_lit_review(text: str) -> Optional[str]:
    """Attempt to extract Introduction/Literature Review section from full paper text.

    This function tries to find and extract only the Introduction and Literature Review
    sections, filtering out abstracts, footnotes, headers, and other non-content text.

    Args:
        text: Full paper text

    Returns:
        Extracted section text, or None if not found
    """
    # Clean up common PDF extraction artifacts
    text = _clean_pdf_text(text)
    
    # Expanded section header patterns (more flexible)
    intro_patterns = [
        # Numbered formats: "1. Introduction", "1 Introduction", "I. Introduction"
        r"(?i)^\s*(?:\d+|[IVX]+)\.?\s*(?:introduction|introduction\s+and\s+background)",
        # Standalone headers
        r"(?i)^\s*introduction\s*$",
        r"(?i)^\s*INTRODUCTION\s*$",
        # Alternative names
        r"(?i)^\s*(?:background|overview)\s*$",
    ]

    # Find introduction start
    intro_start = None
    intro_match = None
    for pattern in intro_patterns:
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            # Check if this looks like a real section header (not in middle of sentence)
            match_text = match.group(0).strip()
            # Skip if it's part of a longer line (likely not a header)
            line_start = text.rfind('\n', 0, match.start()) + 1
            line_end = text.find('\n', match.end())
            if line_end == -1:
                line_end = len(text)
            full_line = text[line_start:line_end].strip()
            
            # If the match is the main content of the line, it's likely a header
            if len(full_line) < len(match_text) + 50:  # Allow some padding
                intro_start = match.end()  # Start after the header
                intro_match = match
                break

    if intro_start is None:
        return None

    # Find end markers (common sections after intro/lit review)
    end_patterns = [
        r"(?i)^\s*(?:\d+|[IVX]+)\.?\s*(?:methodology|methods|method|methodology\s+and\s+materials)",
        r"(?i)^\s*(?:methodology|methods|method)\s*$",
        r"(?i)^\s*(?:\d+|[IVX]+)\.?\s*(?:results|experiments|evaluation|experimental\s+setup)",
        r"(?i)^\s*(?:results|experiments)\s*$",
        # Sometimes methodology comes right after intro
        r"(?i)^\s*(?:\d+|[IVX]+)\.?\s*(?:2\.?\s*)?(?:methodology|methods)",
    ]

    intro_end = len(text)
    for pattern in end_patterns:
        match = re.search(pattern, text[intro_start:], re.MULTILINE)
        if match:
            # Verify it's a real section header
            match_pos = intro_start + match.start()
            line_start = text.rfind('\n', intro_start, match_pos) + 1
            line_end = text.find('\n', match_pos)
            if line_end == -1:
                line_end = len(text)
            full_line = text[line_start:line_end].strip()
            
            if len(full_line) < len(match.group(0)) + 50:
                intro_end = match_pos
                break

    extracted = text[intro_start:intro_end].strip()
    
    # Additional cleanup
    extracted = _remove_footnotes_and_artifacts(extracted)
    
    # Minimum length check (should be substantial)
    if len(extracted) < 200:  # Increased minimum
        return None
    
    return extracted


def _clean_pdf_text(text: str) -> str:
    """Clean common PDF extraction artifacts."""
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Remove common header/footer patterns (page numbers, etc.)
    # Lines that are just numbers or very short
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip lines that are just page numbers or very short
        if stripped.isdigit() and len(stripped) < 4:
            continue
        # Skip lines that are just dashes or separators
        if re.match(r'^[-=_]{3,}$', stripped):
            continue
        cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def _remove_footnotes_and_artifacts(text: str) -> str:
    """Remove footnotes, citations in brackets, and other artifacts."""
    # Remove footnote markers like [1], [2-5], etc. at end of sentences
    text = re.sub(r'\[\d+(?:-\d+)?(?:,\s*\d+)*\]', '', text)
    
    # Remove standalone citation lines (lines that are mostly citations)
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip lines that are mostly citations/references
        if re.match(r'^\[.*\]\s*$', stripped) and len(stripped) < 100:
            continue
        # Skip lines that look like figure/table captions
        if re.match(r'^(?:Figure|Fig\.|Table|Tab\.)\s+\d+', stripped, re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def process_pdf_folder(folder_path: Path) -> list[tuple[str, str]]:
    """Process all PDF files in a folder.

    Args:
        folder_path: Path to folder containing PDF files

    Returns:
        List of tuples: (filename, extracted_text)

    Raises:
        FileNotFoundError: If folder doesn't exist
    """
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    if not folder_path.is_dir():
        raise ValueError(f"Path is not a directory: {folder_path}")

    pdf_files = sorted(folder_path.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in {folder_path}")

    results = []
    for pdf_file in pdf_files:
        try:
            text = extract_text_from_pdf(pdf_file)
            results.append((pdf_file.name, text))
            print(f"  ✓ Extracted {len(text)} characters from {pdf_file.name}")
        except Exception as e:
            print(f"  ✗ Failed to extract {pdf_file.name}: {e}")
            continue

    return results
