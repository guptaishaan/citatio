"""Abstract base class for LLM query generators."""

from abc import ABC, abstractmethod


CLAIM_QUERY_PROMPT = """
You are an expert research assistant. Given an excerpt from the Introduction/Literature Review of a research paper, generate ONE academic search query for EACH distinct claim.

Your queries must be optimized for academic keyword search engines like OpenAlex and Google Scholar.

Rules for identifying claims:
- Treat each 1–3 lines as a candidate claim segment.
- If adjacent lines clearly express the same claim, merge them into one claim.
- Skip non-claims: headings, transitions, purely rhetorical statements, and formatting.
- If a segment contains multiple claims, split it and output multiple queries.

Rules for queries (optimize for OpenAlex/Scholar retrieval):
- Output exactly ONE query per claim (one line per query).
- 6–14 words per query.
- Use keyword-style noun phrases (not full sentences).
- Include 2–4 highly specific technical terms from the claim verbatim (prefer domain + method/phenomenon).
- Include a methodology/approach term when the claim implies one (e.g., "randomized trial", "systematic review", "graph neural network", "difference-in-differences").
- Include a concrete context/target when present (population, setting, task, material, disease, dataset).
- Add variations of an important term ONLY when it increases recall:
  - Use at most ONE OR-group in parentheses, e.g., (\"supply chain\" OR logistics)
- Use quotes for multiword phrases when helpful (2–4 words).
- Use AND/OR only when it improves precision; avoid overly broad connectors.
- Avoid overly broad queries (single generic term) and overly specific queries (paper-specific acronyms, section references).
- Do not include citations like [1], author names, years, or phrases like "this paper".
- Do not include explanations, numbering, bullets, or any extra text.

OUTPUT:
Return ONLY the search queries, one per line, in the same order as the claims appear.

EXCERPT:
{excerpt}
"""


class QueryGenerator(ABC):
    """Abstract base class for LLM-based query generators."""

    @abstractmethod
    def generate_queries(self, excerpt: str) -> list[str]:
        """Generate search queries from a research paper excerpt.

        Args:
            excerpt: Research paper excerpt from Introduction/Literature Review section

        Returns:
            List of search queries, one per distinct claim found in the excerpt
        """
        pass

    def _parse_queries(self, response: str) -> list[str]:
        """Parse LLM response into list of queries.

        Args:
            response: Raw LLM response text

        Returns:
            List of cleaned queries
        """
        if not response or not response.strip():
            return []
        
        lines = response.strip().split("\n")
        queries = []
        for line in lines:
            line = line.strip()
            # Skip empty lines
            if not line:
                continue
            
            # Skip lines that look like explanations or headers
            if line.lower().startswith(("here", "output", "queries:", "the queries", "following")):
                continue
            
            # Remove common numbering patterns (with length check to avoid IndexError)
            if len(line) > 1 and line[0].isdigit() and (line[1] == "." or line[1] == ")"):
                line = line[2:].strip()
            elif len(line) > 0 and line[0] == "-":
                line = line[1:].strip()
            
            # Skip if line is too short (likely not a query) or too long (likely explanation)
            if line and 5 <= len(line) <= 200:
                queries.append(line)
        
        return queries  # Return all queries (one per claim)
