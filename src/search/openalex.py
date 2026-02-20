"""OpenAlex API client for academic paper search."""

import os
from typing import Any, Optional

import requests


class OpenAlexClient:
    """Client for OpenAlex API."""

    BASE_URL = "https://api.openalex.org"

    def __init__(self, api_key: Optional[str] = None, email: Optional[str] = None):
        """Initialize OpenAlex client.

        Args:
            api_key: OpenAlex API key (optional, for higher rate limits)
            email: Contact email for polite pool (recommended)
        """
        self.api_key = api_key or os.getenv("OPENALEX_API_KEY")
        self.email = email
        self.session = requests.Session()
        if self.email:
            self.session.headers["User-Agent"] = f"mailto:{self.email}"

    def search_works(
        self,
        query: str,
        per_page: int = 25,
        page: int = 1,
        filter: Optional[str] = None,
        sort: Optional[str] = None,
        from_publication_date: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Search for works in OpenAlex.

        Args:
            query: Search query string
            per_page: Number of results per page (max 200)
            page: Page number (1-indexed)
            filter: OpenAlex filter string
            sort: Sort order (e.g., "cited_by_count:desc")
            from_publication_date: Filter by publication date (YYYY-MM-DD)

        Returns:
            List of normalized work objects
        """
        params: dict[str, Any] = {
            "search": query,
            "per_page": min(per_page, 200),
            "page": page,
        }

        if self.api_key:
            params["api_key"] = self.api_key

        if filter:
            params["filter"] = filter
        elif from_publication_date:
            params["filter"] = f"from_publication_date:{from_publication_date}"

        if sort:
            params["sort"] = sort

        try:
            response = self.session.get(
                f"{self.BASE_URL}/works",
                params=params,
                timeout=30,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"OpenAlex search failed: {e}")

        data = response.json()
        return [self._normalize_work(work) for work in data.get("results", [])]

    def _normalize_work(self, work: dict[str, Any]) -> dict[str, Any]:
        """Normalize OpenAlex work to unified format.

        Args:
            work: Raw OpenAlex work object

        Returns:
            Normalized work dictionary
        """
        # Extract author names
        authors = []
        for authorship in work.get("authorships", []):
            author = authorship.get("author", {})
            name = author.get("display_name")
            if name:
                authors.append(name)

        # Get primary URL
        url = work.get("doi") or work.get("id", "")
        if url.startswith("https://doi.org/"):
            url = url

        return {
            "title": work.get("title", ""),
            "authors": authors,
            "year": work.get("publication_year"),
            "abstract": self._reconstruct_abstract(work.get("abstract_inverted_index")),
            "doi": work.get("doi"),
            "url": url,
            "source": "openalex",
            "citations": work.get("cited_by_count"),
            "raw": work,
        }

    def _reconstruct_abstract(
        self, inverted_index: Optional[dict[str, list[int]]]
    ) -> Optional[str]:
        """Reconstruct abstract from OpenAlex inverted index format.

        Args:
            inverted_index: OpenAlex abstract inverted index

        Returns:
            Reconstructed abstract text or None
        """
        if not inverted_index:
            return None

        # Build word position mapping
        words: dict[int, str] = {}
        for word, positions in inverted_index.items():
            for pos in positions:
                words[pos] = word

        # Reconstruct text
        if not words:
            return None

        max_pos = max(words.keys())
        abstract_words = [words.get(i, "") for i in range(max_pos + 1)]
        return " ".join(abstract_words)
