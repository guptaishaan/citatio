"""Google Scholar search via SerpAPI."""

import os
import time
from typing import Any, Optional

import requests


class GoogleScholarClient:
    """Client for Google Scholar search via SerpAPI."""

    BASE_URL = "https://serpapi.com/search"
    MAX_RETRIES = 3
    MIN_REQUEST_INTERVAL = 1.0  # SerpAPI can be aggressive about rate limits

    def __init__(self, api_key: Optional[str] = None):
        """Initialize Google Scholar client.

        Args:
            api_key: SerpAPI key (defaults to SERPAPI_API_KEY env var)
        """
        self.api_key = api_key or os.getenv("SERPAPI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "SerpAPI key required. Set SERPAPI_API_KEY environment variable."
            )
        self._last_request = 0.0

    def _rate_limit(self):
        """Enforce minimum interval between requests."""
        elapsed = time.time() - self._last_request
        if elapsed < self.MIN_REQUEST_INTERVAL:
            time.sleep(self.MIN_REQUEST_INTERVAL - elapsed)
        self._last_request = time.time()

    def search(
        self,
        query: str,
        num: int = 10,
        start: int = 0,
        as_ylo: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Search Google Scholar.

        Args:
            query: Search query string
            num: Number of results (max 20 per request)
            start: Starting result index
            as_ylo: Filter results from this year onwards

        Returns:
            List of normalized result objects
        """
        params: dict[str, Any] = {
            "engine": "google_scholar",
            "q": query,
            "api_key": self.api_key,
            "num": min(num, 20),
            "start": start,
        }

        if as_ylo:
            params["as_ylo"] = as_ylo

        for attempt in range(self.MAX_RETRIES):
            self._rate_limit()
            try:
                response = requests.get(self.BASE_URL, params=params, timeout=30)
                if response.status_code == 429:
                    wait = min(2 ** attempt * 2, 30)
                    time.sleep(wait)
                    continue
                response.raise_for_status()
            except requests.exceptions.RequestException as e:
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Google Scholar search failed: {e}")

            data = response.json()

            if "error" in data:
                raise RuntimeError(f"SerpAPI error: {data['error']}")

            return [
                self._normalize_result(result)
                for result in data.get("organic_results", [])
            ]

        # All retries exhausted (e.g. repeated 429s)
        return []

    def _normalize_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Normalize Google Scholar result to unified format.

        Args:
            result: Raw SerpAPI result object

        Returns:
            Normalized result dictionary
        """
        # Parse authors from publication info
        authors = []
        pub_info = result.get("publication_info", {})
        if "authors" in pub_info:
            authors = [a.get("name", "") for a in pub_info["authors"] if a.get("name")]
        elif "summary" in pub_info:
            # Try to extract authors from summary (format: "Author1, Author2 - Journal, Year")
            summary = pub_info["summary"]
            if " - " in summary:
                author_part = summary.split(" - ")[0]
                authors = [a.strip() for a in author_part.split(",")]

        # Extract year from publication info
        year = None
        summary = pub_info.get("summary", "")
        # Look for 4-digit year pattern
        import re

        year_match = re.search(r"\b(19|20)\d{2}\b", summary)
        if year_match:
            year = int(year_match.group())

        # Extract DOI if available
        doi = None
        link = result.get("link", "")
        if "doi.org/" in link:
            doi = link

        # Extract citation count
        citations = None
        inline_links = result.get("inline_links", {})
        cited_by = inline_links.get("cited_by", {})
        if "total" in cited_by:
            citations = cited_by["total"]

        return {
            "title": result.get("title", ""),
            "authors": authors,
            "year": year,
            "abstract": result.get("snippet"),
            "doi": doi,
            "url": result.get("link", ""),
            "source": "google_scholar",
            "citations": citations,
            "raw": result,
        }
