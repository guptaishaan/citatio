"""Semantic Scholar API client for academic paper search."""

import os
import time
from typing import Any, Optional

import requests


class SemanticScholarClient:
    """Client for Semantic Scholar Academic Graph API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1"

    FIELDS = "title,abstract,authors,year,citationCount,externalIds,url,publicationTypes"

    MAX_RETRIES = 3
    # S2 limits: 1 req/s without key, 10 req/s with key
    MIN_REQUEST_INTERVAL_NO_KEY = 1.1
    MIN_REQUEST_INTERVAL_KEY = 0.15

    def __init__(self, api_key: Optional[str] = None):
        """Initialize Semantic Scholar client.

        Args:
            api_key: S2 API key (defaults to S2_API_KEY env var)
        """
        self.api_key = api_key or os.getenv("S2_API_KEY")
        self.session = requests.Session()
        if self.api_key:
            self.session.headers["x-api-key"] = self.api_key
        self._min_interval = (
            self.MIN_REQUEST_INTERVAL_KEY if self.api_key
            else self.MIN_REQUEST_INTERVAL_NO_KEY
        )
        self._last_request = 0.0

    def _rate_limit(self):
        """Enforce minimum interval between requests."""
        elapsed = time.time() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request = time.time()

    def search(
        self,
        query: str,
        limit: int = 20,
        offset: int = 0,
        year: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Search for papers in Semantic Scholar.

        Args:
            query: Search query string
            limit: Number of results (max 100 per request)
            offset: Starting result index
            year: Year filter (e.g. "2020-" for 2020 onwards, "2018-2022")

        Returns:
            List of normalized paper objects
        """
        params: dict[str, Any] = {
            "query": query,
            "limit": min(limit, 100),
            "offset": offset,
            "fields": self.FIELDS,
        }

        if year:
            params["year"] = year

        for attempt in range(self.MAX_RETRIES):
            self._rate_limit()
            try:
                response = self.session.get(
                    f"{self.BASE_URL}/paper/search",
                    params=params,
                    timeout=30,
                )
                if response.status_code == 429:
                    wait = min(2 ** attempt * 2, 30)
                    time.sleep(wait)
                    continue
                response.raise_for_status()
                data = response.json()
                return [
                    self._normalize_result(paper)
                    for paper in data.get("data", [])
                    if paper is not None
                ]
            except requests.exceptions.RequestException as e:
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Semantic Scholar search failed: {e}")

        # All retries exhausted (e.g. repeated 429s)
        return []

    def _normalize_result(self, paper: dict[str, Any]) -> dict[str, Any]:
        """Normalize Semantic Scholar paper to unified format.

        Args:
            paper: Raw Semantic Scholar paper object

        Returns:
            Normalized paper dictionary
        """
        authors = [
            a.get("name", "")
            for a in paper.get("authors", [])
            if a.get("name")
        ]

        external_ids = paper.get("externalIds") or {}
        doi_id = external_ids.get("DOI")
        doi = f"https://doi.org/{doi_id}" if doi_id else None

        url = doi or paper.get("url") or ""

        return {
            "title": paper.get("title", ""),
            "authors": authors,
            "year": paper.get("year"),
            "abstract": paper.get("abstract"),
            "doi": doi,
            "url": url,
            "source": "semantic_scholar",
            "citations": paper.get("citationCount"),
            "raw": paper,
        }
