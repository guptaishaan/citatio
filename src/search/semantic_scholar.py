"""Semantic Scholar API client for academic paper search."""

import os
from typing import Any, Optional

import requests


class SemanticScholarClient:
    """Client for Semantic Scholar Academic Graph API."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1"

    FIELDS = "title,abstract,authors,year,citationCount,externalIds,url,publicationTypes"

    def __init__(self, api_key: Optional[str] = None):
        """Initialize Semantic Scholar client.

        Args:
            api_key: S2 API key (defaults to S2_API_KEY env var)
        """
        self.api_key = api_key or os.getenv("S2_API_KEY")
        self.session = requests.Session()
        if self.api_key:
            self.session.headers["x-api-key"] = self.api_key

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

        try:
            response = self.session.get(
                f"{self.BASE_URL}/paper/search",
                params=params,
                timeout=30,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Semantic Scholar search failed: {e}")

        data = response.json()
        return [
            self._normalize_result(paper)
            for paper in data.get("data", [])
            if paper is not None
        ]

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
