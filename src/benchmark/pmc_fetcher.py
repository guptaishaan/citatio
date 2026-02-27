"""E-Utilities API client for searching and fetching PMC Open Access articles."""

import os
import time

import requests


FIELD_QUERIES: dict[str, list[str]] = {
    "medicine": [
        '"systematic review"[Title] AND "clinical trial"[Abstract] AND open access[filter]',
        '"meta-analysis"[Title] AND "randomized"[Abstract] AND open access[filter]',
        '"cohort study"[Title] AND "treatment"[Abstract] AND open access[filter]',
    ],
    "biology_genomics": [
        '"genome-wide association"[Title/Abstract] AND open access[filter]',
        '"genomics"[Title] AND "sequencing"[Abstract] AND open access[filter]',
        '"transcriptomics"[Title] OR "proteomics"[Title] AND open access[filter]',
    ],
    "computer_science": [
        '"machine learning"[Title] AND "deep learning"[Abstract] AND open access[filter]',
        '"natural language processing"[Title] AND open access[filter]',
        '"neural network"[Title] AND "classification"[Abstract] AND open access[filter]',
    ],
    "psychology": [
        '"cognitive behavioral"[Title/Abstract] AND open access[filter]',
        '"mental health"[Title] AND "intervention"[Abstract] AND open access[filter]',
        '"anxiety"[Title] AND "depression"[Abstract] AND open access[filter]',
    ],
    "environmental_science": [
        '"climate change"[Title] AND "biodiversity"[Abstract] AND open access[filter]',
        '"ecosystem"[Title] AND "conservation"[Abstract] AND open access[filter]',
        '"environmental pollution"[Title] AND open access[filter]',
    ],
    "chemistry": [
        '"catalysis"[Title] AND "reaction"[Abstract] AND open access[filter]',
        '"molecular dynamics"[Title] AND "simulation"[Abstract] AND open access[filter]',
        '"nanoparticles"[Title] AND "synthesis"[Abstract] AND open access[filter]',
    ],
    "physics": [
        '"quantum computing"[Title] AND open access[filter]',
        '"quantum simulation"[Title] AND open access[filter]',
        '"superconductivity"[Title] OR "topological"[Title] AND open access[filter]',
    ],
    "engineering": [
        '"biomedical engineering"[Title] AND open access[filter]',
        '"tissue engineering"[Title] AND "scaffold"[Abstract] AND open access[filter]',
        '"drug delivery"[Title] AND "nanoparticle"[Abstract] AND open access[filter]',
    ],
    "social_sciences": [
        '"public health"[Title] AND "inequality"[Abstract] AND open access[filter]',
        '"socioeconomic"[Title] AND "health"[Abstract] AND open access[filter]',
        '"epidemiology"[Title] AND "risk factors"[Abstract] AND open access[filter]',
    ],
    "neuroscience": [
        '"neuroimaging"[Title] AND open access[filter]',
        '"functional connectivity"[Title] AND "brain"[Abstract] AND open access[filter]',
        '"neurodegeneration"[Title] AND "biomarker"[Abstract] AND open access[filter]',
    ],
}


class PMCFetcher:
    """Client for NCBI E-Utilities API to search and fetch PMC articles."""

    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("NCBI_API_KEY")
        self._rate_delay = 0.1 if self.api_key else 0.34
        self._last_request = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < self._rate_delay:
            time.sleep(self._rate_delay - elapsed)
        self._last_request = time.time()

    def _base_params(self) -> dict:
        params = {}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def search(self, query: str, retmax: int = 20) -> list[str]:
        """Search PMC for articles matching the query.

        Args:
            query: PubMed Central search query
            retmax: Maximum number of results to return

        Returns:
            List of PMCIDs (e.g. ["PMC1234567", ...])
        """
        self._rate_limit()

        params = {
            **self._base_params(),
            "db": "pmc",
            "term": query,
            "retmax": retmax,
            "retmode": "json",
        }

        resp = requests.get(f"{self.BASE_URL}/esearch.fcgi", params=params)
        resp.raise_for_status()
        data = resp.json()

        id_list = data.get("esearchresult", {}).get("idlist", [])
        return [f"PMC{uid}" for uid in id_list]

    def fetch_xml(self, pmcid: str) -> bytes:
        """Fetch the full JATS XML for a single PMC article.

        Args:
            pmcid: PMC identifier (e.g. "PMC1234567")

        Returns:
            Raw XML bytes

        Raises:
            requests.HTTPError: If the fetch fails
        """
        self._rate_limit()

        # Strip "PMC" prefix for the API
        uid = pmcid.replace("PMC", "")

        params = {
            **self._base_params(),
            "db": "pmc",
            "id": uid,
            "rettype": "xml",
        }

        resp = requests.get(f"{self.BASE_URL}/efetch.fcgi", params=params)
        resp.raise_for_status()
        return resp.content

    def search_field(
        self, field: str, retmax_per_query: int = 50
    ) -> list[str]:
        """Search all sub-queries for a field and return deduplicated PMCIDs.

        Args:
            field: Field name from FIELD_QUERIES
            retmax_per_query: Max results per sub-query

        Returns:
            Deduplicated list of PMCIDs
        """
        queries = FIELD_QUERIES[field]
        seen = set()
        result = []
        for query in queries:
            pmcids = self.search(query, retmax=retmax_per_query)
            for pmcid in pmcids:
                if pmcid not in seen:
                    seen.add(pmcid)
                    result.append(pmcid)
        return result

    def fetch_batch(self, pmcids: list[str]) -> dict[str, bytes]:
        """Fetch XML for multiple PMC articles with error handling.

        Args:
            pmcids: List of PMC identifiers

        Returns:
            Dict mapping pmcid -> xml_bytes (only successful fetches)
        """
        results = {}
        for pmcid in pmcids:
            try:
                xml_bytes = self.fetch_xml(pmcid)
                results[pmcid] = xml_bytes
            except Exception as e:
                print(f"  Warning: Failed to fetch {pmcid}: {e}")
        return results
