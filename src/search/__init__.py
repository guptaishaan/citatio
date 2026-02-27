"""Search integrations for academic databases."""

from .openalex import OpenAlexClient
from .google_scholar import GoogleScholarClient
from .semantic_scholar import SemanticScholarClient

__all__ = ["OpenAlexClient", "GoogleScholarClient", "SemanticScholarClient"]
