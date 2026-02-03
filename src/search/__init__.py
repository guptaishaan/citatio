"""Search integrations for academic databases."""

from .openalex import OpenAlexClient
from .google_scholar import GoogleScholarClient

__all__ = ["OpenAlexClient", "GoogleScholarClient"]
