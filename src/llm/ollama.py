"""Ollama LLM integration for local query generation."""

import requests

from .base import QueryGenerator, CLAIM_QUERY_PROMPT


class OllamaQueryGenerator(QueryGenerator):
    """Query generator using local Ollama API."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ):
        """Initialize Ollama client.

        Args:
            model: Ollama model name (default: llama3.2)
            base_url: Ollama API base URL
        """
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate_queries(self, excerpt: str) -> list[str]:
        """Generate search queries using Ollama.

        Args:
            excerpt: Research paper excerpt from Introduction/Literature Review

        Returns:
            List of search queries, one per distinct claim

        Raises:
            ConnectionError: If Ollama is not running
            RuntimeError: If generation fails
        """
        prompt = CLAIM_QUERY_PROMPT.format(excerpt=excerpt)

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=120,
            )
            response.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Please ensure Ollama is running."
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}")

        data = response.json()
        return self._parse_queries(data.get("response", ""))
