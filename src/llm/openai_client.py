"""OpenAI ChatGPT integration for query generation."""

import os
from typing import Optional

from openai import OpenAI

from .base import QueryGenerator, CLAIM_QUERY_PROMPT


class OpenAIQueryGenerator(QueryGenerator):
    """Query generator using OpenAI ChatGPT API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
    ):
        """Initialize OpenAI client.

        Args:
            model: OpenAI model name (default: gpt-4o-mini)
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        self.model = model
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def generate_queries(self, excerpt: str) -> list[str]:
        """Generate search queries using ChatGPT.

        Args:
            excerpt: Research paper excerpt from Introduction/Literature Review

        Returns:
            List of search queries, one per distinct claim

        Raises:
            RuntimeError: If API call fails
        """
        prompt = CLAIM_QUERY_PROMPT.format(excerpt=excerpt)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert research assistant. Generate ONLY search queries, one per line, with no explanations or extra text.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=2000,  # Increased for multiple claims
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI API call failed: {e}")

        content = response.choices[0].message.content or ""
        queries = self._parse_queries(content)
        
        # Debug: log raw response if no queries parsed
        if not queries:
            print(f"Warning: No queries parsed from LLM response. Raw response preview:")
            print(f"  {content[:200]}...")
        
        return queries
