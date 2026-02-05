"""OpenAI ChatGPT integration for query generation."""

import os
from typing import Optional

from openai import OpenAI

from .base import QueryGenerator, QUERY_GENERATION_PROMPT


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

    def generate_queries(self, proposal: str) -> list[str]:
        """Generate search queries using ChatGPT.

        Args:
            proposal: Research proposal text

        Returns:
            List of search queries

        Raises:
            RuntimeError: If API call fails
        """
        prompt = QUERY_GENERATION_PROMPT.format(proposal=proposal)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert research assistant helping generate academic search queries.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=500,
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI API call failed: {e}")

        content = response.choices[0].message.content or ""
        return self._parse_queries(content)
