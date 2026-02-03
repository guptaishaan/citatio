"""DeepSeek LLM integration for query generation."""

import os

from openai import OpenAI

from .base import QueryGenerator, QUERY_GENERATION_PROMPT


class DeepSeekQueryGenerator(QueryGenerator):
    """Query generator using DeepSeek API (OpenAI-compatible)."""

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: str | None = None,
    ):
        """Initialize DeepSeek client.

        Args:
            model: DeepSeek model name (default: deepseek-chat)
            api_key: DeepSeek API key (defaults to DEEPSEEK_API_KEY env var)
        """
        self.model = model
        self.client = OpenAI(
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )

    def generate_queries(self, proposal: str) -> list[str]:
        """Generate search queries using DeepSeek.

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
            raise RuntimeError(f"DeepSeek API call failed: {e}")

        content = response.choices[0].message.content or ""
        return self._parse_queries(content)
