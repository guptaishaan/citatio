"""Abstract base class for LLM query generators."""

from abc import ABC, abstractmethod


QUERY_GENERATION_PROMPT = """You are an expert research assistant. Given a research proposal, generate 3-5 search queries optimized for academic databases like OpenAlex and Google Scholar.

Guidelines:
- Focus on key concepts, methodologies, and domain-specific terms
- Use Boolean operators (AND, OR) where helpful
- Include variations of important terms
- Avoid overly broad or overly specific queries
- Each query should target a different aspect of the research

Research Proposal:
{proposal}

Output ONLY the search queries, one per line, without numbering or explanations."""


class QueryGenerator(ABC):
    """Abstract base class for LLM-based query generators."""

    @abstractmethod
    def generate_queries(self, proposal: str) -> list[str]:
        """Generate search queries from a research proposal.

        Args:
            proposal: Research proposal text (~200 words)

        Returns:
            List of 3-5 search queries optimized for academic databases
        """
        pass

    def _parse_queries(self, response: str) -> list[str]:
        """Parse LLM response into list of queries.

        Args:
            response: Raw LLM response text

        Returns:
            List of cleaned queries
        """
        lines = response.strip().split("\n")
        queries = []
        for line in lines:
            line = line.strip()
            # Skip empty lines
            if not line:
                continue
            # Remove common numbering patterns
            if line[0].isdigit() and (line[1] == "." or line[1] == ")"):
                line = line[2:].strip()
            elif line[0] == "-":
                line = line[1:].strip()
            if line:
                queries.append(line)
        return queries[:5]  # Limit to 5 queries max
