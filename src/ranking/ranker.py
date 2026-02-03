"""Template ranking algorithm for search results."""

from typing import Any


class RankingAlgorithm:
    """Template ranking algorithm for academic papers.

    This is a placeholder implementation. Override the score() method
    to implement custom ranking logic.
    """

    def score(self, work: dict[str, Any]) -> float:
        """Calculate relevance score for a work.

        Args:
            work: Normalized work object

        Returns:
            Relevance score (higher is better)

        Note:
            This is a placeholder implementation that returns 0.
            Override this method to implement actual ranking logic.
        """
        # Placeholder: return 0 for all works
        # Future implementations could consider:
        # - Citation count
        # - Publication year (recency)
        # - Author reputation
        # - Journal impact factor
        # - Text similarity to original proposal
        return 0.0


def rank_results(
    works: list[dict[str, Any]],
    k: int = 10,
    algorithm: RankingAlgorithm | None = None,
) -> list[dict[str, Any]]:
    """Rank works and return top K results.

    Args:
        works: List of normalized work objects
        k: Number of top results to return
        algorithm: Ranking algorithm to use (default: RankingAlgorithm)

    Returns:
        Top K works sorted by relevance score
    """
    if algorithm is None:
        algorithm = RankingAlgorithm()

    # Score all works
    scored_works = [(work, algorithm.score(work)) for work in works]

    # Sort by score descending
    scored_works.sort(key=lambda x: x[1], reverse=True)

    # Return top K
    return [work for work, score in scored_works[:k]]
