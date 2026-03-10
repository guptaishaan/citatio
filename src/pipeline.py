"""Main pipeline orchestrator for research paper discovery."""

import logging
from typing import Any, Optional

from .llm import (
    QueryGenerator,
    OllamaQueryGenerator,
    OpenAIQueryGenerator,
    DeepSeekQueryGenerator,
)
from .search import OpenAlexClient, GoogleScholarClient, SemanticScholarClient
from .ranking import rank_candidates, DEFAULT_SOURCE_WEIGHTS

log = logging.getLogger(__name__)


class ResearchPipeline:
    """Orchestrates the research paper discovery pipeline."""

    LLM_PROVIDERS = {
        "ollama": OllamaQueryGenerator,
        "openai": OpenAIQueryGenerator,
        "deepseek": DeepSeekQueryGenerator,
    }

    def __init__(self, verbose: bool = True):
        """Initialize pipeline with search clients.

        Args:
            verbose: If True, print detailed progress to stdout (for interactive use).
                     If False, only log at DEBUG level (for batch/eval use).
        """
        self._openalex = None
        self._google_scholar = None
        self._semantic_scholar = None
        self.verbose = verbose

    @property
    def openalex(self) -> OpenAlexClient:
        """Lazy-load OpenAlex client."""
        if self._openalex is None:
            self._openalex = OpenAlexClient()
        return self._openalex

    @property
    def google_scholar(self) -> GoogleScholarClient:
        """Lazy-load Google Scholar client."""
        if self._google_scholar is None:
            self._google_scholar = GoogleScholarClient()
        return self._google_scholar

    @property
    def semantic_scholar(self) -> SemanticScholarClient:
        """Lazy-load Semantic Scholar client."""
        if self._semantic_scholar is None:
            self._semantic_scholar = SemanticScholarClient()
        return self._semantic_scholar

    def generate_queries(
        self,
        excerpt: str,
        llm_provider: str = "openai",
        **llm_kwargs,
    ) -> list[str]:
        """Generate search queries from research paper excerpt.

        Args:
            excerpt: Research paper excerpt from Introduction/Literature Review section
            llm_provider: LLM provider name ("ollama", "openai", "deepseek")
            **llm_kwargs: Additional arguments for LLM constructor

        Returns:
            List of generated search queries, one per distinct claim

        Raises:
            ValueError: If unknown LLM provider
        """
        if llm_provider not in self.LLM_PROVIDERS:
            raise ValueError(
                f"Unknown LLM provider: {llm_provider}. "
                f"Available: {list(self.LLM_PROVIDERS.keys())}"
            )

        generator = self.LLM_PROVIDERS[llm_provider](**llm_kwargs)
        return generator.generate_queries(excerpt)

    def search_openalex(
        self,
        queries: list[str],
        per_page: int = 25,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Search OpenAlex for all queries.

        Args:
            queries: List of search queries
            per_page: Results per query
            **kwargs: Additional OpenAlex search parameters

        Returns:
            Combined list of results from all queries
        """
        all_results = []
        seen_ids = set()

        for query in queries:
            try:
                results = self.openalex.search_works(query, per_page=per_page, **kwargs)
                for result in results:
                    # Attach originating query so we can trace results back to claims
                    if "matched_query" not in result:
                        result["matched_query"] = query

                    # Deduplicate by OpenAlex ID
                    work_id = result.get("raw", {}).get("id")
                    if work_id and work_id not in seen_ids:
                        seen_ids.add(work_id)
                        all_results.append(result)
            except Exception as e:
                log.warning("OpenAlex search failed for query '%s': %s", query, e)

        return all_results

    def search_google_scholar(
        self,
        queries: list[str],
        num: int = 10,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Search Google Scholar for all queries.

        Args:
            queries: List of search queries
            num: Results per query
            **kwargs: Additional Google Scholar search parameters

        Returns:
            Combined list of results from all queries
        """
        all_results = []
        seen_urls = set()

        for query in queries:
            try:
                results = self.google_scholar.search(query, num=num, **kwargs)
                for result in results:
                    # Attach originating query so we can trace results back to claims
                    if "matched_query" not in result:
                        result["matched_query"] = query

                    # Deduplicate by URL
                    url = result.get("url")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        all_results.append(result)
            except Exception as e:
                log.warning("Google Scholar search failed for query '%s': %s", query, e)

        return all_results

    def search_semantic_scholar(
        self,
        queries: list[str],
        limit: int = 20,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Search Semantic Scholar for all queries.

        Args:
            queries: List of search queries
            limit: Results per query
            **kwargs: Additional Semantic Scholar search parameters

        Returns:
            Combined list of results from all queries
        """
        all_results = []
        seen_ids = set()

        for query in queries:
            try:
                results = self.semantic_scholar.search(query, limit=limit, **kwargs)
                for result in results:
                    if "matched_query" not in result:
                        result["matched_query"] = query

                    # Deduplicate by Semantic Scholar paperId
                    paper_id = result.get("raw", {}).get("paperId")
                    if paper_id and paper_id not in seen_ids:
                        seen_ids.add(paper_id)
                        all_results.append(result)
            except Exception as e:
                log.warning("Semantic Scholar search failed for query '%s': %s", query, e)

        return all_results

    def _deduplicate_results(
        self,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Deduplicate results by DOI when available.

        Args:
            results: Combined results from multiple sources

        Returns:
            Deduplicated results, preferring OpenAlex entries
        """
        by_doi: dict[str, dict[str, Any]] = {}
        no_doi: list[dict[str, Any]] = []

        for result in results:
            doi = result.get("doi")
            if doi:
                # Prefer OpenAlex results (usually more complete metadata)
                if doi not in by_doi or result.get("source") == "openalex":
                    by_doi[doi] = result
            else:
                no_doi.append(result)

        return list(by_doi.values()) + no_doi

    def run(
        self,
        excerpt: str,
        llm_provider: str = "openai",
        llm_kwargs: Optional[dict[str, Any]] = None,
        top_k: int = 10,
        openalex_per_page: int = 25,
        scholar_num: int = 10,
        s2_limit: int = 20,
        search_openalex: bool = True,
        search_scholar: bool = True,
        search_s2: bool = True,
        source_weights: Optional[dict[str, float]] = None,
        **search_kwargs,
    ) -> dict[str, Any]:
        """Run the full research discovery pipeline.

        Args:
            excerpt: Research paper excerpt from Introduction/Literature Review section
            llm_provider: LLM provider for query generation
            top_k: Number of top results to return per claim
            openalex_per_page: Results per query for OpenAlex
            scholar_num: Results per query for Google Scholar
            s2_limit: Results per query for Semantic Scholar
            search_openalex: Whether to search OpenAlex
            search_scholar: Whether to search Google Scholar
            search_s2: Whether to search Semantic Scholar
            source_weights: Per-source score multipliers (see DEFAULT_SOURCE_WEIGHTS)
            **search_kwargs: Additional search parameters

        Returns:
            Dictionary containing:
            - queries: Generated search queries (one per distinct claim)
            - claims: Per-claim ranked results [{claim, results}, ...]
            - candidates: Union of all per-claim candidates (for citation graph)
            - openalex_count: Total OpenAlex results across all claims
            - scholar_count: Total Google Scholar results across all claims
            - s2_count: Total Semantic Scholar results across all claims
        """
        # Generate queries
        if self.verbose:
            print(f"Generating queries using {llm_provider}...")
        queries = self.generate_queries(excerpt, llm_provider, **(llm_kwargs or {}))

        if not queries:
            raise ValueError(
                "No queries generated. The LLM may have failed to parse the excerpt, "
                "or the response format was unexpected. Try checking the excerpt format."
            )

        if self.verbose:
            print(f"Generated {len(queries)} queries")
            shown = queries if len(queries) <= 5 else queries[:3]
            for i, q in enumerate(shown, 1):
                print(f"  {i}. {q[:80]}")
            if len(queries) > 5:
                print(f"  ... and {len(queries) - 3} more")
        log.debug("Generated %d queries", len(queries))

        claims = []
        all_candidates = []
        openalex_count = 0
        scholar_count = 0
        s2_count = 0

        for qi, query in enumerate(queries, 1):
            log.debug("Claim %d/%d: %s", qi, len(queries), query[:80])
            query_results = []

            # Search OpenAlex for this claim
            if search_openalex:
                oa_results = self.search_openalex(
                    [query], per_page=openalex_per_page, **search_kwargs
                )
                openalex_count += len(oa_results)
                query_results.extend(oa_results)

            # Search Google Scholar for this claim
            if search_scholar:
                try:
                    gs_results = self.search_google_scholar(
                        [query], num=scholar_num, **search_kwargs
                    )
                    scholar_count += len(gs_results)
                    query_results.extend(gs_results)
                except (ValueError, RuntimeError) as e:
                    log.warning("Skipping Google Scholar for claim %d: %s", qi, e)

            # Search Semantic Scholar for this claim
            if search_s2:
                try:
                    s2_results = self.search_semantic_scholar(
                        [query], limit=s2_limit, **search_kwargs
                    )
                    s2_count += len(s2_results)
                    query_results.extend(s2_results)
                except (ValueError, RuntimeError) as e:
                    log.warning("Skipping Semantic Scholar for claim %d: %s", qi, e)

            # Deduplicate within this claim's pool
            unique = self._deduplicate_results(query_results)

            if self.verbose:
                print(f"  Claim {qi}/{len(queries)}: "
                      f"OA={openalex_count} GS={scholar_count} S2={s2_count} "
                      f"unique={len(unique)}")

            # Rank against this specific claim's text
            top = rank_candidates(query_text=query, candidates=unique, top_k=top_k, source_weights=source_weights)
            claims.append({"claim": query, "results": top})

            all_candidates.extend(unique)

        # Deduplicate the global candidates list (for citation graph)
        all_candidates = self._deduplicate_results(all_candidates)
        if self.verbose:
            print(f"Total unique candidates: {len(all_candidates)}")

        return {
            "queries": queries,
            "claims": claims,
            "candidates": all_candidates,
            "openalex_count": openalex_count,
            "scholar_count": scholar_count,
            "s2_count": s2_count,
            "total_unique": len(all_candidates),
        }
