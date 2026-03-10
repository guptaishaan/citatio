"""Run the ASES pipeline on the benchmark dataset and compute recall/precision/MRR."""

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from ..pipeline import ResearchPipeline


# ─── Matching utilities ─────────────────────────────────────────

def normalize_doi(doi: str | None) -> str | None:
    """Normalize a DOI for comparison."""
    if not doi:
        return None
    doi = doi.strip().lower()
    # Strip common prefixes
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:", "doi.org/"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    return doi


def normalize_title(title: str | None) -> str:
    """Normalize a title for comparison."""
    if not title:
        return ""
    title = title.lower()
    title = re.sub(r"[^\w\s]", "", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def fuzzy_title_match(a: str, b: str, threshold: float = 0.85) -> bool:
    """Check if two titles match using Jaccard similarity on word tokens."""
    tokens_a = set(normalize_title(a).split())
    tokens_b = set(normalize_title(b).split())
    if not tokens_a or not tokens_b:
        return False
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    similarity = len(intersection) / len(union)
    return similarity >= threshold


def result_matches_reference(result: dict, ref: dict) -> bool:
    """Check if a pipeline result matches a ground-truth reference.

    Tries DOI match first, then falls back to fuzzy title matching.
    """
    # DOI match (most reliable)
    result_doi = normalize_doi(result.get("doi"))
    ref_doi = normalize_doi(ref.get("doi"))
    if result_doi and ref_doi and result_doi == ref_doi:
        return True

    # Fuzzy title match (fallback)
    result_title = result.get("title", "")
    ref_title = ref.get("title", "")
    if result_title and ref_title:
        return fuzzy_title_match(result_title, ref_title)

    return False


# ─── Metric functions ───────────────────────────────────────────

def compute_recall_at_k(results: list[dict], ground_truth: list[dict], k: int) -> float:
    """Fraction of ground-truth refs found in the top-k results."""
    if not ground_truth:
        return 0.0
    top_k = results[:k]
    found = 0
    for gt_ref in ground_truth:
        for result in top_k:
            if result_matches_reference(result, gt_ref):
                found += 1
                break
    return found / len(ground_truth)


def compute_precision_at_k(results: list[dict], ground_truth: list[dict], k: int) -> float:
    """Fraction of top-k results that match a ground-truth ref."""
    top_k = results[:k]
    if not top_k:
        return 0.0
    matched = 0
    for result in top_k:
        for gt_ref in ground_truth:
            if result_matches_reference(result, gt_ref):
                matched += 1
                break
    return matched / len(top_k)


def compute_reciprocal_rank(results: list[dict], ground_truth: list[dict]) -> float:
    """1/rank of the first result that matches any ground-truth ref."""
    for i, result in enumerate(results):
        for gt_ref in ground_truth:
            if result_matches_reference(result, gt_ref):
                return 1.0 / (i + 1)
    return 0.0


# ─── Evaluator ───────────────────────────────────────────────────

class BenchmarkEvaluator:
    """Evaluates the ASES pipeline against the PMC benchmark dataset."""

    def __init__(
        self,
        llm_provider: str = "deepseek",
        top_k: int = 10,
        search_openalex: bool = True,
        search_scholar: bool = True,
        fuzzy_threshold: float = 0.85,
        llm_kwargs: dict | None = None,
    ):
        self.llm_provider = llm_provider
        self.top_k = top_k
        self.search_openalex = search_openalex
        self.search_scholar = search_scholar
        self.fuzzy_threshold = fuzzy_threshold
        self.llm_kwargs = llm_kwargs or {}
        self.pipeline = ResearchPipeline(verbose=False)

    def _collect_results_for_sentence(self, sentence_text: str) -> list[dict]:
        """Run the pipeline on a sentence and collect deduplicated results."""
        try:
            output = self.pipeline.run(
                excerpt=sentence_text,
                llm_provider=self.llm_provider,
                llm_kwargs=self.llm_kwargs,
                top_k=self.top_k,
                search_openalex=self.search_openalex,
                search_scholar=self.search_scholar,
            )
        except Exception as e:
            print(f"    [error] {e}")
            return []

        # Collect all results across claims, deduplicate by DOI
        all_results = []
        seen_dois = set()
        seen_titles = set()

        for claim_data in output.get("claims", []):
            for result in claim_data.get("results", []):
                doi = normalize_doi(result.get("doi"))
                title_norm = normalize_title(result.get("title"))

                # Deduplicate
                if doi and doi in seen_dois:
                    continue
                if not doi and title_norm in seen_titles:
                    continue

                if doi:
                    seen_dois.add(doi)
                if title_norm:
                    seen_titles.add(title_norm)
                all_results.append(result)

        return all_results

    def evaluate(
        self,
        dataset_path: str,
        output_path: str | None = None,
        max_papers: int | None = None,
        max_papers_per_field: int | None = None,
        max_sentences_per_paper: int | None = 5,
        seed: int | None = 42,
    ) -> dict:
        """Evaluate the pipeline against the benchmark dataset.

        Args:
            dataset_path: Path to the JSONL benchmark dataset
            output_path: Optional path to write results JSON
            max_papers: Limit total number of papers to evaluate
            max_papers_per_field: Limit number of papers per field
            max_sentences_per_paper: Limit sentences per paper (default 5, None for all)
            seed: Random seed for sentence sampling (None for no shuffling)

        Returns:
            Dictionary with overall, by-field, and per-paper metrics
        """
        dataset_path = Path(dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        # Load dataset
        papers = []
        with open(dataset_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    papers.append(json.loads(line))

        # Per-field sampling
        if max_papers_per_field:
            field_counts: dict[str, int] = {}
            sampled = []
            for paper in papers:
                field = paper.get("field", "unknown")
                field_counts[field] = field_counts.get(field, 0) + 1
                if field_counts[field] <= max_papers_per_field:
                    sampled.append(paper)
            papers = sampled

        if max_papers:
            papers = papers[:max_papers]

        print(f"Evaluating {len(papers)} papers | provider={self.llm_provider} "
              f"top_k={self.top_k} | OpenAlex={self.search_openalex} "
              f"Scholar={self.search_scholar}")
        if max_sentences_per_paper:
            print(f"Sampling up to {max_sentences_per_paper} sentences per paper "
                  f"(seed={seed})")
        print()

        rng = random.Random(seed) if seed is not None else random.Random()

        k_values = [1, 3, 5, 10]
        all_sentence_metrics = []
        field_metrics = defaultdict(list)
        paper_summaries = []
        eval_start = time.time()

        for paper_idx, paper in enumerate(papers):
            pmcid = paper["pmcid"]
            field = paper.get("field", "unknown")
            print(f"[{paper_idx+1}/{len(papers)}] {pmcid} ({field}) — "
                  f"{paper['title'][:70]}")

            # Filter to sentences with citations and valid ground-truth
            cited_sentences = [
                s for s in paper["sentences"]
                if s.get("cited_ref_ids") and s.get("cited_references")
            ]

            total_cited = len(cited_sentences)

            # Sample sentences randomly instead of taking the first N
            if max_sentences_per_paper and len(cited_sentences) > max_sentences_per_paper:
                cited_sentences = rng.sample(cited_sentences, max_sentences_per_paper)

            print(f"  {len(cited_sentences)}/{total_cited} cited sentences selected")

            paper_sentence_metrics = []

            for sent_idx, sentence in enumerate(cited_sentences):
                text = sentence["sentence_text"]
                gt_refs = sentence.get("cited_references", [])

                if not gt_refs:
                    continue

                results = self._collect_results_for_sentence(text)

                # Compute metrics
                sent_metrics = {"sentence_index": sentence["sentence_index"]}
                for k in k_values:
                    sent_metrics[f"recall@{k}"] = compute_recall_at_k(
                        results, gt_refs, k
                    )
                    sent_metrics[f"precision@{k}"] = compute_precision_at_k(
                        results, gt_refs, k
                    )
                sent_metrics["mrr"] = compute_reciprocal_rank(results, gt_refs)
                sent_metrics["num_gt_refs"] = len(gt_refs)
                sent_metrics["num_results"] = len(results)

                r5 = sent_metrics["recall@5"]
                p5 = sent_metrics["precision@5"]
                mrr = sent_metrics["mrr"]
                print(f"    s{sent_idx+1}: {len(results)} results, "
                      f"{len(gt_refs)} GT | "
                      f"R@5={r5:.2f} P@5={p5:.2f} MRR={mrr:.2f}")

                paper_sentence_metrics.append(sent_metrics)
                all_sentence_metrics.append(sent_metrics)
                field_metrics[field].append(sent_metrics)

            # Per-paper summary
            if paper_sentence_metrics:
                paper_summary = {
                    "pmcid": pmcid,
                    "title": paper["title"],
                    "field": field,
                    "num_sentences": len(paper_sentence_metrics),
                }
                for k in k_values:
                    paper_summary[f"avg_recall@{k}"] = _mean(
                        [m[f"recall@{k}"] for m in paper_sentence_metrics]
                    )
                    paper_summary[f"avg_precision@{k}"] = _mean(
                        [m[f"precision@{k}"] for m in paper_sentence_metrics]
                    )
                paper_summary["avg_mrr"] = _mean(
                    [m["mrr"] for m in paper_sentence_metrics]
                )
                paper_summaries.append(paper_summary)
                print(f"  => paper avg: R@5={paper_summary['avg_recall@5']:.3f} "
                      f"MRR={paper_summary['avg_mrr']:.3f}")

        elapsed = time.time() - eval_start

        # Overall aggregation
        overall = {"num_papers": len(papers), "num_sentences": len(all_sentence_metrics)}
        for k in k_values:
            overall[f"avg_recall@{k}"] = _mean(
                [m[f"recall@{k}"] for m in all_sentence_metrics]
            )
            overall[f"avg_precision@{k}"] = _mean(
                [m[f"precision@{k}"] for m in all_sentence_metrics]
            )
        overall["avg_mrr"] = _mean([m["mrr"] for m in all_sentence_metrics])

        # By-field aggregation
        by_field = {}
        for field_name, metrics_list in field_metrics.items():
            field_summary = {"num_sentences": len(metrics_list)}
            for k in k_values:
                field_summary[f"avg_recall@{k}"] = _mean(
                    [m[f"recall@{k}"] for m in metrics_list]
                )
                field_summary[f"avg_precision@{k}"] = _mean(
                    [m[f"precision@{k}"] for m in metrics_list]
                )
            field_summary["avg_mrr"] = _mean([m["mrr"] for m in metrics_list])
            by_field[field_name] = field_summary

        result = {
            "overall": overall,
            "by_field": by_field,
            "per_paper": paper_summaries,
        }

        # Print summary
        print(f"\n{'='*60}")
        print(f"RESULTS — {overall['num_papers']} papers, "
              f"{overall['num_sentences']} sentences, {elapsed:.0f}s")
        print(f"{'='*60}")
        for k in k_values:
            print(
                f"  Recall@{k}: {overall[f'avg_recall@{k}']:.3f}  "
                f"Precision@{k}: {overall[f'avg_precision@{k}']:.3f}"
            )
        print(f"  MRR: {overall['avg_mrr']:.3f}")

        if by_field:
            print(f"\nBy field:")
            for fname, fsummary in sorted(by_field.items()):
                print(
                    f"  {fname}: R@5={fsummary['avg_recall@5']:.3f} "
                    f"MRR={fsummary['avg_mrr']:.3f} "
                    f"(n={fsummary['num_sentences']})"
                )

        # Save if requested
        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                json.dump(result, f, indent=2)
            print(f"\nResults saved to {out}")

        return result


def _mean(values: list[float]) -> float:
    """Compute mean, returning 0.0 for empty lists."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the ASES pipeline against the PMC benchmark dataset",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/benchmark/pmc_benchmark.jsonl",
        help="Path to the benchmark JSONL dataset",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation results JSON",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="deepseek",
        help="LLM provider for query generation (default: deepseek)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name for the LLM provider",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top results to evaluate (default: 10)",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Maximum total number of papers to evaluate",
    )
    parser.add_argument(
        "--max-papers-per-field",
        type=int,
        default=None,
        help="Maximum number of papers to evaluate per field",
    )
    parser.add_argument(
        "--max-sentences-per-paper",
        type=int,
        default=5,
        help="Maximum cited sentences to evaluate per paper (default: 5, 0 for all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sentence sampling (default: 42)",
    )
    parser.add_argument(
        "--openalex-only",
        action="store_true",
        help="Only search OpenAlex (skip Google Scholar)",
    )
    parser.add_argument(
        "--scholar-only",
        action="store_true",
        help="Only search Google Scholar (skip OpenAlex)",
    )
    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.85,
        help="Jaccard similarity threshold for fuzzy title matching (default: 0.85)",
    )

    args = parser.parse_args()
    load_dotenv()

    llm_kwargs = {}
    if args.model:
        llm_kwargs["model"] = args.model

    search_openalex = not args.scholar_only
    search_scholar = not args.openalex_only

    evaluator = BenchmarkEvaluator(
        llm_provider=args.provider,
        top_k=args.top_k,
        search_openalex=search_openalex,
        search_scholar=search_scholar,
        fuzzy_threshold=args.fuzzy_threshold,
        llm_kwargs=llm_kwargs,
    )

    output_path = args.output
    if output_path is None:
        output_path = "data/benchmark/evaluation_results.json"

    evaluator.evaluate(
        dataset_path=args.dataset,
        output_path=output_path,
        max_papers=args.max_papers,
        max_papers_per_field=args.max_papers_per_field,
        max_sentences_per_paper=args.max_sentences_per_paper or None,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
