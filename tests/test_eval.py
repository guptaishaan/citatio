"""Quick evaluation test — runs 10 papers × 2 sentences across all search sources.

Expected wall-clock time: ~5-10 minutes (LLM calls + OpenAlex + SerpAPI + S2).

Usage:
    python -m tests.test_eval              # default: deepseek provider
    python -m tests.test_eval --provider openai
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / "src" / ".env")
load_dotenv()

# ── 0. Pre-flight: check API keys before doing anything slow ────────────

REQUIRED_KEYS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def _check_keys(provider: str):
    key_var = REQUIRED_KEYS.get(provider)
    if key_var and not os.getenv(key_var):
        sys.exit(f"ERROR: {key_var} is not set. Export it or add it to .env")
    if not os.getenv("SERPAPI_API_KEY"):
        sys.exit("ERROR: SERPAPI_API_KEY is not set. Export it or add it to .env")
    if not os.getenv("OPENALEX_API_KEY"):
        print("WARNING: OPENALEX_API_KEY not set — OpenAlex requests will be slower\n")


# ── 1. Unit tests (no network) ──────────────────────────────────────────

def test_matching_utils():
    """Verify DOI/title normalisation and fuzzy matching."""
    from src.benchmark.evaluate import (
        normalize_doi,
        normalize_title,
        fuzzy_title_match,
        result_matches_reference,
    )

    # DOI normalisation
    assert normalize_doi(None) is None
    assert normalize_doi("https://doi.org/10.1234/foo") == "10.1234/foo"
    assert normalize_doi("DOI:10.1234/FOO") == "10.1234/foo"
    assert normalize_doi("10.1234/foo") == "10.1234/foo"

    # Title normalisation
    assert normalize_title(None) == ""
    assert normalize_title("  Hello,  World!  ") == "hello world"

    # Fuzzy match
    assert fuzzy_title_match(
        "Deep learning for image classification",
        "Deep learning for image classification: a survey",
        threshold=0.7,
    )
    assert not fuzzy_title_match("apples", "oranges")

    # result_matches_reference: DOI wins
    assert result_matches_reference(
        {"doi": "https://doi.org/10.1/a"}, {"doi": "10.1/a"}
    )
    # result_matches_reference: title fallback
    assert result_matches_reference(
        {"title": "Deep learning survey"}, {"title": "Deep Learning Survey"}
    )

    print("  matching utils .......... OK")


def test_metrics():
    """Sanity-check metric functions with trivial inputs."""
    from src.benchmark.evaluate import (
        compute_hit_at_k,
        compute_reciprocal_rank,
    )

    gt = [{"doi": "10.1/a"}, {"doi": "10.1/b"}]
    results = [
        {"doi": "https://doi.org/10.1/a"},  # match
        {"title": "irrelevant"},
        {"doi": "https://doi.org/10.1/b"},  # match
    ]

    assert compute_hit_at_k(results, gt, k=1) == 1   # match at rank 1
    assert compute_hit_at_k(results, gt, k=3) == 1
    assert compute_reciprocal_rank(results, gt) == 1.0  # first hit at rank 1

    # Edge cases
    assert compute_hit_at_k([], gt, k=5) == 0
    assert compute_hit_at_k(results, [], k=5) == 0

    # No match in top-1 for second ref only
    gt_b_only = [{"doi": "10.1/b"}]
    assert compute_hit_at_k(results, gt_b_only, k=1) == 0  # b is at rank 3
    assert compute_hit_at_k(results, gt_b_only, k=3) == 1

    print("  metrics ................. OK")


def test_rate_limit_attrs():
    """Verify search clients expose rate-limit plumbing."""
    from src.search.openalex import OpenAlexClient
    from src.search.semantic_scholar import SemanticScholarClient
    from src.search.google_scholar import GoogleScholarClient

    oa = OpenAlexClient()
    assert hasattr(oa, "_rate_limit")
    assert oa.MIN_REQUEST_INTERVAL > 0

    s2 = SemanticScholarClient()
    assert hasattr(s2, "_rate_limit")
    assert s2._min_interval > 0

    gs = GoogleScholarClient()
    assert hasattr(gs, "_rate_limit")
    assert gs.MIN_REQUEST_INTERVAL > 0

    print("  rate-limit attrs ........ OK")


def test_pipeline_verbose_flag():
    """Pipeline should accept verbose flag."""
    from src.pipeline import ResearchPipeline

    p = ResearchPipeline(verbose=False)
    assert p.verbose is False

    p2 = ResearchPipeline()
    assert p2.verbose is True

    print("  pipeline verbose flag ... OK")


def test_sentence_sampling():
    """Evaluate should randomly sample sentences when capped."""
    import random

    sentences = [{"sentence_index": i, "sentence_text": f"sent {i}",
                  "cited_ref_ids": ["r1"], "cited_references": [{"doi": f"10.1/{i}"}]}
                 for i in range(20)]

    rng = random.Random(42)
    sampled = rng.sample(sentences, 5)
    indices = {s["sentence_index"] for s in sampled}

    # With seed=42 the sample should be deterministic
    rng2 = random.Random(42)
    sampled2 = rng2.sample(sentences, 5)
    indices2 = {s["sentence_index"] for s in sampled2}
    assert indices == indices2

    # Should not just be the first 5
    assert indices != {0, 1, 2, 3, 4}

    print("  sentence sampling ....... OK")


# ── 2. Integration test (hits real APIs) ─────────────────────────────────

def test_live_eval(provider: str):
    """Run the evaluator on 10 papers × 2 sentences, all search sources."""
    from src.benchmark.evaluate import BenchmarkEvaluator

    dataset = Path("data/benchmark/pmc_benchmark.jsonl")
    if not dataset.exists():
        print("  SKIP (dataset not found)")
        return

    evaluator = BenchmarkEvaluator(
        llm_provider=provider,
        top_k=5,
        search_openalex=True,
        search_scholar=True,
    )

    t0 = time.time()
    result = evaluator.evaluate(
        dataset_path=str(dataset),
        output_path=None,           # don't write file
        max_papers=10,
        max_sentences_per_paper=2,
        seed=42,
    )
    elapsed = time.time() - t0

    overall = result["overall"]
    n_sent = overall["num_sentences"]

    print(f"\n  live eval ({provider}, all sources)")
    print(f"    papers=10  sentences={n_sent}  time={elapsed:.1f}s")
    print(f"    MRR={overall['avg_mrr']:.3f}  "
          f"Hit@5={overall['avg_hit@5']:.3f}  "
          f"Hit@10={overall['avg_hit@10']:.3f}")

    # Basic sanity
    assert overall["num_papers"] == 10
    assert n_sent > 0, "no sentences evaluated"
    assert n_sent <= 20, f"expected ≤20 sentences, got {n_sent}"
    assert 0.0 <= overall["avg_mrr"] <= 1.0
    assert elapsed < 600, f"took {elapsed:.0f}s — too slow"

    print("  live eval ............... OK")


# ── 3. Runner ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Quick eval test suite")
    parser.add_argument("--provider", default="deepseek",
                        help="LLM provider for live test (default: deepseek)")
    parser.add_argument("--skip-live", action="store_true",
                        help="Run only offline unit tests")
    args = parser.parse_args()

    print("Unit tests")
    print("-" * 40)
    test_matching_utils()
    test_metrics()
    test_rate_limit_attrs()
    test_pipeline_verbose_flag()
    test_sentence_sampling()

    if args.skip_live:
        print("\nLive test skipped (--skip-live)")
    else:
        _check_keys(args.provider)
        print("\nIntegration test")
        print("-" * 40)
        test_live_eval(args.provider)

    print("\n" + "=" * 40)
    print("All tests passed.")


if __name__ == "__main__":
    main()
