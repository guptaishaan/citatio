"""Per-source evaluation — runs the benchmark separately for each search API
(OpenAlex, Google Scholar, Semantic Scholar) with uniform source weights so the
ranker does not bias toward or against any source.

Usage:
    python -m tests.test_eval_sources
    python -m tests.test_eval_sources --provider openai --max-papers 5
    python -m tests.test_eval_sources --skip-live   # offline unit tests only
"""

import argparse
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / "src" / ".env")
load_dotenv()

# ── Source definitions ────────────────────────────────────────────────────

SOURCES = {
    "openalex": {
        "search_openalex": True,
        "search_scholar": False,
        "search_s2": False,
    },
    "google_scholar": {
        "search_openalex": False,
        "search_scholar": True,
        "search_s2": False,
    },
    "semantic_scholar": {
        "search_openalex": False,
        "search_scholar": False,
        "search_s2": True,
    },
}

# Uniform weights so the ranker treats every source equally
UNIFORM_WEIGHTS = {
    "openalex": 1.0,
    "google_scholar": 1.0,
    "semantic_scholar": 1.0,
}


# ── Pre-flight ────────────────────────────────────────────────────────────

REQUIRED_KEYS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def _check_keys(provider: str):
    key_var = REQUIRED_KEYS.get(provider)
    if key_var and not os.getenv(key_var):
        sys.exit(f"ERROR: {key_var} is not set. Export it or add it to .env")
    missing = []
    if not os.getenv("SERPAPI_API_KEY"):
        missing.append("SERPAPI_API_KEY (Google Scholar will fail)")
    if not os.getenv("S2_API_KEY"):
        missing.append("S2_API_KEY (Semantic Scholar will be rate-limited)")
    if not os.getenv("OPENALEX_API_KEY"):
        missing.append("OPENALEX_API_KEY (OpenAlex will be slower)")
    for m in missing:
        print(f"  WARNING: {m}")
    if missing:
        print()


# ── Offline tests ─────────────────────────────────────────────────────────

def test_uniform_weights():
    """Ranker with uniform weights should not penalise any source."""
    from src.ranking.ranker import rank_candidates

    candidates = [
        {
            "title": "Paper A",
            "source": "openalex",
            "abstract": "machine learning classification",
            "citations": 100,
        },
        {
            "title": "Paper B",
            "source": "semantic_scholar",
            "abstract": "machine learning classification",
            "citations": 100,
        },
        {
            "title": "Paper C",
            "source": "google_scholar",
            "abstract": "machine learning classification",
            "citations": 100,
        },
    ]

    ranked = rank_candidates(
        "machine learning classification",
        candidates,
        top_k=5,
        source_weights=UNIFORM_WEIGHTS,
    )

    scores = {r["source"]: r["score"] for r in ranked}
    vals = list(scores.values())
    assert all(v == vals[0] for v in vals), (
        f"Uniform weights should give equal scores, got {scores}"
    )
    print("  uniform weights ......... OK")


def test_evaluator_source_flags():
    """BenchmarkEvaluator should accept search_s2 and source_weights."""
    from src.benchmark.evaluate import BenchmarkEvaluator

    ev = BenchmarkEvaluator(
        search_openalex=False,
        search_scholar=False,
        search_s2=True,
        source_weights=UNIFORM_WEIGHTS,
    )
    assert ev.search_s2 is True
    assert ev.search_openalex is False
    assert ev.search_scholar is False
    assert ev.source_weights == UNIFORM_WEIGHTS
    print("  evaluator source flags .. OK")


# ── Live per-source evaluation ────────────────────────────────────────────

def run_per_source_eval(
    provider: str,
    max_papers: int = 10,
    max_sentences: int = 2,
    top_k: int = 5,
    seed: int = 42,
):
    """Run the benchmark once per source and print a comparison table."""
    from src.benchmark.evaluate import BenchmarkEvaluator

    dataset = Path("data/benchmark/pmc_benchmark.jsonl")
    if not dataset.exists():
        print("  SKIP (dataset not found at data/benchmark/pmc_benchmark.jsonl)")
        return

    source_results = {}

    for source_name, flags in SOURCES.items():
        print(f"\n{'='*60}")
        print(f"SOURCE: {source_name}")
        print(f"{'='*60}")

        evaluator = BenchmarkEvaluator(
            llm_provider=provider,
            top_k=top_k,
            source_weights=UNIFORM_WEIGHTS,
            llm_kwargs={},
            **flags,
        )

        t0 = time.time()
        result = evaluator.evaluate(
            dataset_path=str(dataset),
            output_path=None,
            max_papers=max_papers,
            max_sentences_per_paper=max_sentences,
            seed=seed,
        )
        elapsed = time.time() - t0

        source_results[source_name] = {
            "overall": result["overall"],
            "elapsed": elapsed,
        }

    # ── Comparison table ──────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("PER-SOURCE COMPARISON")
    print(f"{'='*70}")
    print(
        f"{'Metric':<18} {'OpenAlex':>12} {'Google Scholar':>16} {'Semantic Scholar':>18}"
    )
    print("-" * 70)

    oa = source_results.get("openalex", {}).get("overall", {})
    gs = source_results.get("google_scholar", {}).get("overall", {})
    s2 = source_results.get("semantic_scholar", {}).get("overall", {})

    rows = [
        ("MRR", "avg_mrr"),
        ("Hit@5", "avg_hit@5"),
        ("Hit@10", "avg_hit@10"),
        ("Sentences", "num_sentences"),
    ]

    for label, key in rows:
        oa_val = oa.get(key, 0)
        gs_val = gs.get(key, 0)
        s2_val = s2.get(key, 0)
        if key == "num_sentences":
            print(f"  {label:<16} {oa_val:>12} {gs_val:>16} {s2_val:>18}")
        else:
            print(f"  {label:<16} {oa_val:>12.3f} {gs_val:>16.3f} {s2_val:>18.3f}")

    # Timing
    print("-" * 70)
    for name in ("openalex", "google_scholar", "semantic_scholar"):
        t = source_results.get(name, {}).get("elapsed", 0)
        print(f"  {name}: {t:.1f}s")

    # Sanity assertions
    for name, data in source_results.items():
        overall = data["overall"]
        assert overall["num_sentences"] > 0, f"{name}: no sentences evaluated"
        assert 0.0 <= overall["avg_mrr"] <= 1.0, f"{name}: MRR out of range"

    print("\n  per-source eval ......... OK")


# ── Runner ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Per-source evaluation: compare OpenAlex vs Google Scholar vs Semantic Scholar"
    )
    parser.add_argument(
        "--provider", default="deepseek",
        help="LLM provider for query generation (default: deepseek)",
    )
    parser.add_argument(
        "--max-papers", type=int, default=10,
        help="Number of papers to evaluate (default: 10)",
    )
    parser.add_argument(
        "--max-sentences", type=int, default=2,
        help="Sentences per paper (default: 2)",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Top-K results to evaluate (default: 5)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for sentence sampling (default: 42)",
    )
    parser.add_argument(
        "--skip-live", action="store_true",
        help="Run only offline unit tests",
    )
    args = parser.parse_args()

    print("Unit tests")
    print("-" * 40)
    test_uniform_weights()
    test_evaluator_source_flags()

    if args.skip_live:
        print("\nLive test skipped (--skip-live)")
    else:
        _check_keys(args.provider)
        print("\nPer-source evaluation")
        print("-" * 40)
        run_per_source_eval(
            provider=args.provider,
            max_papers=args.max_papers,
            max_sentences=args.max_sentences,
            top_k=args.top_k,
            seed=args.seed,
        )

    print("\n" + "=" * 40)
    print("All tests passed.")


if __name__ == "__main__":
    main()
