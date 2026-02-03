#!/usr/bin/env python3
"""Terminal interface for Research Paper Discovery Pipeline."""

import argparse
import sys

from dotenv import load_dotenv

from src.pipeline import ResearchPipeline


def format_result(i: int, result: dict) -> str:
    """Format a single result for display."""
    lines = [f"\n{'='*60}"]
    lines.append(f"[{i}] {result.get('title', 'No title')}")
    lines.append(f"{'='*60}")

    authors = result.get("authors", [])
    if authors:
        author_str = ", ".join(authors[:5])
        if len(authors) > 5:
            author_str += f" (+{len(authors) - 5} more)"
        lines.append(f"Authors: {author_str}")

    year = result.get("year")
    if year:
        lines.append(f"Year: {year}")

    citations = result.get("citations")
    if citations is not None:
        lines.append(f"Citations: {citations}")

    source = result.get("source", "unknown")
    lines.append(f"Source: {source}")

    url = result.get("url")
    if url:
        lines.append(f"URL: {url}")

    abstract = result.get("abstract")
    if abstract:
        # Truncate long abstracts
        if len(abstract) > 300:
            abstract = abstract[:297] + "..."
        lines.append(f"\nAbstract: {abstract}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Research Paper Discovery Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --provider openai --top-k 10
  python main.py --provider ollama --model llama3.2
  python main.py --provider deepseek --openalex-only
        """,
    )

    parser.add_argument(
        "--provider",
        "-p",
        choices=["ollama", "openai", "deepseek"],
        default="openai",
        help="LLM provider for query generation (default: openai)",
    )

    parser.add_argument(
        "--model",
        "-m",
        help="Model name for the LLM provider",
    )

    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=10,
        help="Number of top results to return (default: 10)",
    )

    parser.add_argument(
        "--openalex-limit",
        type=int,
        default=25,
        help="Results per query for OpenAlex (default: 25)",
    )

    parser.add_argument(
        "--scholar-limit",
        type=int,
        default=10,
        help="Results per query for Google Scholar (default: 10)",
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
        "--proposal",
        "-P",
        help="Research proposal text (if not provided, will prompt interactively)",
    )

    args = parser.parse_args()

    # Load environment variables
    load_dotenv()

    # Get proposal
    if args.proposal:
        proposal = args.proposal
    else:
        print("Enter your research proposal (press Enter twice to finish):")
        print("-" * 40)
        lines = []
        while True:
            try:
                line = input()
                if line == "" and lines and lines[-1] == "":
                    break
                lines.append(line)
            except EOFError:
                break
        proposal = "\n".join(lines).strip()

    if not proposal:
        print("Error: No proposal provided", file=sys.stderr)
        sys.exit(1)

    print(f"\nProposal ({len(proposal.split())} words):")
    print("-" * 40)
    print(proposal)
    print("-" * 40)

    # Initialize pipeline
    pipeline = ResearchPipeline()

    # Build LLM kwargs
    llm_kwargs = {}
    if args.model:
        llm_kwargs["model"] = args.model

    # Determine which sources to search
    search_openalex = not args.scholar_only
    search_scholar = not args.openalex_only

    try:
        # Run pipeline
        results = pipeline.run(
            proposal=proposal,
            llm_provider=args.provider,
            top_k=args.top_k,
            openalex_per_page=args.openalex_limit,
            scholar_num=args.scholar_limit,
            search_openalex=search_openalex,
            search_scholar=search_scholar,
        )
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)

    # Display results
    print("\n" + "=" * 60)
    print("GENERATED QUERIES")
    print("=" * 60)
    for i, query in enumerate(results["queries"], 1):
        print(f"  {i}. {query}")

    print("\n" + "=" * 60)
    print("SEARCH STATISTICS")
    print("=" * 60)
    print(f"  OpenAlex results: {results['openalex_count']}")
    print(f"  Google Scholar results: {results['scholar_count']}")
    print(f"  Total unique: {results['total_unique']}")
    print(f"  Returning top: {len(results['results'])}")

    print("\n" + "=" * 60)
    print("TOP RESULTS")
    print("=" * 60)

    for i, result in enumerate(results["results"], 1):
        print(format_result(i, result))

    print("\n")


if __name__ == "__main__":
    main()
