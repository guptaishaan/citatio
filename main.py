#!/usr/bin/env python3
"""Terminal interface for Research Paper Discovery Pipeline."""

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.citation_graph import build_citation_graph, graph_to_dot, prune_graph_edges
from src.pipeline import ResearchPipeline


def _author_year_label(paper: dict) -> str:
    authors = paper.get("authors")
    if not isinstance(authors, list):
        authors = []
    names = [a for a in authors if isinstance(a, str) and a.strip()]
    year = paper.get("year")
    if not isinstance(year, int):
        year = paper.get("publication_year")

    year_str = str(year) if isinstance(year, int) else "n.d."

    if not names:
        return year_str

    first = names[0].strip()
    last = first.split()[-1] if first.split() else first
    if len(names) > 1:
        return f"{last} et al., {year_str}"
    return f"{last}, {year_str}"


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


def save_results(
    results: dict[str, Any],
    filepath: str,
    include_raw: bool = False,
) -> str:
    """Save search results to a file.

    Args:
        results: Pipeline results dictionary
        filepath: Output file path (supports .json and .csv)
        include_raw: Whether to include raw API responses (JSON only)

    Returns:
        Absolute path of saved file

    Raises:
        ValueError: If file format is not supported
    """
    path = Path(filepath)
    suffix = path.suffix.lower()

    # Prepare results for export (optionally strip raw data)
    export_results = []
    for r in results["results"]:
        item = {k: v for k, v in r.items() if k != "raw" or include_raw}
        export_results.append(item)

    if suffix == ".json":
        output = {
            "exported_at": datetime.now().isoformat(),
            "queries": results["queries"],
            "statistics": {
                "openalex_count": results["openalex_count"],
                "scholar_count": results["scholar_count"],
                "total_unique": results["total_unique"],
                "returned": len(results["results"]),
            },
            "results": export_results,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

    elif suffix == ".csv":
        fieldnames = [
            "title",
            "authors",
            "year",
            "abstract",
            "doi",
            "url",
            "source",
            "citations",
        ]
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in export_results:
                row = r.copy()
                # Convert authors list to string
                if isinstance(row.get("authors"), list):
                    row["authors"] = "; ".join(row["authors"])
                writer.writerow(row)

    else:
        raise ValueError(
            f"Unsupported file format: {suffix}. Use .json or .csv"
        )

    return str(path.resolve())


def interactive_command_loop(results: dict[str, Any]) -> None:
    """Interactive command loop for post-search actions.

    Args:
        results: Pipeline results dictionary
    """
    print("-" * 60)
    print("Commands: save <filename.json|.csv>  |  quit")
    print("-" * 60)

    while True:
        try:
            command = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not command:
            continue

        parts = command.split(maxsplit=1)
        cmd = parts[0].lower()

        if cmd in ("quit", "exit", "q"):
            break

        elif cmd == "save":
            if len(parts) < 2:
                print("Usage: save <filename.json|.csv>")
                print("  Example: save results.json")
                print("  Example: save my_papers.csv")
                continue

            filename = parts[1]
            try:
                saved_path = save_results(results, filename)
                print(f"Results saved to: {saved_path}")
            except ValueError as e:
                print(f"Error: {e}")
            except IOError as e:
                print(f"Error writing file: {e}")

        elif cmd == "help":
            print("Available commands:")
            print("  save <filename.json>  - Save results as JSON")
            print("  save <filename.csv>   - Save results as CSV")
            print("  quit                  - Exit the program")

        else:
            print(f"Unknown command: {cmd}")
            print("Type 'help' for available commands")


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

    parser.add_argument(
        "--save-run",
        action="store_true",
        help="Save run output and citation graph artifacts under an outputs/run_<timestamp>/ folder",
    )

    parser.add_argument(
        "--out-dir",
        default=str(Path("outputs")),
        help="Base output directory for --save-run (default: outputs)",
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
            llm_kwargs=llm_kwargs,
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

    if args.save_run:
        out_base = Path(args.out_dir)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = out_base / f"run_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)

        run_txt = []
        run_txt.append(f"provider={args.provider}")
        run_txt.append(f"model={args.model or ''}")
        run_txt.append(f"top_k={args.top_k}")
        run_txt.append("")
        run_txt.append("PROPOSAL")
        run_txt.append("-" * 40)
        run_txt.append(proposal)
        run_txt.append("-" * 40)
        run_txt.append("")
        run_txt.append("GENERATED QUERIES")
        for i, q in enumerate(results.get("queries", []), 1):
            run_txt.append(f"{i}. {q}")
        run_txt.append("")
        run_txt.append("SEARCH STATISTICS")
        run_txt.append(f"openalex_count={results.get('openalex_count')}")
        run_txt.append(f"scholar_count={results.get('scholar_count')}")
        run_txt.append(f"total_unique={results.get('total_unique')}")
        run_txt.append("")
        run_txt.append("TOP RESULTS")
        for i, r in enumerate(results.get("results", []), 1):
            title = r.get("title", "")
            score = r.get("score")
            year = r.get("year")
            cites = r.get("citations")
            run_txt.append(f"[{i}] score={score} year={year} citations={cites} title={title}")
        (out_dir / "run.txt").write_text("\n".join(run_txt) + "\n", encoding="utf-8")

        focus_ids = set()
        labels_by_id = {}
        for r in results.get("results", []):
            rid = r.get("raw", {}).get("id") if isinstance(r.get("raw"), dict) else r.get("id")
            if isinstance(rid, str) and rid:
                focus_ids.add(rid)

        candidates = results.get("candidates", [])
        for c in candidates:
            cid = c.get("raw", {}).get("id") if isinstance(c.get("raw"), dict) else c.get("id")
            if isinstance(cid, str) and cid:
                labels_by_id[cid] = _author_year_label(c)

        graph = build_citation_graph(
            papers=list(candidates),
            focus_ids=focus_ids,
            threshold=0.2,
            focus_edge_boost=2.0,
        )

        graph = prune_graph_edges(
            graph,
            focus_ids=focus_ids,
            max_edges_per_node=2,
            focus_max_edges_per_node=6,
        )

        (out_dir / "graph.json").write_text(
            json.dumps(graph, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        dot = graph_to_dot(graph, labels_by_id=labels_by_id)
        dot_path = out_dir / "graph.dot"
        dot_path.write_text(dot, encoding="utf-8")

        dot_bin = shutil.which("dot")
        if dot_bin:
            png_path = out_dir / "graph.png"
            svg_path = out_dir / "graph.svg"
            try:
                import subprocess

                subprocess.run(
                    [dot_bin, "-Tpng", "-Gdpi=220", str(dot_path), "-o", str(png_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    [dot_bin, "-Tsvg", str(dot_path), "-o", str(svg_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
        else:
            print("Graphviz 'dot' not found on PATH; skipping graph.png generation")

        print(f"Saved run artifacts to: {out_dir}")

    # Enter interactive command loop
    interactive_command_loop(results)


if __name__ == "__main__":
    main()
