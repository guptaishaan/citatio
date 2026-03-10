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
from src.pdf_extractor import (
    extract_text_from_pdf,
    extract_intro_lit_review,
    process_pdf_folder,
)
from src.pipeline import ResearchPipeline
from src.graph_html_export import write_interactive_2d_html, write_interactive_3d_html
from src.run_visualizations import (
    claim_paper_heatmap,
    source_breakdown_chart,
    year_distribution_histogram,
)


def _paper_id(paper: dict) -> str | None:
    """Extract OpenAlex/work id from a result or candidate dict."""
    raw = paper.get("raw")
    if isinstance(raw, dict):
        rid = raw.get("id")
        if isinstance(rid, str) and rid.strip():
            return rid.strip()
    rid = paper.get("id")
    if isinstance(rid, str) and rid.strip():
        return rid.strip()
    return None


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


def _save_results_to_dir(
    results: dict[str, Any],
    run_dir: Path,
    include_raw: bool = False,
) -> None:
    """Write results.json and results.csv into an existing directory.

    Args:
        results: Pipeline results dictionary (must contain "claims" key)
        run_dir: Target directory (must already exist)
        include_raw: Whether to include raw API responses (JSON only)
    """
    # Build per-claim export structure (optionally strip raw data)
    export_claims = []
    for claim_obj in results["claims"]:
        export_results = []
        for r in claim_obj["results"]:
            item = {k: v for k, v in r.items() if k != "raw" or include_raw}
            export_results.append(item)
        export_claims.append({"claim": claim_obj["claim"], "results": export_results})

    # Save JSON
    output = {
        "exported_at": datetime.now().isoformat(),
        "queries": results["queries"],
        "statistics": {
            "openalex_count": results["openalex_count"],
            "scholar_count": results["scholar_count"],
            "s2_count": results["s2_count"],
            "total_unique": results["total_unique"],
        },
        "claims": export_claims,
    }
    with open(run_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Save CSV — one row per (claim, paper) pair
    fieldnames = [
        "claim_query",
        "title",
        "authors",
        "year",
        "abstract",
        "doi",
        "url",
        "source",
        "citations",
    ]
    with open(run_dir / "results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for claim_obj in export_claims:
            for r in claim_obj["results"]:
                row = r.copy()
                row["claim_query"] = claim_obj["claim"]
                if isinstance(row.get("authors"), list):
                    row["authors"] = "; ".join(row["authors"])
                writer.writerow(row)


def save_results(
    results: dict[str, Any],
    out_base: str = "outputs",
    include_raw: bool = False,
) -> str:
    """Save search results as a timestamped run inside the outputs directory.

    Creates outputs/run_<timestamp>/ containing results.json and results.csv.

    Args:
        results: Pipeline results dictionary
        out_base: Base output directory (default: outputs)
        include_raw: Whether to include raw API responses (JSON only)

    Returns:
        Absolute path of the created run directory
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(out_base) / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    _save_results_to_dir(results, run_dir, include_raw=include_raw)

    return str(run_dir.resolve())


def interactive_command_loop(results: dict[str, Any]) -> None:
    """Interactive command loop for post-search actions.

    Args:
        results: Pipeline results dictionary
    """
    print("-" * 60)
    print("Commands: save  |  quit")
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
            try:
                saved_path = save_results(results)
                print(f"Results saved to: {saved_path}")
            except IOError as e:
                print(f"Error writing file: {e}")

        elif cmd == "help":
            print("Available commands:")
            print("  save  - Save results as a run (JSON + CSV) in outputs/")
            print("  quit  - Exit the program")

        else:
            print(f"Unknown command: {cmd}")
            print("Type 'help' for available commands")


def main():
    parser = argparse.ArgumentParser(
        description="Research Paper Discovery Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single PDF
  python main.py --pdf paper.pdf
  python main.py --pdf paper.pdf --extract-sections
  
  # Process all PDFs in a folder
  python main.py --pdf-folder ./papers/
  python main.py --pdf-folder ./papers/ --extract-sections
  
  # Text input (backward compatible)
  python main.py --excerpt "text here"
  python main.py --provider deepseek --model deepseek-chat
        """,
    )

    parser.add_argument(
        "--provider",
        "-p",
        choices=["ollama", "openai", "deepseek"],
        default="deepseek",
        help="LLM provider for query generation (default: deepseek)",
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
        "--s2-limit",
        type=int,
        default=20,
        help="Results per query for Semantic Scholar (default: 20)",
    )

    parser.add_argument(
        "--openalex-only",
        action="store_true",
        help="Only search OpenAlex (skip Google Scholar and Semantic Scholar)",
    )

    parser.add_argument(
        "--scholar-only",
        action="store_true",
        help="Only search Google Scholar (skip OpenAlex and Semantic Scholar)",
    )

    parser.add_argument(
        "--s2-only",
        action="store_true",
        help="Only search Semantic Scholar (skip OpenAlex and Google Scholar)",
    )

    parser.add_argument(
        "--source-weight-openalex",
        type=float,
        default=0.4,
        help="Score multiplier for OpenAlex results (default: 0.4)",
    )

    parser.add_argument(
        "--source-weight-scholar",
        type=float,
        default=1.0,
        help="Score multiplier for Google Scholar results (default: 1.0)",
    )

    parser.add_argument(
        "--source-weight-s2",
        type=float,
        default=1.0,
        help="Score multiplier for Semantic Scholar results (default: 1.0)",
    )

    parser.add_argument(
        "--excerpt",
        "-e",
        dest="excerpt",
        help="Research paper excerpt from Introduction/Literature Review (text input)",
    )
    # Keep --proposal for backward compatibility
    parser.add_argument(
        "--proposal",
        "-P",
        dest="excerpt",
        help="(Deprecated: use --excerpt) Research paper excerpt",
    )

    parser.add_argument(
        "--pdf",
        dest="pdf_file",
        help="Path to a single PDF file to process",
    )

    parser.add_argument(
        "--pdf-folder",
        dest="pdf_folder",
        help="Path to folder containing PDF files to process",
    )

    parser.add_argument(
        "--extract-sections",
        action="store_true",
        help="Attempt to extract only Introduction/Literature Review sections from PDFs (default: use full text)",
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

    # Load environment variables — check src/.env alongside the default .env
    env_path = Path(__file__).resolve().parent / "src" / ".env"
    load_dotenv(env_path)
    load_dotenv()  # also load project-root .env if it exists (overrides)

    # Get excerpt from various sources
    excerpt = None
    source_name = None

    # Priority: PDF folder > PDF file > text excerpt > interactive input
    if args.pdf_folder:
        folder_path = Path(args.pdf_folder)
        print(f"Processing PDFs from folder: {folder_path}")
        print("-" * 40)
        
        pdf_results = process_pdf_folder(folder_path)
        if not pdf_results:
            print("Error: No PDFs could be processed", file=sys.stderr)
            sys.exit(1)
        
        # Combine all PDF texts
        texts = []
        for filename, text in pdf_results:
            if args.extract_sections:
                extracted = extract_intro_lit_review(text)
                if extracted:
                    texts.append(f"=== {filename} ===\n{extracted}")
                    print(f"  ✓ Extracted Introduction/Literature Review from {filename}")
                else:
                    texts.append(f"=== {filename} ===\n{text}")
                    print(f"  ⚠ Could not find sections in {filename}, using full text")
            else:
                texts.append(f"=== {filename} ===\n{text}")
        
        excerpt = "\n\n".join(texts)
        source_name = f"{len(pdf_results)} PDF(s) from {folder_path.name}"

    elif args.pdf_file:
        pdf_path = Path(args.pdf_file)
        print(f"Processing PDF: {pdf_path}")
        print("-" * 40)
        
        try:
            text = extract_text_from_pdf(pdf_path)
            if args.extract_sections:
                extracted = extract_intro_lit_review(text)
                if extracted:
                    excerpt = extracted
                    print(f"✓ Extracted Introduction/Literature Review section")
                else:
                    excerpt = text
                    print(f"⚠ Could not find sections, using full text")
            else:
                excerpt = text
            source_name = pdf_path.name
            print(f"✓ Extracted {len(text)} characters")
        except Exception as e:
            print(f"Error processing PDF: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.excerpt:
        excerpt = args.excerpt
        source_name = "command-line argument"

    else:
        print("Enter your research paper excerpt from Introduction/Literature Review (press Enter twice to finish):")
        print("Or use --pdf <file> or --pdf-folder <folder> to process PDFs")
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
        excerpt = "\n".join(lines).strip()
        source_name = "interactive input"

    if not excerpt:
        print("Error: No excerpt provided", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'Source' if source_name else 'Excerpt'} ({len(excerpt.split())} words):")
    print("-" * 40)
    if len(excerpt) > 500:
        print(excerpt[:500] + "...")
        print(f"[... {len(excerpt) - 500} more characters ...]")
    else:
        print(excerpt)
    print("-" * 40)

    # Initialize pipeline
    pipeline = ResearchPipeline()

    # Build LLM kwargs
    llm_kwargs = {}
    if args.model:
        llm_kwargs["model"] = args.model

    # Determine which sources to search
    search_openalex = not args.scholar_only and not args.s2_only
    search_scholar = not args.openalex_only and not args.s2_only
    search_s2 = not args.openalex_only and not args.scholar_only

    source_weights = {
        "openalex": args.source_weight_openalex,
        "google_scholar": args.source_weight_scholar,
        "semantic_scholar": args.source_weight_s2,
    }

    try:
        # Run pipeline
        results = pipeline.run(
            excerpt=excerpt,
            llm_provider=args.provider,
            llm_kwargs=llm_kwargs,
            top_k=args.top_k,
            openalex_per_page=args.openalex_limit,
            scholar_num=args.scholar_limit,
            s2_limit=args.s2_limit,
            search_openalex=search_openalex,
            search_scholar=search_scholar,
            search_s2=search_s2,
            source_weights=source_weights,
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
    print(f"  Semantic Scholar results: {results['s2_count']}")
    print(f"  Total unique candidates: {results['total_unique']}")

    print("\n" + "=" * 60)
    print("RESULTS BY CLAIM")
    print("=" * 60)

    for ci, claim_obj in enumerate(results["claims"], 1):
        print(f"\nCLAIM {ci}: {claim_obj['claim']}")
        for i, result in enumerate(claim_obj["results"], 1):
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
        run_txt.append("EXCERPT")
        run_txt.append("-" * 40)
        run_txt.append(excerpt)
        run_txt.append("-" * 40)
        run_txt.append("")
        run_txt.append("GENERATED QUERIES")
        for i, q in enumerate(results.get("queries", []), 1):
            run_txt.append(f"{i}. {q}")
        run_txt.append("")
        run_txt.append("SEARCH STATISTICS")
        run_txt.append(f"openalex_count={results.get('openalex_count')}")
        run_txt.append(f"scholar_count={results.get('scholar_count')}")
        run_txt.append(f"s2_count={results.get('s2_count')}")
        run_txt.append(f"total_unique={results.get('total_unique')}")
        run_txt.append("")
        run_txt.append("RESULTS BY CLAIM")
        for ci, claim_obj in enumerate(results.get("claims", []), 1):
            run_txt.append(f"\nCLAIM {ci}: {claim_obj['claim']}")
            for i, r in enumerate(claim_obj["results"], 1):
                title = r.get("title", "")
                score = r.get("score")
                year = r.get("year")
                cites = r.get("citations")
                run_txt.append(f"  [{i}] score={score} year={year} citations={cites} title={title}")
        (out_dir / "run.txt").write_text("\n".join(run_txt) + "\n", encoding="utf-8")

        # Write results.json and results.csv via save_results
        _save_results_to_dir(results, out_dir)

        focus_ids = set()
        labels_by_id = {}
        for claim_obj in results.get("claims", []):
            for r in claim_obj["results"]:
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

        # Interactive 2D and 3D graph viewers (HTML)
        centrality = graph.get("centrality") or {}
        id_to_paper = {}
        for c in candidates:
            cid = _paper_id(c)
            if cid:
                id_to_paper[cid] = {
                    "title": c.get("title") or "No title",
                    "url": c.get("url") or "",
                }
        try:
            write_interactive_2d_html(out_dir / "graph_interactive.html", graph, labels_by_id, id_to_paper)
            write_interactive_3d_html(out_dir / "graph_3d.html", graph, labels_by_id, id_to_paper)
        except Exception as e:
            print(f"Graph HTML export warning: {e}")

        # Centrality: top 5 most connected papers → append to run.txt
        top_central = sorted(
            centrality.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:5]
        centrality_lines = [
            "",
            "TOP 5 MOST CONNECTED PAPERS (citation graph centrality)",
            "-" * 40,
        ]
        for i, (nid, score) in enumerate(top_central, 1):
            info = id_to_paper.get(nid, {})
            title = info.get("title", "?") or "?"
            url = info.get("url", "")
            centrality_lines.append(f"  {i}. {title}")
            if url:
                centrality_lines.append(f"     {url}")
            centrality_lines.append(f"     centrality = {score:.3f}")
            centrality_lines.append("")
        with open(out_dir / "run.txt", "a", encoding="utf-8") as f:
            f.write("\n".join(centrality_lines) + "\n")

        # Visualizations: heatmap, source breakdown, year distribution
        try:
            claim_paper_heatmap(results, out_dir)
            source_breakdown_chart(results, out_dir)
            year_distribution_histogram(results, out_dir)
        except Exception as e:
            print(f"Visualization warning: {e}")

        print(f"Saved run artifacts to: {out_dir}")

    # Enter interactive command loop
    interactive_command_loop(results)


if __name__ == "__main__":
    main()
