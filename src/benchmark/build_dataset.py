"""Orchestrator + CLI: fetch PMC articles → parse → filter → write JSONL benchmark dataset."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .pmc_fetcher import PMCFetcher, FIELD_QUERIES
from .pmc_parser import parse_article_xml


class DatasetBuilder:
    """Builds a benchmark dataset from PMC Open Access articles."""

    def __init__(self):
        self.fetcher = PMCFetcher()

    def _passes_quality_filter(self, article) -> bool:
        """Check if a parsed article has enough citation data to be useful."""
        cited_sentences = [s for s in article.sections if len(s.cited_ref_ids) > 0]
        if len(cited_sentences) < 3:
            return False
        if len(article.bibliography) < 5:
            return False
        refs_with_dois = sum(
            1 for ref in article.bibliography.values() if ref.doi
        )
        if refs_with_dois < 2:
            return False
        return True

    def _load_existing(self, path: Path) -> tuple[set[str], dict[str, int]]:
        """Load existing JSONL to get already-fetched PMCIDs and per-field counts."""
        seen_pmcids: set[str] = set()
        field_counts: dict[str, int] = {}
        if not path.exists():
            return seen_pmcids, field_counts
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                seen_pmcids.add(record["pmcid"])
                field = record.get("field", "unknown")
                field_counts[field] = field_counts.get(field, 0) + 1
        return seen_pmcids, field_counts

    def build(
        self,
        papers_per_field: int = 50,
        retmax_per_query: int = 80,
        output_filename: str = "pmc_benchmark.jsonl",
        output_dir: str = "data/benchmark",
        fields: list[str] | None = None,
        append: bool = False,
    ) -> Path:
        """Build the benchmark dataset.

        Args:
            papers_per_field: Target number of papers per research field
            retmax_per_query: Results per sub-query (each field has ~3 sub-queries)
            output_filename: Name of the output JSONL file
            output_dir: Directory for output files
            fields: List of field names to include (default: all)
            append: If True, resume from existing file (skip already-fetched papers)

        Returns:
            Path to the generated JSONL file
        """
        target_fields = fields or list(FIELD_QUERIES.keys())
        invalid = set(target_fields) - set(FIELD_QUERIES.keys())
        if invalid:
            raise ValueError(
                f"Unknown fields: {invalid}. "
                f"Available: {list(FIELD_QUERIES.keys())}"
            )

        out_path = Path(output_dir) / output_filename
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Load existing progress if appending
        if append:
            seen_pmcids, field_counts = self._load_existing(out_path)
            print(f"Resuming: {len(seen_pmcids)} papers already collected")
            for fn, cnt in sorted(field_counts.items()):
                print(f"  {fn}: {cnt}/{papers_per_field}")
        else:
            seen_pmcids = set()
            field_counts = {}

        total_new = 0
        total_new_sentences = 0
        mode = "a" if append else "w"

        with open(out_path, mode) as f:
            for field_name in target_fields:
                existing = field_counts.get(field_name, 0)
                needed = papers_per_field - existing
                if needed <= 0:
                    print(f"\n{field_name}: already have {existing}/{papers_per_field}, skipping")
                    continue

                print(f"\n{'='*60}")
                print(f"Field: {field_name} (need {needed} more, have {existing})")
                print(f"{'='*60}")

                # Search all sub-queries for this field
                pmcids = self.fetcher.search_field(
                    field_name, retmax_per_query=retmax_per_query
                )
                # Filter out already-seen PMCIDs
                pmcids = [p for p in pmcids if p not in seen_pmcids]
                print(f"Found {len(pmcids)} new candidates")

                if not pmcids:
                    print(f"  No new results for {field_name}")
                    continue

                field_added = 0
                for pmcid in pmcids:
                    if field_added >= needed:
                        break

                    print(f"  Fetching {pmcid}...", end=" ", flush=True)
                    try:
                        xml_bytes = self.fetcher.fetch_xml(pmcid)
                        article = parse_article_xml(xml_bytes)
                    except Exception as e:
                        print(f"PARSE ERROR: {e}")
                        continue

                    if not self._passes_quality_filter(article):
                        cited = len(
                            [s for s in article.sections if s.cited_ref_ids]
                        )
                        print(
                            f"FILTERED (cited_sents={cited}, "
                            f"bib={len(article.bibliography)})"
                        )
                        continue

                    record = {
                        "pmcid": article.pmcid,
                        "title": article.title,
                        "authors": article.authors,
                        "year": article.year,
                        "journal": article.journal,
                        "doi": article.doi,
                        "abstract": article.abstract,
                        "field": field_name,
                        "sentences": [
                            {
                                "section": s.section,
                                "sentence_index": s.sentence_index,
                                "sentence_text": s.sentence_text,
                                "sentence_text_with_markers": s.sentence_text_with_markers,
                                "cited_ref_ids": s.cited_ref_ids,
                                "cited_references": [
                                    asdict(ref) for ref in s.cited_references
                                ],
                            }
                            for s in article.sections
                        ],
                        "bibliography": {
                            rid: asdict(ref)
                            for rid, ref in article.bibliography.items()
                        },
                    }

                    f.write(json.dumps(record) + "\n")
                    f.flush()
                    seen_pmcids.add(article.pmcid)
                    field_added += 1
                    cited_sents = len(
                        [s for s in article.sections if s.cited_ref_ids]
                    )
                    total_new_sentences += cited_sents
                    print(
                        f"OK ({cited_sents} cited sentences, "
                        f"{len(article.bibliography)} refs)"
                    )

                total_new += field_added
                print(
                    f"  {field_name}: +{field_added} "
                    f"(total {existing + field_added}/{papers_per_field})"
                )

        print(f"\nDataset written to {out_path}")
        print(f"New papers added: {total_new} ({total_new_sentences} cited sentences)")
        print(f"Total papers in file: {len(seen_pmcids)}")
        return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Build PMC benchmark dataset for citation recovery evaluation",
    )
    parser.add_argument(
        "--papers-per-field",
        type=int,
        default=50,
        help="Target number of papers per field (default: 50)",
    )
    parser.add_argument(
        "--retmax-per-query",
        type=int,
        default=80,
        help="Results per sub-query, each field has ~3 sub-queries (default: 80)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/benchmark",
        help="Output directory (default: data/benchmark)",
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        default="pmc_benchmark.jsonl",
        help="Output filename (default: pmc_benchmark.jsonl)",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        type=str,
        default=None,
        help=f"Fields to include (default: all). Available: {list(FIELD_QUERIES.keys())}",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Resume from existing file instead of overwriting",
    )

    args = parser.parse_args()

    builder = DatasetBuilder()
    builder.build(
        papers_per_field=args.papers_per_field,
        retmax_per_query=args.retmax_per_query,
        output_filename=args.output_filename,
        output_dir=args.output_dir,
        fields=args.fields,
        append=args.append,
    )


if __name__ == "__main__":
    main()
