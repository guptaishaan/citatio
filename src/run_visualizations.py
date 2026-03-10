"""Generate run artifacts: claim×paper heatmap, source breakdown, year distribution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np


def _paper_id(r: dict) -> str | None:
    raw = r.get("raw")
    if isinstance(raw, dict):
        rid = raw.get("id")
        if isinstance(rid, str) and rid.strip():
            return rid.strip()
    rid = r.get("id")
    if isinstance(rid, str) and rid.strip():
        return rid.strip()
    return None


def _normalize_source(source: Any) -> str:
    if not isinstance(source, str):
        return "other"
    s = source.lower()
    if "openalex" in s:
        return "OpenAlex"
    if "google_scholar" in s or "scholar" in s:
        return "Google Scholar"
    if "semantic" in s or "s2" in s:
        return "Semantic Scholar"
    return "other"


def claim_paper_heatmap(results: dict[str, Any], out_dir: Path) -> None:
    """Claim × paper heatmap: rows = claims, columns = papers, cell = rank (1-based)."""
    claims = results.get("claims", [])
    if not claims:
        return

    # Unique papers (order: first appearance across claims), and claim index -> (paper_id -> rank)
    paper_order: list[str] = []
    seen_papers: set[str] = set()
    claim_rank_map: list[dict[str, int]] = []

    for claim_obj in claims:
        rank_map: dict[str, int] = {}
        for rank_1based, r in enumerate(claim_obj.get("results", []), 1):
            pid = _paper_id(r)
            if pid:
                rank_map[pid] = rank_1based
                if pid not in seen_papers:
                    seen_papers.add(pid)
                    paper_order.append(pid)
        claim_rank_map.append(rank_map)

    if not paper_order:
        return

    n_claims = len(claims)
    n_papers = len(paper_order)
    pid_to_col = {pid: j for j, pid in enumerate(paper_order)}

    # Matrix: M[i,j] = rank (1..k) or 0 if not returned for that claim
    M = np.zeros((n_claims, n_papers), dtype=float)
    for i, rmap in enumerate(claim_rank_map):
        for pid, rank in rmap.items():
            if pid in pid_to_col:
                M[i, pid_to_col[pid]] = float(rank)

    # Labels: claim = "Claim 1" or truncated query; papers = P1, P2, ...
    row_labels = []
    for i, claim_obj in enumerate(claims):
        q = claim_obj.get("claim", "") or f"Claim {i+1}"
        row_labels.append(q[:50] + "..." if len(q) > 50 else q)

    col_labels = [f"P{j+1}" for j in range(n_papers)]

    fig, ax = plt.subplots(figsize=(max(8, n_papers * 0.35), max(4, n_claims * 0.4)))
    mask = M == 0
    plot_M = np.ma.masked_where(mask, M)
    im = ax.imshow(plot_M, aspect="auto", cmap="viridis", vmin=1, vmax=max(1, M.max() or 1))

    ax.set_xticks(np.arange(n_papers))
    ax.set_yticks(np.arange(n_claims))
    ax.set_xticklabels(col_labels, fontsize=8)
    ax.set_yticklabels(row_labels, fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    ax.set_xlabel("Paper (P1, P2, ...)")
    ax.set_ylabel("Claim / query")
    ax.set_title("Claim × paper heatmap (cell = rank; blank = not returned)")
    plt.colorbar(im, ax=ax, label="Rank")
    fig.tight_layout()
    fig.savefig(out_dir / "heatmap_claim_paper.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def source_breakdown_chart(results: dict[str, Any], out_dir: Path) -> None:
    """Overall and per-claim source breakdown: OA vs GS vs S2 (bar and pie)."""
    claims = results.get("claims", [])
    source_names = ["OpenAlex", "Google Scholar", "Semantic Scholar"]

    oa = results.get("openalex_count") or 0
    gs = results.get("scholar_count") or 0
    s2 = results.get("s2_count") or 0

    fig1, ax1 = plt.subplots(figsize=(5, 5))
    counts = [oa, gs, s2]
    labels = [f"{n}\n({s})" for n, s in zip(counts, source_names)]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    if sum(counts) > 0:
        ax1.pie(counts, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
    ax1.set_title("Overall: results by source")
    fig1.savefig(out_dir / "source_breakdown_overall.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    if not claims:
        return

    claim_labels = [f"C{i+1}" for i in range(len(claims))]
    oa_per = []
    gs_per = []
    s2_per = []
    for claim_obj in claims:
        oa_c, gs_c, s2_c = 0, 0, 0
        for r in claim_obj.get("results", []):
            src = _normalize_source(r.get("source", ""))
            if src == "OpenAlex":
                oa_c += 1
            elif src == "Google Scholar":
                gs_c += 1
            elif src == "Semantic Scholar":
                s2_c += 1
        oa_per.append(oa_c)
        gs_per.append(gs_c)
        s2_per.append(s2_c)

    fig2, ax2 = plt.subplots(figsize=(max(6, len(claims) * 0.6), 5))
    x = np.arange(len(claims))
    w = 0.6
    ax2.bar(x, oa_per, w, label="OpenAlex", color="#1f77b4")
    ax2.bar(x, gs_per, w, bottom=oa_per, label="Google Scholar", color="#ff7f0e")
    ax2.bar(x, s2_per, w, bottom=np.array(oa_per) + np.array(gs_per), label="Semantic Scholar", color="#2ca02c")
    ax2.set_xticks(x)
    ax2.set_xticklabels(claim_labels)
    ax2.set_ylabel("Result count")
    ax2.set_xlabel("Claim")
    ax2.set_title("Per-claim: results by source")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(out_dir / "source_breakdown_per_claim.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)


def year_distribution_histogram(results: dict[str, Any], out_dir: Path) -> None:
    """Histogram of publication years of candidate papers."""
    candidates = results.get("candidates", [])
    years: list[int] = []
    for c in candidates:
        y = c.get("year") or c.get("publication_year")
        if isinstance(y, int) and 1900 <= y <= 2030:
            years.append(y)

    if not years:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(years, bins=min(50, max(10, len(set(years)))), edgecolor="black", alpha=0.7)
    ax.set_xlabel("Publication year")
    ax.set_ylabel("Number of papers")
    ax.set_title("Publication year distribution of candidate papers")
    fig.tight_layout()
    fig.savefig(out_dir / "year_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
