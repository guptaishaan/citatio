"""Build a small citation correlation graph over an in-memory set of OpenAlex works.

This module constructs an undirected, thresholded graph where each node is a paper
(OpenAlex work ID) and each edge weight is a deterministic correlation score
computed only from relationships within the provided top-K list.

For every unordered pair (A, B) in the top-K set, we compute:
- direct citation: 1 if A cites B or B cites A, else 0
- co-citation: Jaccard similarity of in-set citing sets C(A), C(B)
- bibliographic coupling: Jaccard similarity of in-set reference sets R(A), R(B)

The combined score is:
    corr(A, B) = 0.5 * direct + 0.3 * co_cite + 0.2 * coupling

An undirected edge is added when corr(A, B) >= threshold (default 0.2).
We then extract connected components as clusters and compute weighted degree
(sum of incident edge weights) as a simple centrality score.

The implementation is designed to be fast for small sets (hundreds of nodes) and robust to missing fields.
"""

from __future__ import annotations

from collections import deque
import re
from typing import Any, Iterable, Optional


def build_citation_graph(
    papers: list[dict],
    focus_ids: Optional[set[str]] = None,
    threshold: float = 0.2,
    focus_edge_boost: float = 2.0,
) -> dict:
    ids = _extract_ids(papers)
    id_set = set(ids)
    focus = focus_ids.intersection(id_set) if focus_ids else set()

    refs_by_id: dict[str, set[str]] = {}
    for p in papers:
        pid = _paper_id(p)
        if pid is None or pid not in id_set:
            continue
        refs_by_id[pid] = _restricted_set(_get_references(p), id_set)

    citations_by_id: dict[str, set[str]] = {}
    cited_by_ids_by_id: dict[str, set[str]] = {}

    for pid in ids:
        citations_by_id[pid] = set()
        cited_by_ids_by_id[pid] = set()

    for pid, refs in refs_by_id.items():
        citations_by_id[pid] = set(refs)
        for ref in refs:
            if ref in id_set:
                cited_by_ids_by_id[ref].add(pid)

    edges: list[dict] = []
    centrality: dict[str, float] = {pid: 0.0 for pid in ids}

    pairs = _unordered_pairs(ids)
    for a, b in pairs:
        direct = 1.0 if (b in citations_by_id.get(a, set()) or a in citations_by_id.get(b, set())) else 0.0

        ca = cited_by_ids_by_id.get(a, set())
        cb = cited_by_ids_by_id.get(b, set())
        co_cite = _jaccard(ca, cb)

        ra = refs_by_id.get(a, set())
        rb = refs_by_id.get(b, set())
        coupling = _jaccard(ra, rb)

        corr = 0.5 * direct + 0.3 * co_cite + 0.2 * coupling
        if focus and (a in focus or b in focus):
            corr = corr * float(focus_edge_boost)
            if corr > 1.0:
                corr = 1.0

        if corr >= float(threshold):
            edges.append({"source": a, "target": b, "weight": float(corr)})
            centrality[a] = float(centrality.get(a, 0.0) + corr)
            centrality[b] = float(centrality.get(b, 0.0) + corr)

    clusters = _connected_components(ids, edges)

    return {
        "nodes": ids,
        "edges": edges,
        "clusters": clusters,
        "centrality": centrality,
    }


def prune_graph_edges(
    graph: dict,
    focus_ids: Optional[set[str]] = None,
    max_edges_per_node: int = 3,
    focus_max_edges_per_node: int = 8,
) -> dict:
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return graph

    focus = set(focus_ids or set())
    node_set = {n for n in nodes if isinstance(n, str)}
    focus = focus.intersection(node_set)

    keep_pair: set[tuple[str, str]] = set()

    for e in edges:
        if not isinstance(e, dict):
            continue
        a = e.get("source")
        b = e.get("target")
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        x, y = (a, b) if a <= b else (b, a)
        if a in focus and b in focus:
            keep_pair.add((x, y))

    by_node: dict[str, list[tuple[float, tuple[str, str]]]] = {n: [] for n in node_set}
    for e in edges:
        if not isinstance(e, dict):
            continue
        a = e.get("source")
        b = e.get("target")
        w = e.get("weight")
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        if a not in node_set or b not in node_set:
            continue
        try:
            wf = float(w)
        except Exception:
            wf = 0.0
        x, y = (a, b) if a <= b else (b, a)
        pair = (x, y)
        by_node[a].append((wf, pair))
        by_node[b].append((wf, pair))

    for n, items in by_node.items():
        limit = int(focus_max_edges_per_node) if n in focus else int(max_edges_per_node)
        if limit <= 0:
            continue
        items.sort(key=lambda t: t[0], reverse=True)
        for _, pair in items[:limit]:
            keep_pair.add(pair)

    pruned_edges: list[dict] = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        a = e.get("source")
        b = e.get("target")
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        x, y = (a, b) if a <= b else (b, a)
        if (x, y) in keep_pair:
            pruned_edges.append(e)

    clusters = _connected_components([n for n in nodes if isinstance(n, str)], pruned_edges)
    centrality: dict[str, float] = {n: 0.0 for n in node_set}
    for e in pruned_edges:
        a = e.get("source")
        b = e.get("target")
        w = e.get("weight")
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        try:
            wf = float(w)
        except Exception:
            wf = 0.0
        centrality[a] = float(centrality.get(a, 0.0) + wf)
        centrality[b] = float(centrality.get(b, 0.0) + wf)

    return {
        "nodes": list(nodes),
        "edges": pruned_edges,
        "clusters": clusters,
        "centrality": centrality,
    }


def graph_to_dot(
    graph: dict,
    labels_by_id: Optional[dict[str, str]] = None,
) -> str:
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(edges, list):
        edges = []

    safe_labels = labels_by_id or {}
    lines: list[str] = []
    lines.append("graph citation_graph {")
    lines.append("  overlap=false;")
    lines.append("  splines=true;")
    lines.append("  layout=sfdp;")
    lines.append("  ratio=1;")
    lines.append("  pack=true;")
    lines.append("  packmode=clust;")
    lines.append("  sep=\"+12\";")
    lines.append("  K=1.0;")
    lines.append("  colorscheme=none;")
    lines.append("  colorspace=HSV;")
    lines.append("  node [shape=box, fontsize=11];")

    for n in nodes:
        if not isinstance(n, str):
            continue
        label = safe_labels.get(n, n)
        label = _dot_escape(_truncate(label, 80))
        nid = _dot_id(n)
        lines.append(f"  {nid} [label=\"{label}\"]; ")

    for e in edges:
        if not isinstance(e, dict):
            continue
        a = e.get("source")
        b = e.get("target")
        w = e.get("weight")
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        try:
            wf = float(w)
        except Exception:
            wf = 0.0
        penwidth = 1.0 + 4.0 * max(0.0, min(1.0, wf))
        color = _edge_color_hsv(wf)
        lines.append(
            f"  {_dot_id(a)} -- {_dot_id(b)} [label=\"{wf:.2f}\", penwidth={penwidth:.2f}, color=\"{color}\"];"
        )

    lines.append("}")
    return "\n".join(lines) + "\n"


def _paper_id(paper: dict) -> Optional[str]:
    pid = paper.get("id")
    if isinstance(pid, str) and pid.strip():
        return pid.strip()
    raw = paper.get("raw")
    if isinstance(raw, dict):
        rid = raw.get("id")
        if isinstance(rid, str) and rid.strip():
            return rid.strip()
    return None


def _extract_ids(papers: list[dict]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for p in papers:
        pid = _paper_id(p)
        if pid is None:
            continue
        if pid in seen:
            continue
        seen.add(pid)
        out.append(pid)
    return out


def _get_references(paper: dict) -> set[str]:
    refs = paper.get("referenced_works")
    if isinstance(refs, list):
        return {r.strip() for r in refs if isinstance(r, str) and r.strip()}

    raw = paper.get("raw")
    if isinstance(raw, dict):
        r2 = raw.get("referenced_works")
        if isinstance(r2, list):
            return {r.strip() for r in r2 if isinstance(r, str) and r.strip()}

    return set()


def _restricted_set(values: Iterable[str], allowed: set[str]) -> set[str]:
    return {v for v in values if v in allowed}


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[: max(0, n - 3)] + "..."


def _dot_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', "\\\"")


def _dot_id(openalex_id: str) -> str:
    return "n" + re.sub(r"[^a-zA-Z0-9_]", "_", openalex_id)


def _edge_color_hsv(w: float) -> str:
    try:
        wf = float(w)
    except Exception:
        wf = 0.0
    if wf < 0.0:
        wf = 0.0
    if wf > 1.0:
        wf = 1.0

    hue = 0.66 * (1.0 - wf)
    sat = 0.85
    val = 0.85
    return f"{hue:.3f} {sat:.3f} {val:.3f}"


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a.union(b)
    if not union:
        return 0.0
    inter = a.intersection(b)
    return float(len(inter) / len(union))


def _unordered_pairs(items: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    n = len(items)
    for i in range(n):
        for j in range(i + 1, n):
            out.append((items[i], items[j]))
    return out


def _connected_components(nodes: list[str], edges: list[dict]) -> list[list[str]]:
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        a = e.get("source")
        b = e.get("target")
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        if a not in adj or b not in adj:
            continue
        adj[a].append(b)
        adj[b].append(a)

    visited: set[str] = set()
    comps: list[list[str]] = []

    for n in nodes:
        if n in visited:
            continue
        q: deque[str] = deque([n])
        visited.add(n)
        comp: list[str] = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in adj.get(cur, []):
                if nxt in visited:
                    continue
                visited.add(nxt)
                q.append(nxt)
        comps.append(comp)

    return comps
