"""Export citation graph as interactive 2D (vis-network) and 3D (3d-force-graph) HTML."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[: max(0, n - 3)] + "..."


def _build_graph_payload(
    graph: dict,
    labels_by_id: dict[str, str],
    id_to_paper: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Build a single payload for both 2D and 3D viewers."""
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    centrality = graph.get("centrality") or {}

    node_list = []
    for n in nodes:
        if not isinstance(n, str):
            continue
        info = id_to_paper.get(n, {})
        title = info.get("title") or "No title"
        url = info.get("url") or ""
        label = labels_by_id.get(n) or _truncate(title, 40)
        cent = centrality.get(n)
        node_list.append({
            "id": n,
            "label": label,
            "title": title,
            "url": url,
            "centrality": cent,
        })

    edge_list = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        a, b = e.get("source"), e.get("target")
        w = e.get("weight")
        if isinstance(a, str) and isinstance(b, str):
            edge_list.append({"source": a, "target": b, "weight": float(w) if w is not None else 0})

    return {"nodes": node_list, "edges": edge_list}


def write_interactive_2d_html(
    out_path: Path,
    graph: dict,
    labels_by_id: dict[str, str],
    id_to_paper: dict[str, dict[str, str]],
) -> None:
    """Write a self-contained HTML file with vis-network for 2D interactive graph."""
    payload = _build_graph_payload(graph, labels_by_id, id_to_paper)
    payload_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Citation graph (2D)</title>
  <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style type="text/css">
    #mynetwork {{ width: 100%; height: 100vh; }}
    body {{ margin: 0; font-family: sans-serif; }}
    .info {{ padding: 8px; background: #f0f0f0; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="info">Citation graph — drag nodes, scroll to zoom, drag background to pan. Hover for details.</div>
  <div id="mynetwork"></div>
  <script type="text/javascript">
    const payload = {payload_json};

    const nodes = payload.nodes.map(n => ({{
      id: n.id,
      label: n.label,
      title: (n.url ? n.title + "\\n" + n.url : n.title) + (n.centrality != null ? "\\ncentrality: " + n.centrality.toFixed(3) : "")
    }}));
    const edges = payload.edges.map(e => ({{
      from: e.source,
      to: e.target,
      title: "weight: " + (e.weight != null ? e.weight.toFixed(2) : "")
    }}));

    const data = {{ nodes: new vis.DataSet(nodes), edges: new vis.DataSet(edges) }};
    const container = document.getElementById("mynetwork");
    const options = {{
      nodes: {{
        shape: "box",
        font: {{ size: 12 }},
        margin: 6,
        widthConstraint: {{ maximum: 180 }}
      }},
      edges: {{ width: 0.5 }},
      physics: {{
        enabled: true,
        forceAtlas2Based: {{
          gravitationalConstant: -35,
          centralGravity: 0.01,
          springLength: 150,
          springConstant: 0.08
        }},
        solver: "forceAtlas2Based",
        stabilization: {{ iterations: 150 }}
      }},
      interaction: {{ dragNodes: true, dragView: true, zoomView: true }}
    }};
    const network = new vis.Network(container, data, options);
  </script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def write_interactive_3d_html(
    out_path: Path,
    graph: dict,
    labels_by_id: dict[str, str],
    id_to_paper: dict[str, dict[str, str]],
) -> None:
    """Write a self-contained HTML file with 3d-force-graph for 3D interactive graph."""
    payload = _build_graph_payload(graph, labels_by_id, id_to_paper)
    nodes_for_3d = [
        {"id": n["id"], "name": n["label"], "title": n["title"], "url": n["url"]}
        for n in payload["nodes"]
    ]
    links_for_3d = [{"source": e["source"], "target": e["target"]} for e in payload["edges"]]
    graph_data = {"nodes": nodes_for_3d, "links": links_for_3d}
    payload_json = json.dumps(graph_data, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Citation graph (3D)</title>
  <script src="https://unpkg.com/three@0.149.0/build/three.min.js"></script>
  <script src="https://unpkg.com/3d-force-graph@1.73.3/dist/3d-force-graph.min.js"></script>
  <style>
    body {{ margin: 0; overflow: hidden; font-family: sans-serif; }}
    #info {{ position: absolute; top: 8px; left: 8px; color: #fff; background: rgba(0,0,0,0.6); padding: 8px; font-size: 12px; max-width: 320px; }}
    #graph {{ width: 100vw; height: 100vh; }}
  </style>
</head>
<body>
  <div id="info">Citation graph (3D) — drag to rotate, scroll to zoom. Click node for link. Hover for title.</div>
  <div id="graph"></div>
  <script>
    const graphData = {payload_json};

    const elem = document.getElementById("graph");
    const Graph = ForceGraph3D()(elem)
      .graphData(graphData)
      .nodeLabel("title")
      .nodeAutoColorBy("id")
      .onNodeClick(node => {{
        if (node.url) window.open(node.url, "_blank");
      }})
      .enableNodeDrag(true);

    // Optional: reduce node size for large graphs
    Graph.nodeRelSize(4).d3Force("charge").strength(-120);
  </script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
