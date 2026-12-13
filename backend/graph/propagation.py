"""Propagation graph builder and network metrics for MisTrack AI.

Builds a directed NetworkX propagation graph from collected posts and pairwise
semantic similarity edges, then computes:
    - Degree centrality (superspreaders)
    - Betweenness centrality (bridge accounts/posts)
    - Origin node detection (earliest timestamp + lowest in-degree)
    - Louvain community detection (echo chambers)
    - JSON-serializable ``graph_to_dict`` export for FastAPI and PyVis
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable

import networkx as nx
import numpy as np
import pandas as pd


def _safe_str(value: Any, default: str = "") -> str:
    """Convert any scalar value to a clean string, treating NaN/None as default."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    if pd.isna(value):
        return default
    return str(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert numeric values safely to finite native Python floats."""
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(num) or np.isinf(num):
        return default
    return num


def _parse_timestamp_utc(value: Any) -> pd.Timestamp | None:
    """Parse timestamp value into a timezone-aware UTC pandas Timestamp."""
    if value is None or pd.isna(value):
        return None
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts


def _format_timestamp_iso(ts: pd.Timestamp | None, raw_fallback: Any) -> str:
    """Format timestamp cleanly as an ISO-8601 string for JSON serialization."""
    if ts is not None:
        return ts.isoformat()
    return _safe_str(raw_fallback, "")


def _resolve_node_id(
    ref: Any,
    row_idx_to_id: dict[int, str],
    valid_ids: set[str],
) -> str | None:
    """Map an integer DataFrame position or string item_id to a graph node ID."""
    if isinstance(ref, (int, np.integer)):
        idx = int(ref)
        if idx in row_idx_to_id:
            return row_idx_to_id[idx]
    ref_str = _safe_str(ref)
    if ref_str in valid_ids:
        return ref_str
    return None


def compute_graph_metrics(
    G: nx.DiGraph,
) -> tuple[dict[str, float], dict[str, float], str | None]:
    """Compute degree centrality, betweenness centrality, and origin node ID.

    Origin detection picks the node with the earliest valid timestamp and
    lowest in-degree (falling back to lowest in-degree when timestamps are missing).
    """
    if G.number_of_nodes() == 0:
        return {}, {}, None

    if G.number_of_nodes() == 1:
        only_node = next(iter(G.nodes))
        return {only_node: 0.0}, {only_node: 0.0}, only_node

    degree_centrality = {
        str(node): float(score) for node, score in nx.degree_centrality(G).items()
    }
    betweenness_centrality = {
        str(node): float(score)
        for node, score in nx.betweenness_centrality(G, normalized=True).items()
    }

    max_ts = pd.Timestamp(datetime.max.replace(tzinfo=timezone.utc))

    def _origin_sort_key(node_id: str) -> tuple[int, pd.Timestamp, int, int]:
        attrs = G.nodes[node_id]
        parsed_ts = _parse_timestamp_utc(attrs.get("timestamp"))
        missing_flag = 1 if parsed_ts is None else 0
        ts_val = max_ts if parsed_ts is None else parsed_ts
        in_deg = int(G.in_degree(node_id))
        row_order = int(attrs.get("_row_order", 0))
        # Prefer earliest timestamp first; when ties occur, lowest in-degree wins;
        # when timestamps are missing, lowest in-degree + earliest row order wins.
        return (missing_flag, ts_val, in_deg, row_order)

    # Prefer lowest in-degree among nodes sharing the earliest timestamp window,
    # or earliest timestamp overall when timestamps are distinct.
    origin_node_id = min((str(n) for n in G.nodes), key=_origin_sort_key)
    return degree_centrality, betweenness_centrality, origin_node_id


def detect_communities(G: nx.DiGraph, seed: int = 42) -> dict[str, int]:
    """Run Louvain community detection on the undirected projection of G."""
    if G.number_of_nodes() == 0:
        return {}

    if G.number_of_edges() == 0:
        # Each isolated node forms its own deterministic community.
        return {str(node): idx for idx, node in enumerate(G.nodes)}

    undirected = nx.Graph()
    for node, attrs in G.nodes(data=True):
        undirected.add_node(node, **attrs)
    for u, v, data in G.edges(data=True):
        weight = _safe_float(data.get("similarity_score"), 1.0)
        if undirected.has_edge(u, v):
            weight = max(weight, _safe_float(undirected[u][v].get("weight"), 1.0))
        undirected.add_edge(u, v, weight=weight)

    communities = nx.community.louvain_communities(
        undirected,
        weight="weight",
        seed=seed,
    )

    # Sort communities deterministically by size desc then smallest node ID.
    sorted_comms = sorted(
        communities,
        key=lambda members: (-len(members), min(str(m) for m in members)),
    )
    node_to_comm: dict[str, int] = {}
    for comm_id, members in enumerate(sorted_comms):
        for member in members:
            node_to_comm[str(member)] = comm_id
    return node_to_comm


def build_graph(
    df: pd.DataFrame,
    similar_pairs: Iterable[tuple[Any, Any, float]] | None = None,
    seed: int = 42,
) -> nx.DiGraph:
    """Build an enriched directed propagation graph from posts and similar pairs.

    Args:
        df: Processed posts DataFrame containing post/account metadata.
        similar_pairs: Iterable of ``(idx_or_id_i, idx_or_id_j, similarity_score)``.
        seed: Random seed for Louvain community detection.

    Returns:
        NetworkX ``DiGraph`` with node attributes, edge ``similarity_score`` values,
        centrality metrics, ``community_id``, and graph-level ``origin_node_id`` and
        ``superspreaders`` metadata.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    G = nx.DiGraph()
    if df.empty:
        G.graph["origin_node_id"] = None
        G.graph["superspreaders"] = []
        return G

    row_idx_to_id: dict[int, str] = {}
    parsed_timestamps: dict[str, pd.Timestamp | None] = {}
    row_orders: dict[str, int] = {}

    for pos, (_, row) in enumerate(df.iterrows()):
        raw_id = row.get("item_id")
        node_id = _safe_str(raw_id, "") or f"post_{pos}"
        if node_id in G:
            node_id = f"{node_id}_{pos}"

        raw_text = row.get("text")
        if pd.isna(raw_text) or not _safe_str(raw_text):
            title = _safe_str(row.get("title"), "")
            desc = _safe_str(row.get("description"), "")
            raw_text = f"{title} {desc}".strip()

        raw_ts = row.get("timestamp", row.get("publishedAt"))
        parsed_ts = _parse_timestamp_utc(raw_ts)

        raw_source = row.get("source", row.get("platform"))
        node_attrs = {
            "item_id": node_id,
            "text": _safe_str(raw_text, ""),
            "author": _safe_str(row.get("author"), "unknown"),
            "timestamp": _format_timestamp_iso(parsed_ts, raw_ts),
            "source": _safe_str(raw_source, "unknown"),
            "extracted_claim": _safe_str(row.get("extracted_claim"), ""),
            "mutation_type": _safe_str(row.get("mutation_type"), "original"),
            "bot_probability": _safe_float(row.get("bot_probability"), 0.0),
            "virality_probability": _safe_float(row.get("virality_probability"), 0.0),
            "_row_order": pos,
        }

        G.add_node(node_id, **node_attrs)
        row_idx_to_id[pos] = node_id
        parsed_timestamps[node_id] = parsed_ts
        row_orders[node_id] = pos

    valid_ids = set(G.nodes)
    for pair in similar_pairs or []:
        if len(pair) < 3:
            continue
        raw_i, raw_j, raw_score = pair[0], pair[1], pair[2]
        node_i = _resolve_node_id(raw_i, row_idx_to_id, valid_ids)
        node_j = _resolve_node_id(raw_j, row_idx_to_id, valid_ids)
        if node_i is None or node_j is None or node_i == node_j:
            continue

        sim_score = _safe_float(raw_score, 0.0)
        ts_i = parsed_timestamps.get(node_i)
        ts_j = parsed_timestamps.get(node_j)

        if ts_i is not None and ts_j is not None:
            if ts_i < ts_j:
                src, dst = node_i, node_j
            elif ts_j < ts_i:
                src, dst = node_j, node_i
            else:
                src, dst = (
                    (node_i, node_j)
                    if row_orders[node_i] <= row_orders[node_j]
                    else (node_j, node_i)
                )
        elif ts_i is not None and ts_j is None:
            src, dst = node_i, node_j
        elif ts_j is not None and ts_i is None:
            src, dst = node_j, node_i
        else:
            src, dst = (
                (node_i, node_j)
                if row_orders[node_i] <= row_orders[node_j]
                else (node_j, node_i)
            )

        if G.has_edge(src, dst):
            existing = _safe_float(G[src][dst].get("similarity_score"), 0.0)
            G[src][dst]["similarity_score"] = max(existing, sim_score)
        else:
            G.add_edge(src, dst, similarity_score=sim_score)

    degree_cent, betweenness_cent, origin_node_id = compute_graph_metrics(G)
    communities = detect_communities(G, seed=seed)

    for node_id in G.nodes:
        G.nodes[node_id]["degree_centrality"] = float(degree_cent.get(node_id, 0.0))
        G.nodes[node_id]["betweenness_centrality"] = float(
            betweenness_cent.get(node_id, 0.0)
        )
        G.nodes[node_id]["community_id"] = int(communities.get(node_id, 0))
        G.nodes[node_id].pop("_row_order", None)

    superspreaders = [
        node_id
        for node_id, _ in sorted(
            degree_cent.items(),
            key=lambda item: (-item[1], -G.out_degree(item[0]), item[0]),
        )[:5]
    ]
    G.graph["origin_node_id"] = origin_node_id
    G.graph["superspreaders"] = superspreaders
    return G


def graph_to_dict(G: nx.DiGraph) -> dict[str, Any]:
    """Convert a NetworkX propagation graph into a JSON-serializable dictionary."""
    if not isinstance(G, nx.DiGraph):
        raise TypeError("G must be a networkx.DiGraph instance.")

    nodes: list[dict[str, Any]] = []
    for node_id, attrs in G.nodes(data=True):
        clean_attrs = {
            k: v for k, v in attrs.items() if not str(k).startswith("_")
        }
        clean_attrs.setdefault("item_id", str(node_id))
        clean_attrs["id"] = str(node_id)
        nodes.append(clean_attrs)

    edges: list[dict[str, Any]] = []
    for src, dst, attrs in G.edges(data=True):
        edges.append(
            {
                "source": str(src),
                "target": str(dst),
                "similarity_score": _safe_float(attrs.get("similarity_score"), 0.0),
            }
        )

    origin_node_id = G.graph.get("origin_node_id")
    superspreaders = list(G.graph.get("superspreaders", []))
    if not superspreaders and nodes:
        superspreaders = [
            n["id"]
            for n in sorted(
                nodes,
                key=lambda item: (
                    -_safe_float(item.get("degree_centrality"), 0.0),
                    item["id"],
                ),
            )[:5]
        ]

    return {
        "nodes": nodes,
        "edges": edges,
        "origin_node_id": str(origin_node_id) if origin_node_id is not None else None,
        "superspreaders": [str(s) for s in superspreaders],
        "metrics": {
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "num_communities": len({n.get("community_id", 0) for n in nodes}),
        },
    }


if __name__ == "__main__":
    sample_df = pd.DataFrame(
        [
            {
                "item_id": "p1",
                "text": "Early study in mice shows compound X may affect cells.",
                "author": "research_journal",
                "timestamp": "2026-08-01T08:00:00Z",
                "source": "newsapi",
                "extracted_claim": "Compound X affects cells in mice.",
                "mutation_type": "original",
                "bot_probability": 0.05,
                "virality_probability": 0.25,
            },
            {
                "item_id": "p2",
                "text": "Compound X changes human cells immediately!",
                "author": "viral_bot_01",
                "timestamp": "2026-08-01T10:30:00Z",
                "source": "mastodon",
                "extracted_claim": "Compound X changes human cells.",
                "mutation_type": "context_removal",
                "bot_probability": 0.92,
                "virality_probability": 0.78,
            },
            {
                "item_id": "p3",
                "text": "BREAKING: Compound X destroys all cells in millions of people!",
                "author": "amplifier_99",
                "timestamp": "2026-08-01T12:00:00Z",
                "source": "mastodon",
                "extracted_claim": "Compound X destroys cells in millions.",
                "mutation_type": "exaggeration",
                "bot_probability": 0.87,
                "virality_probability": 0.91,
            },
        ]
    )
    pairs = [(0, 1, 0.82), (1, 2, 0.76), (0, 2, 0.68)]
    graph = build_graph(sample_df, pairs)
    import json

    print(json.dumps(graph_to_dict(graph), indent=2))
