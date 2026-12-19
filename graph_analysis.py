"""Graph centrality, chokepoint metrics, and multi-hop layering chain analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import networkx as nx
import pandas as pd

from modules.graph_builder import to_weighted_digraph
from utils.config import DEFAULT_CONFIG


@dataclass
class MultihopChain:
    """Represents a time-ordered multi-hop money flow chain across intermediaries."""

    chain_id: str
    path: List[str]
    hop_count: int
    start_amount: float
    end_amount: float
    retention_ratio: float
    duration_hours: float
    cross_bank_hops: int
    start_timestamp: pd.Timestamp
    end_timestamp: pd.Timestamp
    tx_ids: List[str] = field(default_factory=list)
    edge_amounts: List[float] = field(default_factory=list)


# Graphs up to this many accounts use exact betweenness; larger ones use seeded sampling.
BETWEENNESS_EXACT_MAX_NODES = 1000


def compute_graph_centrality(G: nx.MultiDiGraph) -> pd.DataFrame:
    """Compute in-degree, out-degree, degree centrality, betweenness, and PageRank."""
    if G.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=[
                "account_id",
                "in_degree",
                "out_degree",
                "total_degree",
                "degree_centrality",
                "betweenness_centrality",
                "pagerank",
                "unique_counterparties",
            ]
        )

    DG = to_weighted_digraph(G)
    deg_cent = nx.degree_centrality(DG)
    try:
        n_nodes = DG.number_of_nodes()
        if n_nodes <= BETWEENNESS_EXACT_MAX_NODES:
            bet_cent = nx.betweenness_centrality(DG, normalized=True)
        else:
            # Exact betweenness is O(nodes x edges); on large graphs sample source nodes instead.
            # Seeded, so results are reproducible. Sample size shrinks as the graph gets denser.
            k = max(50, min(300, int(3_000_000 / max(DG.number_of_edges(), 1))))
            bet_cent = nx.betweenness_centrality(
                DG, k=min(k, n_nodes), normalized=True, seed=DEFAULT_CONFIG.random_seed
            )
    except Exception:
        bet_cent = {n: 0.0 for n in DG.nodes()}

    try:
        pr = nx.pagerank(DG, weight="weight")
    except Exception:
        pr = {n: 1.0 / max(DG.number_of_nodes(), 1) for n in DG.nodes()}

    rows = []
    for node in G.nodes():
        in_neighbors = set(G.predecessors(node))
        out_neighbors = set(G.successors(node))
        counterparties = in_neighbors | out_neighbors
        in_deg = G.in_degree(node)
        out_deg = G.out_degree(node)
        rows.append(
            {
                "account_id": node,
                "in_degree": int(in_deg),
                "out_degree": int(out_deg),
                "total_degree": int(in_deg + out_deg),
                "degree_centrality": round(float(deg_cent.get(node, 0.0)), 4),
                "betweenness_centrality": round(float(bet_cent.get(node, 0.0)), 4),
                "pagerank": round(float(pr.get(node, 0.0)), 5),
                "unique_counterparties": int(len(counterparties)),
            }
        )
    return pd.DataFrame(rows)


def detect_multihop_chains(
    G: nx.MultiDiGraph,
    min_hops: int = 3,
    max_hops: int = DEFAULT_CONFIG.max_chain_hops,
    rapid_hop_hours: float = DEFAULT_CONFIG.rapid_transfer_hours,
    min_retention: float = 0.45,
    max_chains: int = 120,
) -> Tuple[List[MultihopChain], Dict[str, int]]:
    """Trace time-ordered multi-hop layering paths where funds pass rapidly across nodes."""
    if G.number_of_edges() == 0:
        return [], {}

    # Build chronological edge lookup per node for temporal DFS
    outgoing_by_node: Dict[str, List[dict]] = {n: [] for n in G.nodes()}
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        outgoing_by_node[u].append(
            {
                "u": u,
                "v": v,
                "amount": float(data["amount"]),
                "timestamp": pd.Timestamp(data["timestamp"]),
                "transaction_id": str(data["transaction_id"]),
                "is_cross_bank": bool(data.get("is_cross_bank", False)),
            }
        )
    for u in outgoing_by_node:
        outgoing_by_node[u].sort(key=lambda e: e["timestamp"])

    chains: List[MultihopChain] = []
    seen_signatures = set()
    acct_chain_counts: Dict[str, int] = {n: 0 for n in G.nodes()}

    def _dfs(
        path_nodes: List[str],
        path_edges: List[dict],
        visited: set,
    ) -> None:
        if len(chains) >= max_chains:
            return
        last_edge = path_edges[-1]
        curr_node = path_nodes[-1]
        hop_count = len(path_edges)

        if hop_count >= min_hops:
            sig = tuple(path_nodes)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                start_amt = path_edges[0]["amount"]
                end_amt = path_edges[-1]["amount"]
                retention = (end_amt / start_amt) if start_amt > 0 else 0.0
                dur_h = (
                    path_edges[-1]["timestamp"] - path_edges[0]["timestamp"]
                ).total_seconds() / 3600.0
                chains.append(
                    MultihopChain(
                        chain_id=f"CHAIN_{len(chains) + 1:03d}",
                        path=list(path_nodes),
                        hop_count=hop_count,
                        start_amount=round(start_amt, 2),
                        end_amount=round(end_amt, 2),
                        retention_ratio=round(retention, 3),
                        duration_hours=round(dur_h, 2),
                        cross_bank_hops=sum(1 for e in path_edges if e["is_cross_bank"]),
                        start_timestamp=path_edges[0]["timestamp"],
                        end_timestamp=path_edges[-1]["timestamp"],
                        tx_ids=[e["transaction_id"] for e in path_edges],
                        edge_amounts=[round(e["amount"], 2) for e in path_edges],
                    )
                )

        if hop_count >= max_hops:
            return

        # Expand to rapid subsequent outgoing edges
        for nxt in outgoing_by_node.get(curr_node, []):
            target = nxt["v"]
            if target in visited:
                continue
            dt_hours = (nxt["timestamp"] - last_edge["timestamp"]).total_seconds() / 3600.0
            if dt_hours < 0 or dt_hours > rapid_hop_hours:
                continue
            # Ensure amount is plausibly forwarded from incoming flow (not unrelated micro-tx)
            if nxt["amount"] < min_retention * path_edges[0]["amount"] * 0.6:
                continue
            if nxt["amount"] > last_edge["amount"] * 2.5:
                continue

            visited.add(target)
            path_nodes.append(target)
            path_edges.append(nxt)
            _dfs(path_nodes, path_edges, visited)
            path_edges.pop()
            path_nodes.pop()
            visited.remove(target)

    # Seed DFS from edges that have high amounts or connect to pass-through nodes
    all_edges = []
    for u, elist in outgoing_by_node.items():
        all_edges.extend(elist)
    all_edges.sort(key=lambda e: e["amount"], reverse=True)

    for seed_edge in all_edges[:250]:
        if len(chains) >= max_chains:
            break
        _dfs(
            [seed_edge["u"], seed_edge["v"]],
            [seed_edge],
            {seed_edge["u"], seed_edge["v"]},
        )

    # Sort longest and fastest chains first, and count involvement for intermediaries + endpoints
    chains.sort(key=lambda c: (c.hop_count, -c.duration_hours, c.start_amount), reverse=True)
    # Re-index cleanly after sorting
    for idx, ch in enumerate(chains):
        ch.chain_id = f"CHAIN_{idx + 1:03d}"
        for acct in ch.path:
            acct_chain_counts[acct] = acct_chain_counts.get(acct, 0) + 1

    return chains, acct_chain_counts
