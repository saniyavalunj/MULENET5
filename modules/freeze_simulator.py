"""Freeze Simulator / Network Disruption Simulator using Max-Flow, Min-Cut, and Choke-Points."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import networkx as nx
import pandas as pd

from modules.graph_builder import to_weighted_digraph


@dataclass
class FreezeSimulationResult:
    """Analytical before-and-after impact of hypothetically restricting selected accounts."""

    restricted_accounts: List[str]
    source_accounts: List[str]
    sink_accounts: List[str]
    baseline_max_flow: float
    post_freeze_max_flow: float
    disrupted_flow_amount: float
    disruption_pct: float
    baseline_reachable_paths: int
    remaining_reachable_paths: int
    alternative_routes: List[List[str]]
    recommended_chokepoints: List[Dict[str, object]] = field(default_factory=list)


def _infer_sources_and_sinks(
    G: nx.MultiDiGraph,
    scored_df: pd.DataFrame,
    min_risk: float = 50.0,
) -> tuple[List[str], List[str]]:
    """Identify upstream suspicious originators and downstream cashout/sink nodes."""
    if scored_df.empty or G.number_of_nodes() == 0:
        return [], []

    susp = scored_df[scored_df["risk_score"] >= min_risk]["account_id"].tolist()
    if not susp:
        susp = scored_df.head(6)["account_id"].tolist()
    susp_set = set(susp)

    # Sources: flagged/connected nodes with highest out-to-in ratio or net outflow
    # Sinks: flagged nodes with highest net inflow or high in-degree & low out-degree
    sources = []
    sinks = []
    for acct in susp:
        if acct not in G:
            continue
        t_in = float(G.nodes[acct].get("total_in", 0.0))
        t_out = float(G.nodes[acct].get("total_out", 0.0))
        if t_out > t_in * 1.15 or G.in_degree(acct) == 0:
            sources.append(acct)
        elif t_in > t_out * 1.15 or G.out_degree(acct) == 0:
            sinks.append(acct)

    # Fallback if balanced cycle: pick highest-risk upstream & downstream pair
    if not sources:
        sources = susp[: max(1, len(susp) // 3)]
    if not sinks:
        sinks = [a for a in susp if a not in sources][-max(1, len(susp) // 3):]
    if not sinks and len(susp) >= 2:
        sinks = [susp[-1]]
    return sources, [s for s in sinks if s not in sources] or sinks


def _compute_multi_source_sink_max_flow(
    DG: nx.DiGraph,
    sources: List[str],
    sinks: List[str],
) -> tuple[float, List[List[str]]]:
    """Compute aggregate max flow from super-source to super-sink and enumerate sample paths."""
    if DG.number_of_nodes() == 0 or not sources or not sinks:
        return 0.0, []

    FG = nx.DiGraph()
    for u, v, data in DG.edges(data=True):
        FG.add_edge(u, v, capacity=float(data.get("weight", 0.0)))

    super_src = "__SUPER_SRC__"
    super_snk = "__SUPER_SNK__"
    for s in sources:
        if s in FG:
            out_cap = sum(FG[s][nbr]["capacity"] for nbr in FG.successors(s))
            if out_cap > 0:
                FG.add_edge(super_src, s, capacity=out_cap)
    for t in sinks:
        if t in FG:
            in_cap = sum(FG[nbr][t]["capacity"] for nbr in FG.predecessors(t))
            if in_cap > 0:
                FG.add_edge(t, super_snk, capacity=in_cap)

    if super_src not in FG or super_snk not in FG:
        return 0.0, []

    try:
        flow_val, _ = nx.maximum_flow(FG, super_src, super_snk, capacity="capacity")
    except Exception:
        flow_val = 0.0

    # Enumerate simple paths up to 6 hops between sources and sinks
    paths: List[List[str]] = []
    for s in sources[:5]:
        for t in sinks[:5]:
            if s == t or s not in DG or t not in DG:
                continue
            try:
                for p in nx.all_simple_paths(DG, s, t, cutoff=6):
                    paths.append(p)
                    if len(paths) >= 40:
                        return float(flow_val), paths
            except Exception:
                continue

    return float(flow_val), paths


def simulate_account_freeze(
    G: nx.MultiDiGraph,
    scored_df: pd.DataFrame,
    restricted_accounts: List[str],
    source_accounts: List[str] | None = None,
    sink_accounts: List[str] | None = None,
    top_k_recommendations: int = 5,
) -> FreezeSimulationResult:
    """Hypothetically remove restricted_accounts and quantify flow disruption & bypass routes.

    Simulation only: never initiates real banking actions.
    """
    DG = to_weighted_digraph(G)
    if source_accounts is None or sink_accounts is None:
        inferred_src, inferred_snk = _infer_sources_and_sinks(G, scored_df)
        sources = source_accounts if source_accounts else inferred_src
        sinks = sink_accounts if sink_accounts else inferred_snk
    else:
        sources = list(source_accounts)
        sinks = list(sink_accounts)

    # Restrict flow analysis to suspicious neighborhood subgraph (up to 2 hops from flagged nodes)
    flagged = set(scored_df[scored_df["risk_score"] >= 45.0]["account_id"].tolist()) | set(sources) | set(sinks)
    sub_nodes = set(flagged)
    for a in flagged:
        if a in DG:
            sub_nodes |= set(DG.predecessors(a)) | set(DG.successors(a))
    sub_DG = DG.subgraph(sub_nodes).copy()

    base_flow, base_paths = _compute_multi_source_sink_max_flow(sub_DG, sources, sinks)

    # Post-freeze graph (note: restricting a source or sink itself blocks its incident flow)
    restricted_set: Set[str] = set(restricted_accounts)
    post_DG = sub_DG.copy()
    post_DG.remove_nodes_from([n for n in restricted_set if n in post_DG])
    post_sources = [s for s in sources if s not in restricted_set]
    post_sinks = [t for t in sinks if t not in restricted_set]

    post_flow, rem_paths = _compute_multi_source_sink_max_flow(post_DG, post_sources, post_sinks)
    disrupted = max(0.0, base_flow - post_flow)
    disruption_pct = (disrupted / base_flow * 100.0) if base_flow > 0 else 0.0

    # Greedy single-node choke-point ranking across flagged intermediaries
    candidates = [
        n for n in flagged
        if n in sub_DG and n not in set(sources) and n not in set(sinks)
    ]
    if not candidates:
        candidates = [n for n in flagged if n in sub_DG]

    recs: List[Dict[str, object]] = []
    for cand in candidates[:25]:
        tmp_DG = sub_DG.copy()
        tmp_DG.remove_node(cand)
        c_flow, _ = _compute_multi_source_sink_max_flow(
            tmp_DG,
            [s for s in sources if s != cand],
            [t for t in sinks if t != cand],
        )
        drop = max(0.0, base_flow - c_flow)
        drop_pct = (drop / base_flow * 100.0) if base_flow > 0 else 0.0
        recs.append(
            {
                "account_id": cand,
                "single_freeze_flow_drop": round(drop, 2),
                "single_freeze_drop_pct": round(drop_pct, 1),
            }
        )
    recs.sort(key=lambda r: float(r["single_freeze_flow_drop"]), reverse=True)

    return FreezeSimulationResult(
        restricted_accounts=list(restricted_accounts),
        source_accounts=sources,
        sink_accounts=sinks,
        baseline_max_flow=round(base_flow, 2),
        post_freeze_max_flow=round(post_flow, 2),
        disrupted_flow_amount=round(disrupted, 2),
        disruption_pct=round(disruption_pct, 1),
        baseline_reachable_paths=len(base_paths),
        remaining_reachable_paths=len(rem_paths),
        alternative_routes=rem_paths[:10],
        recommended_chokepoints=recs[:top_k_recommendations],
    )
