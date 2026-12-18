"""Timing-aware Freeze Simulator using post-freeze Max-Flow, Min-Cut, and Choke-Points."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import networkx as nx
import pandas as pd

from modules.graph_builder import build_transaction_graph, to_weighted_digraph


@dataclass
class FreezeSimulationResult:
    """Analytical before-and-after impact of hypothetically restricting selected accounts."""

    restricted_accounts: List[str]
    source_accounts: List[str]
    sink_accounts: List[str]
    freeze_timestamp: Optional[pd.Timestamp]
    already_moved_flow: float
    pre_freeze_tx_count: int
    post_freeze_tx_count: int
    baseline_max_flow: float
    post_freeze_max_flow: float
    disrupted_flow_amount: float
    disruption_pct: float
    baseline_reachable_paths: int
    remaining_reachable_paths: int
    alternative_routes: List[List[str]]
    recommended_chokepoints: List[Dict[str, object]] = field(default_factory=list)
    assumptions_note: str = (
        "Theoretical post-freeze flow estimate: transactions occurring at or before the "
        "simulated freeze timestamp have already settled and are excluded from preventable flow."
    )


def _infer_sources_and_sinks(
    G: nx.MultiDiGraph,
    scored_df: pd.DataFrame,
    min_risk: float = 50.0,
) -> tuple[List[str], List[str]]:
    """Identify upstream suspicious originators and downstream cashout/sink nodes."""
    if scored_df.empty or G.number_of_nodes() == 0:
        return [], []

    susp = [a for a in scored_df[scored_df["risk_score"] >= min_risk]["account_id"].tolist() if a in G]
    if not susp:
        susp = [a for a in scored_df["account_id"].tolist() if a in G][:8]

    sources = []
    sinks = []
    for acct in susp:
        t_in = float(G.nodes[acct].get("total_in", 0.0))
        t_out = float(G.nodes[acct].get("total_out", 0.0))
        if t_out > t_in * 1.15 or G.in_degree(acct) == 0:
            sources.append(acct)
        elif t_in > t_out * 1.15 or G.out_degree(acct) == 0:
            sinks.append(acct)

    if not sources:
        sources = susp[: max(1, len(susp) // 3)]
    if not sinks:
        sinks = [a for a in susp if a not in sources][-max(1, len(susp) // 3):]
    if not sinks and len(susp) >= 2:
        sinks = [susp[-1]]
    return sources, [s for s in sinks if s not in sources] or sinks


def _is_path_chronological(DG: nx.DiGraph, path: List[str]) -> bool:
    """Check whether edges along a simple path have non-decreasing earliest/latest timestamps."""
    prev_ts = None
    for i in range(len(path) - 1):
        edata = DG[path[i]][path[i + 1]]
        e_min = edata.get("min_ts")
        e_max = edata.get("max_ts")
        if e_min is None or e_max is None:
            continue
        if prev_ts is not None and pd.Timestamp(e_max) < pd.Timestamp(prev_ts):
            return False
        prev_ts = e_min if prev_ts is None else max(pd.Timestamp(prev_ts), pd.Timestamp(e_min))
    return True


def _compute_multi_source_sink_max_flow(
    DG: nx.DiGraph,
    sources: List[str],
    sinks: List[str],
) -> tuple[float, List[List[str]]]:
    """Compute aggregate max flow from super-source to super-sink and chronological paths."""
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

    paths: List[List[str]] = []
    for s in sources[:5]:
        for t in sinks[:5]:
            if s == t or s not in DG or t not in DG:
                continue
            try:
                for p in nx.all_simple_paths(DG, s, t, cutoff=6):
                    if _is_path_chronological(DG, p):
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
    df: pd.DataFrame | None = None,
    freeze_timestamp: Optional[pd.Timestamp] = None,
) -> FreezeSimulationResult:
    """Hypothetically restrict accounts AFTER `freeze_timestamp` and quantify preventable flow.

    - Transactions with `timestamp <= freeze_timestamp` already occurred and are tallied as
      `already_moved_flow` (NOT preventable).
    - Only transactions with `timestamp > freeze_timestamp` enter the disruption graph.
    - When `df` is not provided, falls back to edge timestamps stored on `G`.
    """
    # Extract edge dataframe if `df` not explicitly supplied
    if df is not None and not df.empty:
        tx_df = df
    else:
        edge_rows = []
        for u, v, data in G.edges(data=True):
            edge_rows.append(
                {
                    "transaction_id": data.get("transaction_id", ""),
                    "sender_account": u,
                    "receiver_account": v,
                    "transaction_amount": float(data.get("amount", 0.0)),
                    "transaction_timestamp": pd.Timestamp(data["timestamp"]) if data.get("timestamp") is not None else pd.Timestamp("2026-01-01"),
                    "transaction_type": data.get("transaction_type", "TRANSFER"),
                    "transaction_status": data.get("transaction_status", "COMPLETED"),
                    "originating_bank": data.get("originating_bank", "UNSPECIFIED"),
                    "receiving_bank": data.get("receiving_bank", "UNSPECIFIED"),
                    "is_cross_bank": data.get("is_cross_bank", False),
                }
            )
        tx_df = pd.DataFrame(edge_rows)

    if tx_df.empty:
        return FreezeSimulationResult(
            restricted_accounts=list(restricted_accounts),
            source_accounts=[],
            sink_accounts=[],
            freeze_timestamp=freeze_timestamp,
            already_moved_flow=0.0,
            pre_freeze_tx_count=0,
            post_freeze_tx_count=0,
            baseline_max_flow=0.0,
            post_freeze_max_flow=0.0,
            disrupted_flow_amount=0.0,
            disruption_pct=0.0,
            baseline_reachable_paths=0,
            remaining_reachable_paths=0,
            alternative_routes=[],
        )

    eff_freeze_ts = (
        pd.Timestamp(freeze_timestamp)
        if freeze_timestamp is not None
        else pd.Timestamp(tx_df["transaction_timestamp"].quantile(0.25))
    )

    pre_df = tx_df[tx_df["transaction_timestamp"] <= eff_freeze_ts]
    post_df = tx_df[tx_df["transaction_timestamp"] > eff_freeze_ts]

    flagged_all = set(scored_df[scored_df["risk_score"] >= 45.0]["account_id"].tolist())
    pre_susp = pre_df[
        pre_df["sender_account"].isin(flagged_all) | pre_df["receiver_account"].isin(flagged_all)
    ]
    already_moved = float(pre_susp["transaction_amount"].sum()) if not pre_susp.empty else 0.0

    post_G = build_transaction_graph(post_df)
    DG = to_weighted_digraph(post_G)

    if source_accounts is None or sink_accounts is None:
        inferred_src, inferred_snk = _infer_sources_and_sinks(post_G, scored_df)
        sources = source_accounts if source_accounts else inferred_src
        sinks = sink_accounts if sink_accounts else inferred_snk
    else:
        sources = list(source_accounts)
        sinks = list(sink_accounts)

    flagged = flagged_all | set(sources) | set(sinks)
    sub_nodes = set(n for n in flagged if n in DG)
    for a in list(sub_nodes):
        sub_nodes |= set(DG.predecessors(a)) | set(DG.successors(a))
    sub_DG = DG.subgraph(sub_nodes).copy()

    base_flow, base_paths = _compute_multi_source_sink_max_flow(sub_DG, sources, sinks)

    restricted_set: Set[str] = set(restricted_accounts)
    post_DG = sub_DG.copy()
    post_DG.remove_nodes_from([n for n in restricted_set if n in post_DG])
    post_sources = [s for s in sources if s not in restricted_set]
    post_sinks = [t for t in sinks if t not in restricted_set]

    post_flow, rem_paths = _compute_multi_source_sink_max_flow(post_DG, post_sources, post_sinks)
    disrupted = max(0.0, base_flow - post_flow)
    disruption_pct = (disrupted / base_flow * 100.0) if base_flow > 0 else 0.0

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
        freeze_timestamp=eff_freeze_ts,
        already_moved_flow=round(already_moved, 2),
        pre_freeze_tx_count=int(len(pre_df)),
        post_freeze_tx_count=int(len(post_df)),
        baseline_max_flow=round(base_flow, 2),
        post_freeze_max_flow=round(post_flow, 2),
        disrupted_flow_amount=round(disrupted, 2),
        disruption_pct=round(disruption_pct, 1),
        baseline_reachable_paths=len(base_paths),
        remaining_reachable_paths=len(rem_paths),
        alternative_routes=rem_paths[:10],
        recommended_chokepoints=recs[:top_k_recommendations],
    )
