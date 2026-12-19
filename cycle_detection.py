"""Temporal-aware circular transaction (cycle) detection for MULENET5."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd

from modules.graph_builder import to_weighted_digraph
from utils.config import DEFAULT_CONFIG


@dataclass
class DetectedCycle:
    """Represents a validated circular flow pattern across accounts."""

    cycle_id: str
    accounts: List[str]
    cycle_length: int
    total_cycle_volume: float
    min_edge_amount: float
    max_edge_amount: float
    amount_retention_ratio: float
    duration_hours: float
    is_chronological: bool
    cross_bank_hops: int
    suspicion_label: str
    start_timestamp: Optional[pd.Timestamp] = None
    end_timestamp: Optional[pd.Timestamp] = None
    edge_tx_ids: List[str] = field(default_factory=list)


def _find_chronological_cycle_walk(
    G: nx.MultiDiGraph,
    cycle_nodes: List[str],
    max_cycle_hours: float,
) -> Optional[Tuple[List[str], List[dict], float]]:
    """Verify if a directed cycle has a time-ordered transaction sequence within max_cycle_hours.

    Tests every cyclic rotation so detection does not depend on nx.simple_cycles' starting node.
    """
    k = len(cycle_nodes)
    best_walk: Optional[List[dict]] = None
    best_order: Optional[List[str]] = None
    best_duration: float = float("inf")

    for rot in range(k):
        rotated = cycle_nodes[rot:] + cycle_nodes[:rot]
        edges_per_hop: List[List[dict]] = []
        missing = False
        for i in range(k):
            u = rotated[i]
            v = rotated[(i + 1) % k]
            raw_dict = G.get_edge_data(u, v) or {}
            hop_edges = sorted(raw_dict.values(), key=lambda d: pd.Timestamp(d["timestamp"]))
            if not hop_edges:
                missing = True
                break
            edges_per_hop.append(hop_edges)
        if missing:
            continue

        for first_edge in edges_per_hop[0]:
            current_ts = pd.Timestamp(first_edge["timestamp"])
            start_ts = current_ts
            walk = [first_edge]
            valid = True
            for hop_idx in range(1, k):
                chosen = None
                for cand in edges_per_hop[hop_idx]:
                    cand_ts = pd.Timestamp(cand["timestamp"])
                    if cand_ts >= current_ts and (cand_ts - start_ts).total_seconds() / 3600.0 <= max_cycle_hours:
                        chosen = cand
                        break
                if chosen is None:
                    valid = False
                    break
                walk.append(chosen)
                current_ts = pd.Timestamp(chosen["timestamp"])

            if valid:
                dur = (current_ts - start_ts).total_seconds() / 3600.0
                if dur < best_duration:
                    best_duration = dur
                    best_walk = walk
                    best_order = rotated

    if best_walk is None or best_order is None:
        return None
    return best_order, best_walk, best_duration


def _bounded_simple_cycles(
    sub: nx.DiGraph,
    ordered: List[str],
    max_len: int,
    max_cycles: int = 3000,
    max_steps: int = 1_500_000,
) -> List[List[str]]:
    """Enumerate simple directed cycles up to `max_len` nodes in a deterministic order.

    Each cycle is reported once, rooted at its lowest-ranked node (rank = position in `ordered`).
    A step budget keeps dense components from blowing up; hitting it truncates deterministically.
    """
    rank = {n: i for i, n in enumerate(ordered)}
    adj = {n: sorted(sub.adj[n], key=rank.__getitem__) for n in ordered}
    cycles: List[List[str]] = []
    steps = 0

    for start in ordered:
        r0 = rank[start]
        path = [start]
        on_path = {start}

        def dfs(u: str) -> bool:
            nonlocal steps
            for v in adj[u]:
                steps += 1
                if steps > max_steps or len(cycles) >= max_cycles:
                    return True
                if v == start:
                    if len(path) >= 2:
                        cycles.append(list(path))
                elif rank[v] > r0 and v not in on_path and len(path) < max_len:
                    path.append(v)
                    on_path.add(v)
                    stop = dfs(v)
                    path.pop()
                    on_path.discard(v)
                    if stop:
                        return True
            return False

        if dfs(start):
            break
    return cycles


def detect_circular_transactions(
    G: nx.MultiDiGraph,
    max_cycle_length: int = DEFAULT_CONFIG.max_cycle_length,
    max_cycle_hours: float = DEFAULT_CONFIG.max_cycle_hours,
    max_cycles: int = 150,
) -> Tuple[List[DetectedCycle], Dict[str, int]]:
    """Detect circular money flows using SCC pruning + temporal order verification.

    Filters out benign 2-node long-delay low-retention refunds so not every graph cycle is
    treated as fraudulent.
    """
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return [], {}

    DG = to_weighted_digraph(G)
    # Process smaller, tighter SCCs first so laundering rings are never starved by a large ambient component.
    # Tie-break by smallest node id so ordering never depends on Python's per-run string hashing.
    sccs = sorted(
        [c for c in nx.strongly_connected_components(DG) if len(c) >= 2],
        key=lambda c: (len(c), min(c)),
    )
    node_order = {n: i for i, n in enumerate(DG.nodes())}
    detected: List[DetectedCycle] = []
    account_cycle_counts: Dict[str, int] = {n: 0 for n in G.nodes()}

    cycle_idx = 1
    for scc in sccs:
        # Build the SCC subgraph in a fixed node order (a plain subgraph view iterates a hash-ordered
        # set, which made cycle results change between runs).
        ordered = sorted(scc, key=node_order.__getitem__)
        sub = nx.DiGraph()
        sub.add_nodes_from(ordered)
        for u in ordered:
            for v in DG.adj[u]:
                if v in scc:
                    sub.add_edge(u, v)
        # Deterministic bounded cycle enumeration (fixed node order, work budget) so the same
        # input always yields the same cycles, regardless of Python's per-run string hashing.
        raw_cycles = _bounded_simple_cycles(sub, ordered, max_cycle_length)
        raw_cycles.sort(key=lambda c: (len(c), [node_order[n] for n in c]))

        scc_checked = 0
        for cyc in raw_cycles:
            scc_checked += 1
            if len(detected) >= max_cycles or scc_checked > 400:
                break
            if len(cyc) < 2 or len(cyc) > max_cycle_length:
                continue

            chrono = _find_chronological_cycle_walk(G, cyc, max_cycle_hours=max_cycle_hours)
            # Only treat temporally feasible cycles as circular flow candidates
            if chrono is None:
                continue

            walk_order, walk_edges, duration_h = chrono
            cyc = walk_order
            amounts = [float(e["amount"]) for e in walk_edges]
            tx_ids = [str(e["transaction_id"]) for e in walk_edges]
            timestamps = [pd.Timestamp(e["timestamp"]) for e in walk_edges]
            cross_banks = sum(1 for e in walk_edges if e.get("is_cross_bank"))
            is_chrono = True
            start_ts = min(timestamps)
            end_ts = max(timestamps)

            min_amt = min(amounts) if amounts else 0.0
            max_amt = max(amounts) if amounts else 0.0
            retention = (min_amt / max_amt) if max_amt > 0 else 0.0

            # Guard against false positives: benign 2-party slow partial refund/settlement
            if len(cyc) == 2 and (duration_h > 24.0 or retention < 0.55):
                continue

            if len(cyc) >= 3 and duration_h <= 24.0 and retention >= 0.65:
                label = "High-Risk Rapid Laundering Cycle"
            elif len(cyc) >= 3 and retention >= 0.50:
                label = "Suspicious Chronological Cycle"
            else:
                label = "Structural Bidirectional Loop (Review)"

            detected.append(
                DetectedCycle(
                    cycle_id=f"CYC_{cycle_idx:03d}",
                    accounts=list(cyc),
                    cycle_length=len(cyc),
                    total_cycle_volume=round(sum(amounts), 2),
                    min_edge_amount=round(min_amt, 2),
                    max_edge_amount=round(max_amt, 2),
                    amount_retention_ratio=round(retention, 3),
                    duration_hours=round(duration_h, 2),
                    is_chronological=is_chrono,
                    cross_bank_hops=cross_banks,
                    suspicion_label=label,
                    start_timestamp=start_ts,
                    end_timestamp=end_ts,
                    edge_tx_ids=tx_ids,
                )
            )
            cycle_idx += 1

            # Only increment risk-relevant cycle counts for non-trivial or rapid cycles
            if label != "Structural Bidirectional Loop (Review)":
                for acct in cyc:
                    account_cycle_counts[acct] = account_cycle_counts.get(acct, 0) + 1

    detected.sort(
        key=lambda c: (c.is_chronological, c.cycle_length >= 3, c.total_cycle_volume),
        reverse=True,
    )
    return detected, account_cycle_counts
