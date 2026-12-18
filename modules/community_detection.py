"""Louvain community detection and community-level structural metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import networkx as nx
import pandas as pd

from utils.config import DEFAULT_CONFIG


@dataclass
class CommunitySummary:
    """Structural and transactional summary of a detected account community."""

    community_id: str
    accounts: List[str]
    size: int
    internal_tx_count: int
    internal_volume: float
    external_in_volume: float
    external_out_volume: float
    internal_density: float
    cross_bank_tx_count: int
    risk_score: float = 0.0
    risk_category: str = "Low"
    suspicious_accounts: List[str] = field(default_factory=list)
    risk_breakdown: Dict[str, float] = field(default_factory=dict)
    risk_explanation: str = ""
    cycle_hits: int = 0
    chain_hits: int = 0
    rapid_passthrough_count: int = 0
    connected_suspicious_communities: List[str] = field(default_factory=list)


def detect_communities(
    G: nx.MultiDiGraph,
    seed: int = DEFAULT_CONFIG.random_seed,
    resolution: float = 1.05,
) -> Tuple[List[CommunitySummary], Dict[str, str]]:
    """Partition accounts into communities using weighted Louvain modularity optimization."""
    if G.number_of_nodes() == 0:
        return [], {}

    # Build undirected weighted projection for Louvain modularity
    UG = nx.Graph()
    for n in G.nodes():
        UG.add_node(n)
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        amt = float(data.get("amount", 1.0))
        if UG.has_edge(u, v):
            UG[u][v]["weight"] += amt
        else:
            UG.add_edge(u, v, weight=amt)

    if UG.number_of_edges() == 0:
        raw_comms = [{n} for n in UG.nodes()]
    else:
        raw_comms = list(
            nx.community.louvain_communities(
                UG, weight="weight", resolution=resolution, seed=seed
            )
        )

    # Sort deterministically by size descending
    raw_comms.sort(key=lambda s: (-len(s), sorted(s)[0]))

    account_to_comm: Dict[str, str] = {}
    for idx, members in enumerate(raw_comms):
        cid = f"COMM_{idx + 1:02d}"
        for m in members:
            account_to_comm[m] = cid

    summaries: List[CommunitySummary] = []
    for idx, members in enumerate(raw_comms):
        cid = f"COMM_{idx + 1:02d}"
        member_set = set(members)
        internal_tx = 0
        internal_vol = 0.0
        ext_in = 0.0
        ext_out = 0.0
        cross_bank = 0

        for u, v, data in G.edges(data=True):
            amt = float(data.get("amount", 0.0))
            u_in = u in member_set
            v_in = v in member_set
            if u_in and v_in:
                internal_tx += 1
                internal_vol += amt
                if data.get("is_cross_bank"):
                    cross_bank += 1
            elif v_in and not u_in:
                ext_in += amt
            elif u_in and not v_in:
                ext_out += amt

        sub_dg = nx.DiGraph(G.subgraph(member_set))
        density = nx.density(sub_dg) if len(member_set) > 1 else 0.0

        summaries.append(
            CommunitySummary(
                community_id=cid,
                accounts=sorted(member_set),
                size=len(member_set),
                internal_tx_count=internal_tx,
                internal_volume=round(internal_vol, 2),
                external_in_volume=round(ext_in, 2),
                external_out_volume=round(ext_out, 2),
                internal_density=round(float(density), 4),
                cross_bank_tx_count=cross_bank,
            )
        )

    return summaries, account_to_comm
