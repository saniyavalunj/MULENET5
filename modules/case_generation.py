"""Automatic investigation case grouping from connected alerts, cycles, and communities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import networkx as nx
import numpy as np
import pandas as pd

from modules.cycle_detection import DetectedCycle
from modules.graph_analysis import MultihopChain
from utils.helpers import risk_category_from_score


@dataclass
class InvestigationCase:
    """A consolidated forensic case grouping interconnected suspicious accounts."""

    case_id: str
    title: str
    risk_score: float
    risk_level: str
    accounts: List[str]
    account_count: int
    total_volume: float
    suspicious_tx_count: int
    primary_patterns: List[str]
    suspicious_paths: List[str]
    earliest_timestamp: pd.Timestamp
    latest_timestamp: pd.Timestamp
    grouping_explanation: str
    status: str = "Open"
    tx_ids: List[str] = field(default_factory=list)


def generate_investigation_cases(
    df: pd.DataFrame,
    G: nx.MultiDiGraph,
    scored_df: pd.DataFrame,
    cycles: List[DetectedCycle],
    chains: List[MultihopChain],
    min_account_risk: float = 45.0,
) -> List[InvestigationCase]:
    """Consolidate related account alerts into connected multi-account investigation cases."""
    if scored_df.empty or df.empty:
        return []

    flagged_df = scored_df[scored_df["risk_score"] >= min_account_risk].copy()
    if flagged_df.empty:
        return []

    flagged_set: Set[str] = set(flagged_df["account_id"].tolist())
    acct_info = flagged_df.set_index("account_id")

    # Build a case-grouping undirected graph connecting flagged accounts via:
    # 1. Direct transactions between flagged accounts
    # 2. Shared cycle or multi-hop chain participation
    # 3. Same community if they share a 1-hop bridge neighbor
    UG = nx.Graph()
    for acct in flagged_set:
        UG.add_node(acct)

    for u, v, _ in G.edges(data=True):
        if u in flagged_set and v in flagged_set and u != v:
            UG.add_edge(u, v, link_reason="direct_transfer")

    for cyc in cycles:
        cyc_flagged = [a for a in cyc.accounts if a in flagged_set]
        for i in range(len(cyc_flagged) - 1):
            UG.add_edge(cyc_flagged[i], cyc_flagged[i + 1], link_reason="shared_cycle")

    for ch in chains:
        ch_flagged = [a for a in ch.path if a in flagged_set]
        for i in range(len(ch_flagged) - 1):
            UG.add_edge(ch_flagged[i], ch_flagged[i + 1], link_reason="shared_chain")

    # Also bridge flagged accounts sharing the exact same suspicious counterparty within same community
    for acct in list(flagged_set):
        nbrs = set(G.predecessors(acct)) | set(G.successors(acct))
        for nbr in nbrs:
            if nbr in flagged_set:
                continue
            nbr_flagged_peers = [
                p for p in (set(G.predecessors(nbr)) | set(G.successors(nbr)))
                if p in flagged_set and p != acct
                and acct_info.at[p, "community_id"] == acct_info.at[acct, "community_id"]
            ]
            for peer in nbr_flagged_peers[:4]:
                UG.add_edge(acct, peer, link_reason="shared_counterparty")

    components = sorted(
        nx.connected_components(UG),
        key=lambda comp: (-len(comp), -max(float(acct_info.at[a, "risk_score"]) for a in comp)),
    )

    cases: List[InvestigationCase] = []
    for idx, comp in enumerate(components):
        case_id = f"CASE-2026-{idx + 1:03d}"
        members = sorted(
            comp,
            key=lambda a: float(acct_info.at[a, "risk_score"]),
            reverse=True,
        )
        member_set = set(members)

        # Transactions touching any member of this case
        case_tx = df[
            df["sender_account"].isin(member_set) & df["receiver_account"].isin(member_set)
        ]
        # If single-node case (smurfing mule receiving from victims), include 1-hop touching tx
        if case_tx.empty:
            case_tx = df[
                df["sender_account"].isin(member_set) | df["receiver_account"].isin(member_set)
            ]

        total_vol = float(case_tx["transaction_amount"].sum()) if not case_tx.empty else 0.0
        t_min = case_tx["transaction_timestamp"].min() if not case_tx.empty else df["transaction_timestamp"].min()
        t_max = case_tx["transaction_timestamp"].max() if not case_tx.empty else df["transaction_timestamp"].max()

        member_scores = [float(acct_info.at[a, "risk_score"]) for a in members]
        top_score = max(member_scores)
        mean_score = float(np.mean(member_scores))
        size_bonus = min(8.0, (len(members) - 1) * 1.8)
        case_risk = round(min(100.0, 0.65 * top_score + 0.35 * mean_score + size_bonus), 2)
        risk_level = risk_category_from_score(case_risk)

        # Collect patterns and paths relevant to this case
        rel_cycles = [c for c in cycles if set(c.accounts) & member_set]
        rel_chains = [c for c in chains if set(c.path) & member_set]

        patterns: List[str] = []
        paths: List[str] = []
        if rel_cycles:
            patterns.append(f"Circular Laundering ({len(rel_cycles)} cycle(s))")
            for c in rel_cycles[:3]:
                paths.append(" -> ".join(c.accounts + [c.accounts[0]]) + f" ({c.duration_hours:.1f}h)")
        if rel_chains:
            patterns.append(f"Multi-Hop Layering ({len(rel_chains)} chain(s))")
            for ch in rel_chains[:3]:
                paths.append(" -> ".join(ch.path) + f" ({ch.duration_hours:.1f}h)")

        stages = set(acct_info.loc[members, "lifecycle_stage"].tolist())
        if "ABANDONED" in stages or "BURST" in stages:
            patterns.append("Mule Activation / Burst / Abandonment")
        if any(float(acct_info.at[a, "rapid_passthrough_ratio"]) >= 0.6 for a in members):
            patterns.append("Rapid Pass-Through Transfers")
        if any(float(acct_info.at[a, "consolidation_ratio"]) >= 1.8 for a in members):
            patterns.append("Smurfing / Deposit Consolidation")
        if not patterns:
            patterns.append("Anomalous Network Cluster")

        # Explain why these accounts were grouped
        link_types = set()
        for u, v, d in UG.subgraph(member_set).edges(data=True):
            link_types.add(d.get("link_reason", "direct_transfer"))

        if len(members) == 1:
            reason_txt = (
                f"Single-hub alert centered on {members[0]} (no other flagged accounts directly connected above threshold)."
            )
            title = f"Single-Hub Mule Activity ({members[0]})"
        else:
            reasons = []
            if "direct_transfer" in link_types:
                reasons.append("direct inter-account transfers")
            if "shared_cycle" in link_types:
                reasons.append("overlapping circular flows")
            if "shared_chain" in link_types:
                reasons.append("shared multi-hop layering chains")
            if "shared_counterparty" in link_types:
                reasons.append("common counterparties within the same community")
            reason_txt = (
                f"Grouped {len(members)} flagged accounts linked via " + ", ".join(reasons) + "."
            )
            if rel_cycles:
                title = f"Circular Mule Syndicate ({len(members)} Accounts)"
            elif rel_chains:
                title = f"Multi-Hop Layering Ring ({len(members)} Accounts)"
            elif "ABANDONED" in stages:
                title = f"Burst & Abandonment Cluster ({len(members)} Accounts)"
            else:
                title = f"Coordinated Mule Network ({len(members)} Accounts)"

        cases.append(
            InvestigationCase(
                case_id=case_id,
                title=title,
                risk_score=case_risk,
                risk_level=risk_level,
                accounts=members,
                account_count=len(members),
                total_volume=round(total_vol, 2),
                suspicious_tx_count=int(len(case_tx)),
                primary_patterns=patterns,
                suspicious_paths=paths,
                earliest_timestamp=pd.Timestamp(t_min),
                latest_timestamp=pd.Timestamp(t_max),
                grouping_explanation=reason_txt,
                status="Open",
                tx_ids=case_tx["transaction_id"].astype(str).tolist() if not case_tx.empty else [],
            )
        )

    cases.sort(key=lambda c: (c.risk_score, c.total_volume), reverse=True)
    for i, c in enumerate(cases):
        c.case_id = f"CASE-2026-{i + 1:03d}"
    return cases
