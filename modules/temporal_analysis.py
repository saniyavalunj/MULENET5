"""Temporal graph evolution, daily/weekly windows, and leakage-free historical snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import networkx as nx
import pandas as pd

from modules.anomaly_detection import compute_rule_based_signals, run_isolation_forest
from modules.community_detection import detect_communities
from modules.cycle_detection import detect_circular_transactions
from modules.feature_engineering import extract_account_features
from modules.graph_analysis import detect_multihop_chains
from modules.graph_builder import build_transaction_graph, filter_transactions_by_time
from modules.lifecycle_tracking import track_mule_lifecycles
from modules.risk_scoring import compute_network_risk_scores
from modules.taint_analysis import run_taint_analysis


@dataclass
class TemporalSnapshot:
    """Point-in-time graph and risk state computed strictly from transactions <= cutoff_ts."""

    cutoff_ts: pd.Timestamp
    graph: nx.MultiDiGraph
    tx_count: int
    account_count: int
    total_volume: float
    newly_activated_accounts: List[str]
    active_cycles_count: int
    recent_events: pd.DataFrame
    scored_accounts: pd.DataFrame = field(default_factory=pd.DataFrame)


def build_temporal_activity_series(
    df: pd.DataFrame,
    scored_df: pd.DataFrame,
    freq: str = "D",
) -> pd.DataFrame:
    """Aggregate transaction volume, suspicious volume, and newly active accounts per time window."""
    if df.empty:
        return pd.DataFrame()

    susp_set = set()
    if not scored_df.empty:
        susp_set = set(
            scored_df[scored_df["risk_score"] >= 58.0]["account_id"].tolist()
        )

    work = df.copy()
    work["period"] = work["transaction_timestamp"].dt.floor(freq)
    work["is_susp_tx"] = (
        work["sender_account"].isin(susp_set) | work["receiver_account"].isin(susp_set)
    )

    seen_accts = set()
    rows = []
    for period, grp in work.groupby("period"):
        period_accts = set(grp["sender_account"]) | set(grp["receiver_account"])
        new_accts = period_accts - seen_accts
        seen_accts |= period_accts

        susp_grp = grp[grp["is_susp_tx"]]
        rows.append(
            {
                "period": pd.Timestamp(period),
                "tx_count": int(len(grp)),
                "total_volume": round(float(grp["transaction_amount"].sum()), 2),
                "suspicious_tx_count": int(len(susp_grp)),
                "suspicious_volume": round(float(susp_grp["transaction_amount"].sum()), 2),
                "active_accounts": int(len(period_accts)),
                "newly_activated_accounts": int(len(new_accts)),
            }
        )

    return pd.DataFrame(rows).sort_values("period").reset_index(drop=True)


def generate_timeline_checkpoints(
    df: pd.DataFrame,
    num_steps: int = 16,
) -> List[pd.Timestamp]:
    """Return ordered chronological timestamps spanning the dataset for time-travel replay."""
    if df.empty:
        return []
    t_min = df["transaction_timestamp"].min()
    t_max = df["transaction_timestamp"].max()
    if t_min == t_max:
        return [t_max]
    grid = pd.date_range(start=t_min, end=t_max, periods=max(2, num_steps))
    return [pd.Timestamp(ts) for ts in grid]


def build_time_travel_snapshot(
    df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    prev_cutoff_ts: pd.Timestamp | None = None,
) -> TemporalSnapshot:
    """Construct a strict past-only network & risk snapshot up to cutoff_ts (zero future leakage).

    Every metric, lifecycle stage, taint percentage, and risk score on the snapshot is
    computed exclusively from transactions with `transaction_timestamp <= cutoff_ts`.
    """
    eff_cutoff = pd.Timestamp(cutoff_ts)
    past_df = filter_transactions_by_time(df, end_ts=eff_cutoff)
    G = build_transaction_graph(past_df)

    if prev_cutoff_ts is not None:
        earlier_df = filter_transactions_by_time(df, end_ts=prev_cutoff_ts)
        earlier_accts = (
            set(earlier_df["sender_account"]) | set(earlier_df["receiver_account"])
            if not earlier_df.empty
            else set()
        )
        window_df = past_df[past_df["transaction_timestamp"] > prev_cutoff_ts]
    else:
        earlier_accts = set()
        window_df = past_df

    current_accts = set(G.nodes())
    newly_activated = sorted(current_accts - earlier_accts)

    cycles, cycle_counts = detect_circular_transactions(G, max_cycle_length=5, max_cycles=40)
    chains, chain_counts = detect_multihop_chains(G, max_chains=50)
    comms, acct_to_comm = detect_communities(G)

    scored_past = pd.DataFrame()
    if not past_df.empty and G.number_of_nodes() > 0:
        feats = extract_account_features(past_df, G, cycle_counts, chain_counts, comms, acct_to_comm)
        feats = compute_rule_based_signals(feats)
        if len(feats) >= 5:
            feats, _ = run_isolation_forest(feats)
        else:
            feats["ml_anomaly_score"] = 0.0
            feats["ml_is_outlier"] = False
            feats["ml_top_drivers"] = [[] for _ in range(len(feats))]
            feats["ml_explanation_method"] = "Insufficient sample size (<5 accounts)"

        life_past = track_mule_lifecycles(past_df, feats, as_of_ts=eff_cutoff)
        prelim, _ = compute_network_risk_scores(G, feats, life_past, comms)
        seeds = prelim[prelim["risk_score"] >= 58.0]["account_id"].head(4).tolist() if not prelim.empty else []
        taint_past = run_taint_analysis(past_df, seed_accounts=seeds)
        scored_past, _ = compute_network_risk_scores(
            G, feats, life_past, comms, taint_df=taint_past.account_taint_df
        )

    recent_events = (
        window_df.sort_values("transaction_timestamp", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    return TemporalSnapshot(
        cutoff_ts=eff_cutoff,
        graph=G,
        tx_count=int(len(past_df)),
        account_count=int(G.number_of_nodes()),
        total_volume=round(float(past_df["transaction_amount"].sum()), 2) if not past_df.empty else 0.0,
        newly_activated_accounts=newly_activated,
        active_cycles_count=len(cycles),
        recent_events=recent_events,
        scored_accounts=scored_past,
    )
