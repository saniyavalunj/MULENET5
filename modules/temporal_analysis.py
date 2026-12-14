"""Temporal graph evolution, daily/weekly windows, and time-travel snapshot replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import networkx as nx
import pandas as pd

from modules.cycle_detection import detect_circular_transactions
from modules.graph_builder import build_transaction_graph, filter_transactions_by_time


@dataclass
class TemporalSnapshot:
    """Point-in-time graph state computed strictly from transactions <= cutoff_ts."""

    cutoff_ts: pd.Timestamp
    graph: nx.MultiDiGraph
    tx_count: int
    account_count: int
    total_volume: float
    newly_activated_accounts: List[str]
    active_cycles_count: int
    recent_events: pd.DataFrame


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
    """Construct a strict past-only network snapshot up to cutoff_ts (no future leakage)."""
    past_df = filter_transactions_by_time(df, end_ts=cutoff_ts)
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

    cycles, _ = detect_circular_transactions(G, max_cycle_length=5, max_cycles=40)
    recent_events = (
        window_df.sort_values("transaction_timestamp", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    return TemporalSnapshot(
        cutoff_ts=pd.Timestamp(cutoff_ts),
        graph=G,
        tx_count=int(len(past_df)),
        account_count=int(G.number_of_nodes()),
        total_volume=round(float(past_df["transaction_amount"].sum()), 2) if not past_df.empty else 0.0,
        newly_activated_accounts=newly_activated,
        active_cycles_count=len(cycles),
        recent_events=recent_events,
    )
