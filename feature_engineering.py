"""Account-level transactional, graph, and temporal feature engineering for MULENET5."""

from __future__ import annotations

from typing import Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from modules.community_detection import CommunitySummary
from modules.graph_analysis import compute_graph_centrality
from utils.config import DEFAULT_CONFIG
from utils.helpers import safe_divide


def _compute_holding_and_passthrough(
    df: pd.DataFrame,
    rapid_hours: float = DEFAULT_CONFIG.rapid_transfer_hours,
) -> Dict[str, Dict[str, float]]:
    """Estimate holding time and rapid pass-through ratio via FIFO lot matching without double-counting.

    Each incoming deposit forms a chronological lot with `remaining_amt`. Outgoing transfers
    consume available prior lots in FIFO order so no incoming rupee is ever counted twice and
    matched pass-through flow cannot exceed available incoming funds.
    """
    if df.empty:
        return {}

    ordered = df.sort_values("transaction_timestamp")
    inflows: Dict[str, list] = {}
    outflows: Dict[str, list] = {}

    for row in ordered.itertuples(index=False):
        ts = pd.Timestamp(row.transaction_timestamp)
        amt = float(row.transaction_amount)
        inflows.setdefault(str(row.receiver_account), []).append((ts, amt))
        outflows.setdefault(str(row.sender_account), []).append((ts, amt))

    all_accounts = set(inflows.keys()) | set(outflows.keys())
    stats: Dict[str, Dict[str, float]] = {}

    for acct in all_accounts:
        ins = inflows.get(acct, [])
        outs = outflows.get(acct, [])

        # FIFO queue of [in_ts, remaining_amount] for prior inflows
        lot_queue: list[list[object]] = []
        in_idx = 0
        weighted_hold_sum = 0.0
        matched_total_amt = 0.0
        rapid_matched_amt = 0.0
        min_hold = 999.0
        rapid_tx_hits = 0
        total_out_amt = sum(a for _, a in outs)

        for out_ts, out_amt in outs:
            while in_idx < len(ins) and ins[in_idx][0] <= out_ts:
                lot_queue.append([ins[in_idx][0], float(ins[in_idx][1])])
                in_idx += 1

            needed = float(out_amt)
            tx_had_rapid_lot = False
            while needed > 1e-9 and lot_queue:
                lot_ts = lot_queue[0][0]
                lot_rem = float(lot_queue[0][1])
                take = min(needed, lot_rem)
                dt_h = (out_ts - lot_ts).total_seconds() / 3600.0

                weighted_hold_sum += dt_h * take
                matched_total_amt += take
                if dt_h < min_hold:
                    min_hold = dt_h
                if dt_h <= rapid_hours:
                    rapid_matched_amt += take
                    tx_had_rapid_lot = True

                needed -= take
                lot_rem -= take
                if lot_rem <= 1e-9:
                    lot_queue.pop(0)
                else:
                    lot_queue[0][1] = lot_rem

            if tx_had_rapid_lot:
                rapid_tx_hits += 1

        avg_hold = (weighted_hold_sum / matched_total_amt) if matched_total_amt > 1e-9 else 999.0
        rapid_ratio = safe_divide(rapid_matched_amt, total_out_amt, 0.0)
        stats[acct] = {
            "avg_holding_time_hours": round(avg_hold, 2),
            "min_holding_time_hours": round(min_hold, 2),
            "rapid_passthrough_amount": round(rapid_matched_amt, 2),
            "rapid_passthrough_ratio": round(min(rapid_ratio, 1.0), 4),
            "matched_passthrough_count": int(rapid_tx_hits),
        }
    return stats


def _compute_temporal_burstiness(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Measure daily transaction burstiness and sudden activity spikes per account."""
    if df.empty:
        return {}

    min_ts = df["transaction_timestamp"].min()
    max_ts = df["transaction_timestamp"].max()
    total_days = max((max_ts - min_ts).total_seconds() / 86400.0, 1.0)
    mid_ts = min_ts + (max_ts - min_ts) / 2

    ts_all = pd.to_datetime(df["transaction_timestamp"])
    amt_all = df["transaction_amount"].astype(float)
    acct_df = pd.concat(
        [
            pd.DataFrame({"account_id": df["sender_account"].astype(str).values, "ts": ts_all.values, "amount": amt_all.values}),
            pd.DataFrame({"account_id": df["receiver_account"].astype(str).values, "ts": ts_all.values, "amount": amt_all.values}),
        ],
        ignore_index=True,
    )
    acct_df["day"] = acct_df["ts"].dt.floor("D")
    acct_df["is_early"] = acct_df["ts"] <= mid_ts

    # Vectorized per-account / per-day aggregation (replaces a Python loop over every account).
    daily = (
        acct_df.groupby(["account_id", "day"], sort=False)
        .agg(cnt=("amount", "size"), vol=("amount", "sum"))
        .reset_index()
    )
    g = daily.groupby("account_id", sort=False)
    stats = pd.DataFrame(
        {
            "active_days": g["cnt"].size(),
            "mean_cnt": g["cnt"].mean(),
            "std_cnt": g["cnt"].std(ddof=0),
            "peak_daily_tx": g["cnt"].max(),
            "max_vol": g["vol"].max(),
            "med_vol": g["vol"].median(),
        }
    )
    tot = acct_df.groupby("account_id", sort=False).agg(
        n_tx=("amount", "size"), early_cnt=("is_early", "sum")
    )
    stats = stats.join(tot)
    stats["std_cnt"] = stats["std_cnt"].where(stats["active_days"] > 1, 0.0).fillna(0.0)
    late_cnt = stats["n_tx"] - stats["early_cnt"]

    def _vsafe(num: pd.Series, den: pd.Series, default: float) -> pd.Series:
        out = num / den.where(den.abs() >= 1e-12)
        return out.replace([np.inf, -np.inf], np.nan).fillna(default)

    cv_cnt = _vsafe(stats["std_cnt"], stats["mean_cnt"], 0.0)
    peak_ratio = _vsafe(stats["max_vol"], stats["med_vol"], 1.0)
    shift_ratio = _vsafe(late_cnt + 1.0, stats["early_cnt"] + 1.0, 1.0)
    burst_score = np.minimum(
        1.0,
        0.35 * np.minimum(cv_cnt / 2.0, 1.0)
        + 0.35 * np.minimum(np.log1p(np.maximum(peak_ratio - 1.0, 0.0)) / 3.0, 1.0)
        + 0.30 * np.minimum(stats["peak_daily_tx"].astype(float) / 8.0, 1.0),
    )
    out = pd.DataFrame(
        {
            "active_days": stats["active_days"].astype(int),
            "tx_frequency_per_day": (stats["n_tx"] / total_days).round(4),
            "peak_daily_tx": stats["peak_daily_tx"].astype(int),
            "burstiness_score": burst_score.round(4),
            "activity_shift_ratio": shift_ratio.round(4),
        }
    )
    return {str(k): v for k, v in out.to_dict(orient="index").items()}


def extract_account_features(
    df: pd.DataFrame,
    G: nx.MultiDiGraph,
    cycle_counts: Dict[str, int],
    chain_counts: Dict[str, int],
    communities: list[CommunitySummary],
    account_to_comm: Dict[str, str],
) -> pd.DataFrame:
    """Build the comprehensive account-level feature matrix used by ML, rules, and scoring."""
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    centrality_df = compute_graph_centrality(G)
    hold_stats = _compute_holding_and_passthrough(df)
    burst_stats = _compute_temporal_burstiness(df)
    comm_lookup: Dict[str, CommunitySummary] = {c.community_id: c for c in communities}

    # Aggregate raw volume/count/smurfing/cross-bank features per node
    rows = []
    for node, attrs in G.nodes(data=True):
        total_in = float(attrs.get("total_in", 0.0))
        total_out = float(attrs.get("total_out", 0.0))
        tx_in = int(attrs.get("tx_in_count", 0))
        tx_out = int(attrs.get("tx_out_count", 0))
        total_tx = tx_in + tx_out

        in_amts = [float(d["amount"]) for _, _, d in G.in_edges(node, data=True)]
        out_amts = [float(d["amount"]) for _, _, d in G.out_edges(node, data=True)]
        all_amts = in_amts + out_amts
        avg_amt = float(np.mean(all_amts)) if all_amts else 0.0
        max_amt = float(np.max(all_amts)) if all_amts else 0.0
        avg_in_amt = float(np.mean(in_amts)) if in_amts else 0.0
        avg_out_amt = float(np.mean(out_amts)) if out_amts else 0.0

        # Small deposits consolidated into larger outgoing transfers (or < 0.35 for 1-to-many payroll)
        consolidation_ratio = (
            safe_divide(avg_out_amt, avg_in_amt, 1.0)
            if (tx_in >= 1 and tx_out >= 1 and avg_in_amt > 0)
            else 1.0
        )

        # In/out symmetry: near 1.0 when almost all received money is forwarded
        in_out_symmetry = (
            safe_divide(min(total_in, total_out), max(total_in, total_out), 0.0)
            if (total_in > 0 and total_out > 0)
            else 0.0
        )

        cross_bank_edges = sum(
            1 for _, _, d in G.in_edges(node, data=True) if d.get("is_cross_bank")
        ) + sum(
            1 for _, _, d in G.out_edges(node, data=True) if d.get("is_cross_bank")
        )
        cross_bank_ratio = safe_divide(cross_bank_edges, max(total_tx, 1), 0.0)

        cid = account_to_comm.get(node, "COMM_00")
        csum = comm_lookup.get(cid)
        h = hold_stats.get(node, {})
        b = burst_stats.get(node, {})

        rows.append(
            {
                "account_id": node,
                "primary_bank": attrs.get("bank", "UNSPECIFIED"),
                "first_seen": attrs.get("first_seen"),
                "last_seen": attrs.get("last_seen"),
                "total_in": round(total_in, 2),
                "total_out": round(total_out, 2),
                "total_volume": round(total_in + total_out, 2),
                "net_flow": round(total_in - total_out, 2),
                "tx_in_count": tx_in,
                "tx_out_count": tx_out,
                "total_tx_count": total_tx,
                "avg_tx_amount": round(avg_amt, 2),
                "max_tx_amount": round(max_amt, 2),
                "in_out_symmetry": round(in_out_symmetry, 4),
                "consolidation_ratio": round(consolidation_ratio, 4),
                "avg_holding_time_hours": h.get("avg_holding_time_hours", 999.0),
                "min_holding_time_hours": h.get("min_holding_time_hours", 999.0),
                "rapid_passthrough_amount": h.get("rapid_passthrough_amount", 0.0),
                "rapid_passthrough_ratio": h.get("rapid_passthrough_ratio", 0.0),
                "matched_passthrough_count": h.get("matched_passthrough_count", 0),
                "active_days": b.get("active_days", 1),
                "tx_frequency_per_day": b.get("tx_frequency_per_day", 0.0),
                "peak_daily_tx": b.get("peak_daily_tx", 1),
                "burstiness_score": b.get("burstiness_score", 0.0),
                "activity_shift_ratio": b.get("activity_shift_ratio", 1.0),
                "cross_bank_ratio": round(cross_bank_ratio, 4),
                "cycle_count": int(cycle_counts.get(node, 0)),
                "multihop_chain_count": int(chain_counts.get(node, 0)),
                "community_id": cid,
                "community_size": csum.size if csum else 1,
                "community_internal_density": csum.internal_density if csum else 0.0,
            }
        )

    feat_df = pd.DataFrame(rows).merge(centrality_df, on="account_id", how="left")
    return feat_df
