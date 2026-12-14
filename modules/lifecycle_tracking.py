"""Money mule 4-stage lifecycle state machine (DORMANT, ACTIVATED, BURST, ABANDONED)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from utils.helpers import safe_divide


LIFECYCLE_STAGES = ("DORMANT", "ACTIVATED", "BURST", "ABANDONED", "STEADY")


def track_mule_lifecycles(
    df: pd.DataFrame,
    features_df: pd.DataFrame,
    num_windows: int = 4,
) -> pd.DataFrame:
    """Classify each account's temporal activity trajectory into lifecycle stages.

    Note: A low-activity or steady account is NOT assumed to be a money mule.
    Suspicious lifecycle transitions (e.g. DORMANT -> ACTIVATED -> BURST -> ABANDONED)
    are explicitly distinguished from steady legitimate activity.
    """
    if df.empty or features_df.empty:
        return pd.DataFrame()

    min_ts = df["transaction_timestamp"].min()
    max_ts = df["transaction_timestamp"].max()
    total_span = max((max_ts - min_ts).total_seconds(), 3600.0)
    win_sec = total_span / num_windows

    # Build per-account window stats
    acct_windows: Dict[str, List[Dict[str, float]]] = {}
    acct_counterparties: Dict[str, List[set]] = {}

    for acct in features_df["account_id"].tolist():
        acct_windows[acct] = [{"tx": 0, "vol": 0.0} for _ in range(num_windows)]
        acct_counterparties[acct] = [set() for _ in range(num_windows)]

    for row in df.itertuples(index=False):
        ts = pd.Timestamp(row.transaction_timestamp)
        amt = float(row.transaction_amount)
        w_idx = min(num_windows - 1, int((ts - min_ts).total_seconds() // win_sec))
        u = str(row.sender_account)
        v = str(row.receiver_account)
        if u in acct_windows:
            acct_windows[u][w_idx]["tx"] += 1
            acct_windows[u][w_idx]["vol"] += amt
            acct_counterparties[u][w_idx].add(v)
        if v in acct_windows:
            acct_windows[v][w_idx]["tx"] += 1
            acct_windows[v][w_idx]["vol"] += amt
            acct_counterparties[v][w_idx].add(u)

    feat_lookup = features_df.set_index("account_id")
    results = []

    for acct in features_df["account_id"].tolist():
        wins = acct_windows[acct]
        tx_seq = [int(w["tx"]) for w in wins]
        vol_seq = [float(w["vol"]) for w in wins]
        peak_tx = max(tx_seq)
        peak_vol = max(vol_seq)
        peak_idx = int(np.argmax(tx_seq))
        total_tx = sum(tx_seq)

        row_feat = feat_lookup.loc[acct]
        rapid_ratio = float(row_feat.get("rapid_passthrough_ratio", 0.0))
        burst_score = float(row_feat.get("burstiness_score", 0.0))
        symmetry = float(row_feat.get("in_out_symmetry", 0.0))
        tx_in_c = int(row_feat.get("tx_in_count", 0))
        tx_out_c = int(row_feat.get("tx_out_count", 0))
        consol_r = float(row_feat.get("consolidation_ratio", 1.0))
        cyc_c = int(row_feat.get("cycle_count", 0))
        chain_c = int(row_feat.get("multihop_chain_count", 0))

        is_payroll_pattern = tx_in_c <= 2 and tx_out_c >= 6 and consol_r < 0.35 and cyc_c == 0 and chain_c == 0

        early_tx = sum(tx_seq[: max(1, num_windows // 2)])
        last_tx = tx_seq[-1]
        active_wins = sum(1 for x in tx_seq if x > 0)

        # Determine window-by-window stage trace
        stage_trace: List[str] = []
        seen_cp = set()
        for w_i in range(num_windows):
            w_tx = tx_seq[w_i]
            new_cp = len(acct_counterparties[acct][w_i] - seen_cp)
            seen_cp |= acct_counterparties[acct][w_i]

            if w_tx <= 1 and vol_seq[w_i] < 1000.0:
                stage_trace.append("DORMANT")
            elif not is_payroll_pattern and w_tx >= max(4, peak_tx * 0.7) and (rapid_ratio >= 0.45 or burst_score >= 0.45):
                stage_trace.append("BURST")
            elif not is_payroll_pattern and w_i > 0 and (tx_seq[w_i - 1] <= 1) and (w_tx >= 2 or new_cp >= 2):
                stage_trace.append("ACTIVATED")
            elif not is_payroll_pattern and w_i == num_windows - 1 and peak_tx >= 4 and w_tx <= max(1, int(0.15 * peak_tx)):
                stage_trace.append("ABANDONED")
            else:
                stage_trace.append("STEADY")

        # Assign current/dominant lifecycle classification
        has_dormant_start = tx_seq[0] <= 1 and (vol_seq[0] < 1000.0)
        had_burst = (
            not is_payroll_pattern
            and peak_tx >= 4
            and (rapid_ratio >= 0.45 or symmetry >= 0.65 or burst_score >= 0.50)
        )
        dropped_off = (not is_payroll_pattern) and (last_tx == 0 and peak_tx >= 4 and peak_idx < num_windows - 1)

        if dropped_off and had_burst:
            current_stage = "ABANDONED"
            lifecycle_risk_boost = 14.0
            summary = "Dormant/low baseline followed by high-velocity burst, then abrupt abandonment."
        elif had_burst and active_wins <= 2:
            current_stage = "BURST"
            lifecycle_risk_boost = 12.0
            summary = "Concentrated high-velocity pass-through burst within narrow time window."
        elif has_dormant_start and peak_tx >= 3 and peak_idx >= 1:
            current_stage = "ACTIVATED"
            lifecycle_risk_boost = 8.0
            summary = "Previously dormant account suddenly activated with new counterparties."
        elif total_tx <= 2 and active_wins <= 1:
            current_stage = "DORMANT"
            lifecycle_risk_boost = 0.0
            summary = "Low historical transaction volume (benign until activation spike occurs)."
        else:
            current_stage = "STEADY"
            lifecycle_risk_boost = 0.0
            summary = "Consistent multi-window transaction cadence without burst-abandonment pattern."

        results.append(
            {
                "account_id": acct,
                "lifecycle_stage": current_stage,
                "lifecycle_trace": " -> ".join(stage_trace),
                "window_tx_counts": str(tx_seq),
                "peak_window_volume": round(peak_vol, 2),
                "lifecycle_risk_boost": lifecycle_risk_boost,
                "lifecycle_summary": summary,
            }
        )

    return pd.DataFrame(results)
