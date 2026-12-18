"""Money mule 4-stage lifecycle state machine with timestamp-based explanations."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


LIFECYCLE_STAGES = ("DORMANT", "ACTIVATED", "BURST", "ABANDONED", "STEADY")


def track_mule_lifecycles(
    df: pd.DataFrame,
    features_df: pd.DataFrame,
    num_windows: int = 4,
    as_of_ts: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Classify each account's temporal activity trajectory into lifecycle stages.

    Thresholds & rules:
    - Observation window spans [min_ts, effective_end_ts] (default dataset max_ts or as_of_ts).
    - Inactivity threshold for ABANDONED = max(5.0 days, 20% of observation span) AND
      requires prior high-velocity burst (peak_window_tx >= 4 with pass-through/symmetry/burst).
    - Low-volume accounts are NEVER marked ABANDONED merely for having few transactions.
    """
    if df.empty or features_df.empty:
        return pd.DataFrame()

    effective_end = pd.Timestamp(as_of_ts) if as_of_ts is not None else df["transaction_timestamp"].max()
    scoped_df = df[df["transaction_timestamp"] <= effective_end].copy()
    if scoped_df.empty:
        return pd.DataFrame()

    min_ts = scoped_df["transaction_timestamp"].min()
    total_span_sec = max((effective_end - min_ts).total_seconds(), 3600.0)
    total_span_days = total_span_sec / 86400.0
    win_sec = total_span_sec / num_windows
    inactivity_threshold_days = round(max(5.0, 0.20 * total_span_days), 1)

    acct_windows: Dict[str, List[Dict[str, float]]] = {}
    acct_counterparties: Dict[str, List[set]] = {}
    acct_in_counts: Dict[str, int] = {}
    acct_out_counts: Dict[str, int] = {}
    acct_first_ts: Dict[str, pd.Timestamp] = {}
    acct_last_ts: Dict[str, pd.Timestamp] = {}

    for acct in features_df["account_id"].tolist():
        acct_windows[acct] = [{"tx": 0, "vol": 0.0} for _ in range(num_windows)]
        acct_counterparties[acct] = [set() for _ in range(num_windows)]
        acct_in_counts[acct] = 0
        acct_out_counts[acct] = 0

    for row in scoped_df.itertuples(index=False):
        ts = pd.Timestamp(row.transaction_timestamp)
        amt = float(row.transaction_amount)
        w_idx = min(num_windows - 1, max(0, int((ts - min_ts).total_seconds() // win_sec)))
        u = str(row.sender_account)
        v = str(row.receiver_account)
        if u in acct_windows:
            acct_windows[u][w_idx]["tx"] += 1
            acct_windows[u][w_idx]["vol"] += amt
            acct_counterparties[u][w_idx].add(v)
            acct_out_counts[u] += 1
            acct_first_ts[u] = ts if u not in acct_first_ts or ts < acct_first_ts[u] else acct_first_ts[u]
            acct_last_ts[u] = ts if u not in acct_last_ts or ts > acct_last_ts[u] else acct_last_ts[u]
        if v in acct_windows:
            acct_windows[v][w_idx]["tx"] += 1
            acct_windows[v][w_idx]["vol"] += amt
            acct_counterparties[v][w_idx].add(u)
            acct_in_counts[v] += 1
            acct_first_ts[v] = ts if v not in acct_first_ts or ts < acct_first_ts[v] else acct_first_ts[v]
            acct_last_ts[v] = ts if v not in acct_last_ts or ts > acct_last_ts[v] else acct_last_ts[v]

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
        in_c = acct_in_counts[acct]
        out_c = acct_out_counts[acct]

        first_tx = acct_first_ts.get(acct, min_ts)
        last_tx = acct_last_ts.get(acct, min_ts)
        days_inactive = round(max(0.0, (effective_end - last_tx).total_seconds() / 86400.0), 1)
        last_tx_str = last_tx.strftime("%Y-%m-%d %H:%M")

        row_feat = feat_lookup.loc[acct]
        rapid_ratio = float(row_feat.get("rapid_passthrough_ratio", 0.0))
        burst_score = float(row_feat.get("burstiness_score", 0.0))
        symmetry = float(row_feat.get("in_out_symmetry", 0.0))
        tx_in_c = int(row_feat.get("tx_in_count", in_c))
        tx_out_c = int(row_feat.get("tx_out_count", out_c))
        consol_r = float(row_feat.get("consolidation_ratio", 1.0))
        cyc_c = int(row_feat.get("cycle_count", 0))
        chain_c = int(row_feat.get("multihop_chain_count", 0))

        is_payroll_pattern = tx_in_c <= 2 and tx_out_c >= 6 and consol_r < 0.35 and cyc_c == 0 and chain_c == 0

        last_win_tx = tx_seq[-1]
        active_wins = sum(1 for x in tx_seq if x > 0)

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

        has_dormant_start = tx_seq[0] <= 1 and (vol_seq[0] < 1000.0)
        had_burst = (
            not is_payroll_pattern
            and peak_tx >= 4
            and (rapid_ratio >= 0.45 or symmetry >= 0.65 or burst_score >= 0.50)
        )
        # Abandonment requires BOTH zero recent window activity AND actual elapsed inactivity >= threshold
        dropped_off = (
            (not is_payroll_pattern)
            and last_win_tx == 0
            and peak_tx >= 4
            and peak_idx < num_windows - 1
            and days_inactive >= inactivity_threshold_days
        )

        if dropped_off and had_burst:
            current_stage = "ABANDONED"
            lifecycle_risk_boost = 14.0
            summary = (
                f"Account spiked to {peak_tx} tx in window {peak_idx + 1} "
                f"(pass-through {rapid_ratio:.0%}, burstiness {burst_score:.2f}) and has had "
                f"0 transactions for {days_inactive:.1f} days since {last_tx_str} "
                f"(inactivity threshold: {inactivity_threshold_days:.1f}d; {in_c} in / {out_c} out)."
            )
        elif had_burst and active_wins <= 2:
            current_stage = "BURST"
            lifecycle_risk_boost = 12.0
            summary = (
                f"Concentrated velocity burst of {peak_tx} tx within {active_wins}/{num_windows} active window(s) "
                f"(pass-through {rapid_ratio:.0%}, burstiness {burst_score:.2f}); "
                f"last active {last_tx_str} ({days_inactive:.1f}d ago; {in_c} in / {out_c} out)."
            )
        elif has_dormant_start and peak_tx >= 3 and peak_idx >= 1:
            current_stage = "ACTIVATED"
            lifecycle_risk_boost = 8.0
            summary = (
                f"Low early baseline ({tx_seq[0]} tx in window 1) surged to {peak_tx} tx in window {peak_idx + 1} "
                f"({in_c} in / {out_c} out); last active {last_tx_str} ({days_inactive:.1f}d ago)."
            )
        elif total_tx <= 2 and active_wins <= 1:
            current_stage = "DORMANT"
            lifecycle_risk_boost = 0.0
            summary = (
                f"Low transaction history ({total_tx} tx total: {in_c} in / {out_c} out; "
                f"last active {last_tx_str}, {days_inactive:.1f}d ago). Treated as benign unless an activation spike occurs."
            )
        else:
            current_stage = "STEADY"
            lifecycle_risk_boost = 0.0
            summary = (
                f"Consistent activity across {active_wins}/{num_windows} windows "
                f"({in_c} in / {out_c} out, window counts {tx_seq}); "
                f"last active {last_tx_str} ({days_inactive:.1f}d ago)."
            )

        results.append(
            {
                "account_id": acct,
                "lifecycle_stage": current_stage,
                "lifecycle_trace": " -> ".join(stage_trace),
                "window_tx_counts": str(tx_seq),
                "peak_window_volume": round(peak_vol, 2),
                "lifecycle_risk_boost": lifecycle_risk_boost,
                "lifecycle_summary": summary,
                "first_tx_date": first_tx.strftime("%Y-%m-%d %H:%M"),
                "last_tx_date": last_tx_str,
                "days_since_last_activity": days_inactive,
                "inactivity_threshold_days": inactivity_threshold_days,
                "lifecycle_in_count": in_c,
                "lifecycle_out_count": out_c,
            }
        )

    return pd.DataFrame(results)
