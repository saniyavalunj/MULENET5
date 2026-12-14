"""Chronological proportional taint analysis and suspicious flow propagation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

from utils.config import DEFAULT_CONFIG


@dataclass
class TaintAnalysisResult:
    """Structured output of time-ordered proportional taint propagation."""

    seed_accounts: List[str]
    account_taint_df: pd.DataFrame
    tainted_flows_df: pd.DataFrame
    total_seeded_taint: float
    total_tainted_flow_volume: float
    downstream_tainted_accounts: int


def run_taint_analysis(
    df: pd.DataFrame,
    seed_accounts: List[str],
    hop_haircut: float = DEFAULT_CONFIG.taint_hop_haircut,
) -> TaintAnalysisResult:
    """Propagate taint through time-ordered transactions without double-counting funds.

    Uses proportional commingled-fund accounting:
    - Each account maintains running `tainted_balance` and `clean_balance`.
    - When a designated seed account sends funds, any shortfall in its tainted balance
      is treated as newly originated suspicious source funds (`seed_injection`).
    - When a non-seed account sends funds `amt`, the outgoing tainted fraction equals
      its current `tainted_balance / (tainted_balance + clean_balance)`, attenuated by
      `hop_haircut` per hop. Outgoing funds are deducted proportionally from both
      balances so identical funds cannot be counted twice.
    """
    if df.empty or not seed_accounts:
        return TaintAnalysisResult(
            seed_accounts=list(seed_accounts),
            account_taint_df=pd.DataFrame(),
            tainted_flows_df=pd.DataFrame(),
            total_seeded_taint=0.0,
            total_tainted_flow_volume=0.0,
            downstream_tainted_accounts=0,
        )

    seed_set = set(seed_accounts)
    ordered = df.sort_values("transaction_timestamp").reset_index(drop=True)

    tainted_bal: Dict[str, float] = {}
    clean_bal: Dict[str, float] = {}
    total_tainted_in: Dict[str, float] = {}
    total_tainted_out: Dict[str, float] = {}
    total_in_obs: Dict[str, float] = {}
    total_out_obs: Dict[str, float] = {}
    hop_distance: Dict[str, Optional[int]] = {s: 0 for s in seed_set}
    first_taint_ts: Dict[str, pd.Timestamp] = {}

    flow_rows: List[Dict[str, object]] = []
    total_seeded = 0.0
    total_tainted_flow = 0.0

    for row in ordered.itertuples(index=False):
        u = str(row.sender_account)
        v = str(row.receiver_account)
        amt = float(row.transaction_amount)
        ts = pd.Timestamp(row.transaction_timestamp)
        tx_id = str(row.transaction_id)

        total_out_obs[u] = total_out_obs.get(u, 0.0) + amt
        total_in_obs[v] = total_in_obs.get(v, 0.0) + amt

        u_taint = tainted_bal.get(u, 0.0)
        u_clean = clean_bal.get(u, 0.0)
        u_total = u_taint + u_clean

        if u in seed_set:
            # Seed accounts originate suspicious funds if their current tainted pool < amt
            if u_taint < amt:
                injected = amt - u_taint
                u_taint += injected
                total_seeded += injected
            taint_ratio = min(1.0, u_taint / max(u_taint + u_clean, amt))
            tainted_amt = min(amt, amt * taint_ratio)
            clean_amt = amt - tainted_amt
            u_taint = max(0.0, u_taint - tainted_amt)
            u_clean = max(0.0, u_clean - clean_amt)
            tainted_bal[u] = u_taint
            clean_bal[u] = u_clean
            edge_taint_pct = (tainted_amt / amt * 100.0) if amt > 0 else 0.0
            first_taint_ts.setdefault(u, ts)
        else:
            if u_total > 1e-9 and u_taint > 1e-9:
                taint_ratio = min(1.0, u_taint / u_total)
                # Deduct proportional share from sender's pool
                deduct_taint = min(u_taint, amt * taint_ratio)
                deduct_clean = min(u_clean, amt - deduct_taint)
                tainted_bal[u] = max(0.0, u_taint - deduct_taint)
                clean_bal[u] = max(0.0, u_clean - deduct_clean)
                # Apply analytical hop haircut to propagated taint
                tainted_amt = deduct_taint * float(hop_haircut)
                clean_amt = amt - tainted_amt
                edge_taint_pct = (tainted_amt / amt * 100.0) if amt > 0 else 0.0
            else:
                tainted_amt = 0.0
                clean_amt = amt
                edge_taint_pct = 0.0

        # Credit receiver
        tainted_bal[v] = tainted_bal.get(v, 0.0) + tainted_amt
        clean_bal[v] = clean_bal.get(v, 0.0) + clean_amt

        if tainted_amt > 1.0:
            total_tainted_out[u] = total_tainted_out.get(u, 0.0) + tainted_amt
            total_tainted_in[v] = total_tainted_in.get(v, 0.0) + tainted_amt
            total_tainted_flow += tainted_amt
            first_taint_ts.setdefault(v, ts)
            u_hop = hop_distance.get(u)
            if u_hop is not None:
                prev_v_hop = hop_distance.get(v)
                cand_hop = u_hop + 1
                if prev_v_hop is None or cand_hop < prev_v_hop:
                    hop_distance[v] = cand_hop

            flow_rows.append(
                {
                    "transaction_id": tx_id,
                    "sender_account": u,
                    "receiver_account": v,
                    "transaction_amount": round(amt, 2),
                    "tainted_amount": round(tainted_amt, 2),
                    "edge_taint_pct": round(edge_taint_pct, 1),
                    "timestamp": ts,
                    "hop_from_seed": hop_distance.get(v, 1),
                }
            )

    all_accounts = sorted(set(total_in_obs.keys()) | set(total_out_obs.keys()))
    acct_rows = []
    for acct in all_accounts:
        t_in = total_tainted_in.get(acct, 0.0)
        t_out = total_tainted_out.get(acct, 0.0)
        in_obs = total_in_obs.get(acct, 0.0)
        out_obs = total_out_obs.get(acct, 0.0)

        if acct in seed_set:
            taint_pct = 100.0
            role = "Seed Source"
        elif in_obs > 0:
            taint_pct = min(100.0, (t_in / in_obs) * 100.0)
            role = "Downstream Recipient" if t_in > 1.0 else "Clean"
        else:
            taint_pct = 0.0
            role = "Clean"

        acct_rows.append(
            {
                "account_id": acct,
                "is_seed": acct in seed_set,
                "taint_role": role,
                "taint_percentage": round(taint_pct, 1),
                "tainted_in_amount": round(t_in, 2),
                "tainted_out_amount": round(t_out, 2),
                "retained_tainted_balance": round(tainted_bal.get(acct, 0.0), 2),
                "hop_distance": hop_distance.get(acct) if acct in hop_distance else -1,
                "first_tainted_at": first_taint_ts.get(acct),
            }
        )

    acct_taint_df = pd.DataFrame(acct_rows).sort_values(
        ["taint_percentage", "tainted_in_amount"], ascending=False
    ).reset_index(drop=True)
    flows_df = pd.DataFrame(flow_rows)
    downstream_cnt = int(
        ((acct_taint_df["taint_percentage"] > 5.0) & (~acct_taint_df["is_seed"])).sum()
    )

    return TaintAnalysisResult(
        seed_accounts=list(seed_accounts),
        account_taint_df=acct_taint_df,
        tainted_flows_df=flows_df,
        total_seeded_taint=round(total_seeded, 2),
        total_tainted_flow_volume=round(total_tainted_flow, 2),
        downstream_tainted_accounts=downstream_cnt,
    )
