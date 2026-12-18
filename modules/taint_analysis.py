"""Chronological proportional taint analysis supporting mixed legitimate & suspicious funds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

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
    methodology_note: str = (
        "Chronological proportional commingled-fund accounting: each account maintains "
        "legitimate (clean) and tainted balances. Outgoing transfers draw proportionally "
        "from available clean and tainted pools without exceeding available funds or "
        "double-counting principal."
    )


def run_taint_analysis(
    df: pd.DataFrame,
    seed_accounts: List[str],
    hop_haircut: float = DEFAULT_CONFIG.taint_hop_haircut,
    opening_clean_balances: Optional[Dict[str, float]] = None,
    enforce_available_balance: bool = False,
) -> TaintAnalysisResult:
    """Propagate taint through time-ordered transactions with mixed-fund balance accounting.

    Fund-allocation methodology:
    1. Every account starts with its explicit `opening_clean_balances[acct]` (default 0.0).
    2. For a **non-seed** account `u` sending `amt`:
       - If `enforce_available_balance=True`, transferable amount is capped at `u_taint + u_clean`.
       - Otherwise (`enforce_available_balance=False`, appropriate for partial time-window CSVs
         without full opening balances), any shortfall `amt - (u_taint + u_clean)` is treated as
         pre-window legitimate balance added to `u`'s clean opening pool so `u` never transfers
         unbacked funds or falsely becomes 100% tainted.
       - Outgoing tainted share = `u_taint / (u_taint + u_clean)`.
       - Outgoing tainted and clean portions are deducted from `u`'s pools, and `hop_haircut`
         attenuates propagated taint on downstream receipt.
    3. For a **seed** account `s` sending `amt`:
       - If `s` already has `clean_bal[s] > 0` (mixed legitimate inflows) and insufficient `u_taint`,
         only the unbacked outflow shortfall (or if `u_total == 0`, the full `amt`) is originated as
         suspicious seed principal, keeping commingled legitimate inflows distinct!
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
    clean_bal: Dict[str, float] = {
        str(k): max(0.0, float(v))
        for k, v in (opening_clean_balances or {}).items()
    }
    inferred_opening_clean: Dict[str, float] = dict(clean_bal)
    total_tainted_in: Dict[str, float] = {}
    total_clean_in: Dict[str, float] = {}
    total_tainted_out: Dict[str, float] = {}
    total_seeded_by_acct: Dict[str, float] = {}
    total_in_obs: Dict[str, float] = {}
    total_out_obs: Dict[str, float] = {}
    overdraft_shortfall: Dict[str, float] = {}
    hop_distance: Dict[str, Optional[int]] = {s: 0 for s in seed_set}
    first_taint_ts: Dict[str, pd.Timestamp] = {}

    flow_rows: List[Dict[str, object]] = []
    total_seeded = 0.0
    total_tainted_flow = 0.0

    for row in ordered.itertuples(index=False):
        u = str(row.sender_account)
        v = str(row.receiver_account)
        requested_amt = float(row.transaction_amount)
        ts = pd.Timestamp(row.transaction_timestamp)
        tx_id = str(row.transaction_id)

        u_taint = tainted_bal.get(u, 0.0)
        u_clean = clean_bal.get(u, 0.0)
        u_total = u_taint + u_clean

        if u in seed_set:
            # Seed accounts originate suspicious principal when their current pool < requested_amt
            if u_total < requested_amt:
                injected = requested_amt - u_total
                u_taint += injected
                total_seeded += injected
                total_seeded_by_acct[u] = total_seeded_by_acct.get(u, 0.0) + injected
                u_total = u_taint + u_clean
            amt = requested_amt
            taint_ratio = min(1.0, u_taint / u_total) if u_total > 1e-9 else 0.0
            tainted_amt = min(u_taint, amt * taint_ratio)
            clean_amt = amt - tainted_amt
            tainted_bal[u] = max(0.0, u_taint - tainted_amt)
            clean_bal[u] = max(0.0, u_clean - clean_amt)
            edge_taint_pct = (tainted_amt / amt * 100.0) if amt > 0 else 0.0
            if tainted_amt > 1e-9:
                first_taint_ts.setdefault(u, ts)
        else:
            if u_total < requested_amt:
                shortfall = requested_amt - u_total
                if enforce_available_balance:
                    # Cannot transfer more than available funds
                    amt = max(0.0, u_total)
                    overdraft_shortfall[u] = overdraft_shortfall.get(u, 0.0) + shortfall
                else:
                    # Account held pre-window legitimate opening balance covering the shortfall
                    u_clean += shortfall
                    inferred_opening_clean[u] = inferred_opening_clean.get(u, 0.0) + shortfall
                    u_total = u_taint + u_clean
                    amt = requested_amt
            else:
                amt = requested_amt

            if amt > 1e-9 and u_total > 1e-9 and u_taint > 1e-9:
                taint_ratio = min(1.0, u_taint / u_total)
                deduct_taint = min(u_taint, amt * taint_ratio)
                deduct_clean = min(u_clean, amt - deduct_taint)
                tainted_bal[u] = max(0.0, u_taint - deduct_taint)
                clean_bal[u] = max(0.0, u_clean - deduct_clean)
                # Apply analytical hop attenuation to downstream propagated taint
                tainted_amt = deduct_taint * float(hop_haircut)
                clean_amt = amt - tainted_amt
                edge_taint_pct = (tainted_amt / amt * 100.0) if amt > 0 else 0.0
            else:
                deduct_clean = min(u_clean, amt)
                clean_bal[u] = max(0.0, u_clean - deduct_clean)
                tainted_amt = 0.0
                clean_amt = amt
                edge_taint_pct = 0.0

        total_out_obs[u] = total_out_obs.get(u, 0.0) + amt
        total_in_obs[v] = total_in_obs.get(v, 0.0) + amt

        # Credit receiver's clean and tainted pools
        tainted_bal[v] = tainted_bal.get(v, 0.0) + tainted_amt
        clean_bal[v] = clean_bal.get(v, 0.0) + clean_amt
        total_clean_in[v] = total_clean_in.get(v, 0.0) + clean_amt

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
                    "clean_amount": round(clean_amt, 2),
                    "edge_taint_pct": round(edge_taint_pct, 1),
                    "timestamp": ts,
                    "hop_from_seed": hop_distance.get(v, 1),
                }
            )

    all_accounts = sorted(set(total_in_obs.keys()) | set(total_out_obs.keys()) | set(inferred_opening_clean.keys()))
    acct_rows = []
    for acct in all_accounts:
        t_in = total_tainted_in.get(acct, 0.0)
        t_out = total_tainted_out.get(acct, 0.0)
        in_obs = total_in_obs.get(acct, 0.0)
        open_clean = inferred_opening_clean.get(acct, 0.0)
        seeded_here = total_seeded_by_acct.get(acct, 0.0)
        cur_taint_bal = tainted_bal.get(acct, 0.0)
        cur_clean_bal = clean_bal.get(acct, 0.0)
        cur_total_bal = cur_taint_bal + cur_clean_bal

        # Actual mixed taint proportion across all observed + opening/seeded funds entering the account
        denom_funds = open_clean + in_obs + seeded_here
        if denom_funds > 1e-9:
            taint_pct = min(100.0, ((t_in + seeded_here) / denom_funds) * 100.0)
        else:
            taint_pct = 0.0

        bal_taint_pct = (cur_taint_bal / cur_total_bal * 100.0) if cur_total_bal > 1e-9 else 0.0

        if acct in seed_set:
            role = "Seed Source" if taint_pct >= 90.0 else "Mixed Seed Source"
        elif t_in > 1.0:
            role = "Downstream Recipient" if taint_pct >= 80.0 else "Mixed Funds Recipient"
        else:
            role = "Clean"

        acct_rows.append(
            {
                "account_id": acct,
                "is_seed": acct in seed_set,
                "taint_role": role,
                "taint_percentage": round(taint_pct, 1),
                "current_balance_taint_pct": round(bal_taint_pct, 1),
                "opening_clean_balance": round(open_clean, 2),
                "legitimate_in_amount": round(total_clean_in.get(acct, 0.0), 2),
                "tainted_in_amount": round(t_in, 2),
                "tainted_out_amount": round(t_out, 2),
                "retained_tainted_balance": round(cur_taint_bal, 2),
                "retained_clean_balance": round(cur_clean_bal, 2),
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
