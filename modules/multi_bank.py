"""Simulated Multi-Bank Intelligence comparing siloed vs collaborative network detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import pandas as pd

from modules.anomaly_detection import compute_rule_based_signals, run_isolation_forest
from modules.community_detection import detect_communities
from modules.cycle_detection import detect_circular_transactions
from modules.feature_engineering import extract_account_features
from modules.graph_analysis import detect_multihop_chains
from modules.graph_builder import build_transaction_graph
from modules.lifecycle_tracking import track_mule_lifecycles
from modules.risk_scoring import compute_network_risk_scores


BANKS = ("Bank A", "Bank B", "Bank C")


@dataclass
class BankSiloResult:
    """Detection results when a single bank observes only its own transaction slice."""

    bank_name: str
    visible_tx_count: int
    visible_accounts: int
    cycles_detected: int
    chains_detected: int
    flagged_accounts: List[str]


@dataclass
class MultiBankComparison:
    """Comparison between isolated bank detection and simulated collaborative intelligence."""

    silo_results: List[BankSiloResult]
    union_silo_flagged: List[str]
    federated_flagged: List[str]
    newly_discovered_accounts: List[str]
    silo_cycles_total: int
    federated_cycles_total: int
    silo_chains_total: int
    federated_chains_total: int
    cross_bank_tx_count: int
    recall_comparison: Dict[str, float] = field(default_factory=dict)
    disclaimer: str = (
        "Simulated multi-bank environment for analytical comparison only; "
        "no cryptographic MPC or federated learning protocol is active."
    )


def _assign_deterministic_banks(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure originating_bank and receiving_bank are populated across Bank A/B/C."""
    work = df.copy()
    need_assign = (
        work["originating_bank"].isin(["UNSPECIFIED", "", "nan"])
        | work["receiving_bank"].isin(["UNSPECIFIED", "", "nan"])
    )
    if need_assign.any():
        def _acct_bank(acct: str) -> str:
            h = sum(ord(ch) for ch in str(acct))
            return BANKS[h % 3]

        work.loc[need_assign, "originating_bank"] = work.loc[need_assign, "sender_account"].map(_acct_bank)
        work.loc[need_assign, "receiving_bank"] = work.loc[need_assign, "receiver_account"].map(_acct_bank)
    work["is_cross_bank"] = work["originating_bank"] != work["receiving_bank"]
    return work


def _run_mini_pipeline(sub_df: pd.DataFrame, risk_threshold: float) -> tuple[Set[str], int, int]:
    if sub_df.empty or len(sub_df) < 3:
        return set(), 0, 0
    G = build_transaction_graph(sub_df)
    cycles, cyc_cnts = detect_circular_transactions(G)
    chains, ch_cnts = detect_multihop_chains(G)
    comms, acct_to_comm = detect_communities(G)
    feats = extract_account_features(sub_df, G, cyc_cnts, ch_cnts, comms, acct_to_comm)
    feats = compute_rule_based_signals(feats)
    feats, _ = run_isolation_forest(feats)
    life = track_mule_lifecycles(sub_df, feats)
    scored, _ = compute_network_risk_scores(G, feats, life, comms)
    flagged = set(scored[scored["risk_score"] >= risk_threshold]["account_id"].tolist())
    return flagged, len(cycles), len(chains)


def run_multi_bank_simulation(
    df: pd.DataFrame,
    federated_scored_df: pd.DataFrame,
    federated_cycles_count: int,
    federated_chains_count: int,
    risk_threshold: float = 55.0,
    ground_truth_df: pd.DataFrame | None = None,
) -> MultiBankComparison:
    """Compare Scenario 1 (each bank sees only its edges) vs Scenario 2 (combined graph)."""
    if df.empty:
        return MultiBankComparison(
            silo_results=[],
            union_silo_flagged=[],
            federated_flagged=[],
            newly_discovered_accounts=[],
            silo_cycles_total=0,
            federated_cycles_total=0,
            silo_chains_total=0,
            federated_chains_total=0,
            cross_bank_tx_count=0,
        )

    bank_df = _assign_deterministic_banks(df)
    silo_results: List[BankSiloResult] = []
    union_silo_flagged: Set[str] = set()
    silo_cyc_sum = 0
    silo_ch_sum = 0

    for bank in BANKS:
        # Scenario 1: Bank only sees transactions where it is originator or receiver
        slice_df = bank_df[
            (bank_df["originating_bank"] == bank) | (bank_df["receiving_bank"] == bank)
        ].copy()
        flagged, cyc_n, ch_n = _run_mini_pipeline(slice_df, risk_threshold=risk_threshold)
        vis_accts = (
            len(set(slice_df["sender_account"]) | set(slice_df["receiver_account"]))
            if not slice_df.empty
            else 0
        )
        silo_results.append(
            BankSiloResult(
                bank_name=bank,
                visible_tx_count=int(len(slice_df)),
                visible_accounts=vis_accts,
                cycles_detected=cyc_n,
                chains_detected=ch_n,
                flagged_accounts=sorted(flagged),
            )
        )
        union_silo_flagged |= flagged
        silo_cyc_sum += cyc_n
        silo_ch_sum += ch_n

    fed_flagged = set(
        federated_scored_df[federated_scored_df["risk_score"] >= risk_threshold]["account_id"].tolist()
    )
    newly_discovered = sorted(fed_flagged - union_silo_flagged)
    cross_bank_tx_cnt = int(bank_df["is_cross_bank"].sum())

    recall_comp: Dict[str, float] = {}
    if ground_truth_df is not None and not ground_truth_df.empty and "is_mule_ground_truth" in ground_truth_df.columns:
        true_mules = set(
            ground_truth_df[ground_truth_df["is_mule_ground_truth"] == 1]["account_id"].tolist()
        )
        if true_mules:
            for sr in silo_results:
                hits = len(set(sr.flagged_accounts) & true_mules)
                recall_comp[f"{sr.bank_name} Solo Recall"] = round(hits / len(true_mules), 4)
            recall_comp["Union of Siloed Banks Recall"] = round(
                len(union_silo_flagged & true_mules) / len(true_mules), 4
            )
            recall_comp["Combined Multi-Bank Recall"] = round(
                len(fed_flagged & true_mules) / len(true_mules), 4
            )

    return MultiBankComparison(
        silo_results=silo_results,
        union_silo_flagged=sorted(union_silo_flagged),
        federated_flagged=sorted(fed_flagged),
        newly_discovered_accounts=newly_discovered,
        silo_cycles_total=silo_cyc_sum,
        federated_cycles_total=federated_cycles_count,
        silo_chains_total=silo_ch_sum,
        federated_chains_total=federated_chains_count,
        cross_bank_tx_count=cross_bank_tx_cnt,
        recall_comparison=recall_comp,
    )
