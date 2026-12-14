"""Multi-level network risk scoring, neighbor propagation, and explainability."""

from __future__ import annotations

from typing import Dict, List

import networkx as nx
import numpy as np
import pandas as pd

from modules.community_detection import CommunitySummary
from utils.config import DEFAULT_CONFIG
from utils.helpers import normalize_series, risk_category_from_score, safe_divide


def compute_network_risk_scores(
    G: nx.MultiDiGraph,
    features_df: pd.DataFrame,
    lifecycle_df: pd.DataFrame,
    communities: List[CommunitySummary],
    taint_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, List[CommunitySummary]]:
    """Compute explainable account-level and community-level risk scores with asymmetric propagation."""
    if features_df.empty:
        return pd.DataFrame(), communities

    df = features_df.copy()
    if not lifecycle_df.empty:
        df = df.merge(
            lifecycle_df[
                [
                    "account_id",
                    "lifecycle_stage",
                    "lifecycle_trace",
                    "lifecycle_risk_boost",
                    "lifecycle_summary",
                ]
            ],
            on="account_id",
            how="left",
        )
    else:
        df["lifecycle_stage"] = "STEADY"
        df["lifecycle_trace"] = "STEADY"
        df["lifecycle_risk_boost"] = 0.0
        df["lifecycle_summary"] = ""

    if taint_df is not None and not taint_df.empty:
        df = df.merge(
            taint_df[["account_id", "taint_percentage", "tainted_in_amount", "tainted_out_amount"]],
            on="account_id",
            how="left",
        )
        df["taint_percentage"] = df["taint_percentage"].fillna(0.0)
        df["tainted_in_amount"] = df["tainted_in_amount"].fillna(0.0)
        df["tainted_out_amount"] = df["tainted_out_amount"].fillna(0.0)
    else:
        df["taint_percentage"] = 0.0
        df["tainted_in_amount"] = 0.0
        df["tainted_out_amount"] = 0.0

    # Normalized sub-scores on [0, 100]
    w = DEFAULT_CONFIG.risk_weights
    norm_bet = normalize_series(df["betweenness_centrality"]) * 100.0
    norm_cyc = (df["cycle_count"].clip(upper=3) / 3.0) * 100.0
    norm_chain = (df["multihop_chain_count"].clip(upper=4) / 4.0) * 100.0
    norm_burst = (df["burstiness_score"].clip(0.0, 1.0)) * 100.0

    # Base risk score before network neighbor propagation
    base_risk = (
        w["rule_score"] * df["rule_score"]
        + w["ml_anomaly"] * df["ml_anomaly_score"]
        + w["graph_centrality"] * norm_bet
        + w["cycle_involvement"] * norm_cyc
        + w["multihop_layering"] * norm_chain
        + w["temporal_burst"] * norm_burst
        + df["lifecycle_risk_boost"]
    )

    # Strong pattern override floor: accounts directly participating in rapid cycles,
    # multi-hop layering, or acute smurfing pass-throughs retain clear investigative priority.
    pattern_floor = np.where(
        (df["cycle_count"] >= 1) & ((df["rapid_passthrough_ratio"] >= 0.45) | (df["rule_score"] >= 35.0)),
        70.0,
        np.where(
            (df["multihop_chain_count"] >= 1) & (df["rule_score"] >= 30.0),
            62.0,
            np.where(
                df["rule_score"] >= 50.0,
                64.0,
                np.where(df["rule_score"] >= 38.0, 56.0, 0.0),
            ),
        ),
    )
    base_risk = np.maximum(base_risk, pattern_floor).clip(0.0, 100.0)
    # Dampen purely structural volume outliers that have zero rule hits and steady lifecycle
    steady_benign = (df["rule_score"] == 0.0) & (df["cycle_count"] == 0) & (df["multihop_chain_count"] == 0) & (df["lifecycle_stage"] == "STEADY")
    base_risk = np.where(steady_benign, np.minimum(base_risk, 32.0), base_risk)
    df["base_risk_score"] = np.round(base_risk, 2)

    # Directed, volume-weighted neighbor propagation (20% blend max, weighted by behavioral risk)
    base_map: Dict[str, float] = dict(zip(df["account_id"], df["base_risk_score"]))
    prop_adjustments: List[float] = []
    suspicious_neighbors_list: List[List[str]] = []

    for row in df.itertuples(index=False):
        acct = row.account_id
        total_vol = max(float(row.total_volume), 1.0)
        weighted_nbr_risk = 0.0
        weight_sum = 0.0
        susp_nbrs = set()

        for u, _, edata in G.in_edges(acct, data=True):
            amt = float(edata.get("amount", 0.0))
            nbr_score = base_map.get(u, 0.0)
            weighted_nbr_risk += amt * nbr_score
            weight_sum += amt
            if nbr_score >= 55.0:
                susp_nbrs.add(u)

        for _, v, edata in G.out_edges(acct, data=True):
            amt = float(edata.get("amount", 0.0))
            nbr_score = base_map.get(v, 0.0)
            weighted_nbr_risk += 0.8 * amt * nbr_score
            weight_sum += 0.8 * amt
            if nbr_score >= 55.0:
                susp_nbrs.add(v)

        avg_nbr_risk = safe_divide(weighted_nbr_risk, weight_sum, 0.0)
        # Only propagate risk upward if account itself is not a purely steady low-velocity entity,
        # and scale gently so innocent victims/employees aren't painted identically to mules.
        acct_susceptibility = 0.12 if row.lifecycle_stage == "STEADY" and row.rule_score < 15.0 else 0.25
        prop_delta = max(0.0, (avg_nbr_risk - row.base_risk_score) * acct_susceptibility)
        taint_boost = min(8.0, float(row.taint_percentage) * 0.08) if row.rule_score >= 15.0 else min(3.0, float(row.taint_percentage) * 0.03)
        prop_adjustments.append(round(prop_delta + taint_boost, 2))
        suspicious_neighbors_list.append(sorted(susp_nbrs))

    df["network_propagation_delta"] = prop_adjustments
    df["risk_score"] = (df["base_risk_score"] + df["network_propagation_delta"]).clip(0.0, 100.0).round(2)
    df["risk_category"] = df["risk_score"].apply(risk_category_from_score)
    df["connected_suspicious_accounts"] = suspicious_neighbors_list

    # Build human-readable combined explanation for every account
    explanations: List[str] = []
    for row in df.itertuples(index=False):
        parts: List[str] = list(row.rule_reasons) if isinstance(row.rule_reasons, list) else []
        if row.ml_is_outlier:
            top_feat = row.ml_top_drivers[0]["label"] if row.ml_top_drivers else "Behavioral Features"
            parts.append(f"ML anomaly outlier (score {row.ml_anomaly_score:.1f}; primary driver: {top_feat})")
        if row.lifecycle_stage in ("BURST", "ABANDONED"):
            parts.append(f"Lifecycle stage {row.lifecycle_stage}: {row.lifecycle_summary}")
        if row.taint_percentage >= 20.0:
            parts.append(f"Estimated {row.taint_percentage:.1f}% tainted inflow exposure")
        if row.network_propagation_delta >= 3.0 and row.connected_suspicious_accounts:
            parts.append(
                f"Connected to {len(row.connected_suspicious_accounts)} flagged account(s) (+{row.network_propagation_delta:.1f} network propagation)"
            )
        if not parts:
            parts.append("No anomalous mule patterns detected; activity within normal baseline.")
        explanations.append(" | ".join(parts))

    df["risk_explanation"] = explanations

    # Update community-level risk scores
    acct_risk_map = dict(zip(df["account_id"], df["risk_score"]))
    acct_cat_map = dict(zip(df["account_id"], df["risk_category"]))

    updated_comms: List[CommunitySummary] = []
    for c in communities:
        scores = sorted([acct_risk_map.get(a, 0.0) for a in c.accounts], reverse=True)
        susp = [a for a in c.accounts if acct_cat_map.get(a) in ("Medium", "High", "Critical") and acct_risk_map.get(a, 0.0) >= 45.0]
        top_k = scores[: max(1, min(3, len(scores)))]
        comm_score = (0.65 * float(np.mean(top_k)) + 0.35 * float(np.mean(scores))) if scores else 0.0
        if c.cross_bank_tx_count >= 2:
            comm_score = min(100.0, comm_score + 5.0)
        c.risk_score = round(comm_score, 2)
        c.risk_category = risk_category_from_score(c.risk_score)
        c.suspicious_accounts = susp
        updated_comms.append(c)

    df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    return df, updated_comms
