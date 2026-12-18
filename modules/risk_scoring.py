"""Multi-level network risk scoring, restrained propagation, and community explainability."""

from __future__ import annotations

from typing import Dict, List

import networkx as nx
import numpy as np
import pandas as pd

from modules.community_detection import CommunitySummary
from utils.config import DEFAULT_CONFIG
from utils.helpers import format_currency, normalize_series, risk_category_from_score, safe_divide


def compute_network_risk_scores(
    G: nx.MultiDiGraph,
    features_df: pd.DataFrame,
    lifecycle_df: pd.DataFrame,
    communities: List[CommunitySummary],
    taint_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, List[CommunitySummary]]:
    """Compute explainable account-level and community-level risk scores with guarded propagation."""
    if features_df.empty:
        return pd.DataFrame(), communities

    df = features_df.copy()
    if not lifecycle_df.empty:
        life_cols = [
            c
            for c in [
                "account_id",
                "lifecycle_stage",
                "lifecycle_trace",
                "lifecycle_risk_boost",
                "lifecycle_summary",
                "last_tx_date",
                "days_since_last_activity",
                "inactivity_threshold_days",
                "lifecycle_in_count",
                "lifecycle_out_count",
            ]
            if c in lifecycle_df.columns
        ]
        df = df.merge(lifecycle_df[life_cols], on="account_id", how="left")
    else:
        df["lifecycle_stage"] = "STEADY"
        df["lifecycle_trace"] = "STEADY"
        df["lifecycle_risk_boost"] = 0.0
        df["lifecycle_summary"] = ""
        df["last_tx_date"] = "N/A"
        df["days_since_last_activity"] = 0.0
        df["inactivity_threshold_days"] = 5.0
        df["lifecycle_in_count"] = df["tx_in_count"]
        df["lifecycle_out_count"] = df["tx_out_count"]

    if taint_df is not None and not taint_df.empty:
        t_cols = [
            c
            for c in [
                "account_id",
                "taint_percentage",
                "tainted_in_amount",
                "tainted_out_amount",
                "legitimate_in_amount",
                "opening_clean_balance",
                "taint_role",
            ]
            if c in taint_df.columns
        ]
        df = df.merge(taint_df[t_cols], on="account_id", how="left")
        df["taint_percentage"] = df["taint_percentage"].fillna(0.0)
        df["tainted_in_amount"] = df["tainted_in_amount"].fillna(0.0)
        df["tainted_out_amount"] = df["tainted_out_amount"].fillna(0.0)
        if "legitimate_in_amount" in df.columns:
            df["legitimate_in_amount"] = df["legitimate_in_amount"].fillna(0.0)
        if "opening_clean_balance" in df.columns:
            df["opening_clean_balance"] = df["opening_clean_balance"].fillna(0.0)
        if "taint_role" in df.columns:
            df["taint_role"] = df["taint_role"].fillna("Clean")
    else:
        df["taint_percentage"] = 0.0
        df["tainted_in_amount"] = 0.0
        df["tainted_out_amount"] = 0.0
        df["legitimate_in_amount"] = 0.0
        df["opening_clean_balance"] = 0.0
        df["taint_role"] = "Clean"

    w = DEFAULT_CONFIG.risk_weights
    norm_bet = normalize_series(df["betweenness_centrality"]) * 100.0
    norm_cyc = (df["cycle_count"].clip(upper=3) / 3.0) * 100.0
    norm_chain = (df["multihop_chain_count"].clip(upper=4) / 4.0) * 100.0
    norm_burst = (df["burstiness_score"].clip(0.0, 1.0)) * 100.0

    # Base risk score (Direct Behavioral & Structural Evidence)
    base_risk = (
        w["rule_score"] * df["rule_score"]
        + w["ml_anomaly"] * df["ml_anomaly_score"]
        + w["graph_centrality"] * norm_bet
        + w["cycle_involvement"] * norm_cyc
        + w["multihop_layering"] * norm_chain
        + w["temporal_burst"] * norm_burst
        + df["lifecycle_risk_boost"]
    )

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
    steady_benign = (
        (df["rule_score"] == 0.0)
        & (df["cycle_count"] == 0)
        & (df["multihop_chain_count"] == 0)
        & (df["lifecycle_stage"] == "STEADY")
    )
    base_risk = np.where(steady_benign, np.minimum(base_risk, 32.0), base_risk)
    df["base_risk_score"] = np.round(base_risk, 2)

    # Guarded, single-hop neighbor propagation:
    # - Uses ONLY direct `base_risk_score` (never cascaded propagated scores!) to prevent runaway cascades.
    # - Considers account's own behavioral risk, number of distinct suspicious counterparties,
    #   and transaction volume share.
    # - Never allows propagation alone to push a zero-rule clean account into High/Medium suspicion.
    base_map: Dict[str, float] = dict(zip(df["account_id"], df["base_risk_score"]))
    prop_adjustments: List[float] = []
    suspicious_neighbors_list: List[List[str]] = []

    for row in df.itertuples(index=False):
        acct = row.account_id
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
        n_susp = len(susp_nbrs)
        has_own_suspicion = (
            row.rule_score >= 15.0
            or row.cycle_count >= 1
            or row.multihop_chain_count >= 1
            or row.rapid_passthrough_ratio >= 0.50
        )

        if n_susp == 0:
            prop_delta = 0.0
            taint_boost = 0.0
        elif not has_own_suspicion:
            # Legitimate / clean account connected to suspicious node(s):
            # minor exposure note only; cannot escalate clean account into Medium/High (>=35).
            multi_factor = min(1.0, n_susp / 3.0)
            raw_prop = max(0.0, (avg_nbr_risk - row.base_risk_score) * 0.05 * multi_factor)
            taint_boost = min(2.0, float(row.taint_percentage) * 0.02) if row.taint_percentage >= 25.0 else 0.0
            max_allowed = max(0.0, 33.5 - float(row.base_risk_score))
            prop_delta = min(4.0, max_allowed, raw_prop + taint_boost)
            taint_boost = 0.0
        else:
            # Account has corroborating behavioral evidence + multiple/strong suspicious links
            multi_factor = min(1.0, 0.5 + 0.25 * (n_susp - 1))
            raw_prop = max(0.0, (avg_nbr_risk - row.base_risk_score) * 0.20 * multi_factor)
            prop_delta = min(10.0, raw_prop)
            taint_boost = min(6.0, float(row.taint_percentage) * 0.06) if float(row.taint_percentage) >= 15.0 else 0.0

        prop_adjustments.append(round(prop_delta + taint_boost, 2))
        suspicious_neighbors_list.append(sorted(susp_nbrs))

    df["network_propagation_delta"] = prop_adjustments
    df["risk_score"] = (df["base_risk_score"] + df["network_propagation_delta"]).clip(0.0, 100.0).round(2)
    df["risk_category"] = df["risk_score"].apply(risk_category_from_score)
    df["connected_suspicious_accounts"] = suspicious_neighbors_list

    explanations: List[str] = []
    for row in df.itertuples(index=False):
        parts: List[str] = list(row.rule_reasons) if isinstance(row.rule_reasons, list) else []
        if row.ml_is_outlier:
            top_feat = row.ml_top_drivers[0]["label"] if row.ml_top_drivers else "Behavioral Features"
            parts.append(f"ML anomaly outlier (score {row.ml_anomaly_score:.1f}; primary driver: {top_feat})")
        if row.lifecycle_stage in ("BURST", "ABANDONED"):
            parts.append(f"Lifecycle stage {row.lifecycle_stage}: {row.lifecycle_summary}")
        if row.taint_percentage >= 20.0:
            parts.append(f"Estimated {row.taint_percentage:.1f}% tainted inflow exposure ({row.taint_role})")
        if row.network_propagation_delta >= 2.0 and row.connected_suspicious_accounts:
            parts.append(
                f"Direct evidence: {row.base_risk_score:.1f}; Network exposure from {len(row.connected_suspicious_accounts)} flagged peer(s): +{row.network_propagation_delta:.1f}"
            )
        if not parts:
            parts.append("No anomalous mule patterns detected; activity within normal baseline.")
        explanations.append(" | ".join(parts))

    df["risk_explanation"] = explanations

    # Community-level risk scoring with exact factor decomposition
    acct_row_map = df.set_index("account_id").to_dict(orient="index")
    acct_to_cid = {a: c.community_id for c in communities for a in c.accounts}

    # First pass: compute base community scores and pattern counts
    prelim_comm_scores: Dict[str, float] = {}
    comm_links: Dict[str, set] = {c.community_id: set() for c in communities}
    for u, v, _ in G.edges(data=True):
        cu = acct_to_cid.get(u)
        cv = acct_to_cid.get(v)
        if cu and cv and cu != cv:
            comm_links[cu].add(cv)
            comm_links[cv].add(cu)

    for c in communities:
        scores = sorted([float(acct_row_map.get(a, {}).get("risk_score", 0.0)) for a in c.accounts], reverse=True)
        top_k = scores[: max(1, min(3, len(scores)))]
        core_pts = 0.65 * float(np.mean(top_k)) if top_k else 0.0
        mean_pts = 0.35 * float(np.mean(scores)) if scores else 0.0
        xbank_pts = 5.0 if c.cross_bank_tx_count >= 2 else 0.0
        prelim_comm_scores[c.community_id] = min(100.0, core_pts + mean_pts + xbank_pts)

    updated_comms: List[CommunitySummary] = []
    for c in communities:
        scores = sorted([float(acct_row_map.get(a, {}).get("risk_score", 0.0)) for a in c.accounts], reverse=True)
        susp = [
            a
            for a in c.accounts
            if acct_row_map.get(a, {}).get("risk_category") in ("Medium", "High", "Critical")
            and float(acct_row_map.get(a, {}).get("risk_score", 0.0)) >= 45.0
        ]
        top_k = scores[: max(1, min(3, len(scores)))]
        core_pts = round(0.65 * float(np.mean(top_k)), 2) if top_k else 0.0
        mean_pts = round(0.35 * float(np.mean(scores)), 2) if scores else 0.0
        xbank_pts = 5.0 if c.cross_bank_tx_count >= 2 else 0.0

        conn_susp_comms = sorted(
            [nbr_cid for nbr_cid in comm_links.get(c.community_id, set()) if prelim_comm_scores.get(nbr_cid, 0.0) >= 50.0]
        )

        # Pattern counts inside this community from actual account features
        cyc_hits = int(sum(int(acct_row_map.get(a, {}).get("cycle_count", 0)) for a in c.accounts))
        chain_hits = int(sum(int(acct_row_map.get(a, {}).get("multihop_chain_count", 0)) for a in c.accounts))
        rapid_cnt = int(
            sum(1 for a in c.accounts if float(acct_row_map.get(a, {}).get("rapid_passthrough_ratio", 0.0)) >= 0.50)
        )

        raw_total = core_pts + mean_pts + xbank_pts
        c.risk_score = round(min(100.0, raw_total), 2)
        c.risk_category = risk_category_from_score(c.risk_score)
        c.suspicious_accounts = susp
        c.cycle_hits = cyc_hits
        c.chain_hits = chain_hits
        c.rapid_passthrough_count = rapid_cnt
        c.connected_suspicious_communities = conn_susp_comms
        c.risk_breakdown = {
            "Top-3 Member Risk Concentration (65% weight)": core_pts,
            "All-Member Mean Risk Baseline (35% weight)": mean_pts,
            "Cross-Bank Activity Bonus (>=2 cross-bank tx)": xbank_pts,
            "Final Community Risk Score (capped at 100)": c.risk_score,
        }

        flagged_pct = (len(susp) / max(c.size, 1)) * 100.0
        pat_bits = []
        if cyc_hits > 0:
            pat_bits.append(f"{cyc_hits} cycle hit(s)")
        if chain_hits > 0:
            pat_bits.append(f"{chain_hits} multi-hop chain hit(s)")
        if rapid_cnt > 0:
            pat_bits.append(f"{rapid_cnt} rapid pass-through account(s)")
        pat_str = ", ".join(pat_bits) if pat_bits else "no cycle/layering patterns"
        ext_str = (
            f"Linked to suspicious communities: {', '.join(conn_susp_comms)}."
            if conn_susp_comms
            else "No links to other high-risk communities."
        )

        c.risk_explanation = (
            f"{len(susp)}/{c.size} accounts flagged ({flagged_pct:.0f}%). "
            f"Top-3 core contributes +{core_pts:.2f}, full-community mean contributes +{mean_pts:.2f}, "
            f"cross-bank bonus contributes +{xbank_pts:.2f} ({c.cross_bank_tx_count} cross-bank tx). "
            f"Internal activity: {c.internal_tx_count} tx totaling {format_currency(c.internal_volume)} "
            f"(density {c.internal_density:.3f}); patterns observed: {pat_str}. {ext_str}"
        )
        updated_comms.append(c)

    df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    return df, updated_comms
