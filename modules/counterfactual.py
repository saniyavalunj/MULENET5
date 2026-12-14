"""Controlled counterfactual explanation probe for suspicious accounts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from modules.anomaly_detection import compute_rule_based_signals
from utils.config import DEFAULT_CONFIG
from utils.helpers import normalize_series, risk_category_from_score


@dataclass
class CounterfactualScenario:
    """Result of perturbing behavioral/graph features for a single account."""

    scenario_name: str
    description: str
    original_risk_score: float
    counterfactual_risk_score: float
    score_delta: float
    original_category: str
    counterfactual_category: str
    original_ml_score: float
    counterfactual_ml_score: float


def run_counterfactual_analysis(
    account_id: str,
    scored_df: pd.DataFrame,
    ml_artifacts: Dict[str, object],
    custom_overrides: Dict[str, float] | None = None,
) -> List[CounterfactualScenario]:
    """Evaluate hypothetical feature changes against the Isolation Forest + Rule Engine.

    Disclaimer: Counterfactuals are hypothetical analytical probes; they do not prove
    that an account is legitimate in reality.
    """
    if scored_df.empty or account_id not in scored_df["account_id"].values:
        return []

    row_idx = scored_df.index[scored_df["account_id"] == account_id][0]
    orig_row = scored_df.loc[row_idx]
    orig_risk = float(orig_row["risk_score"])
    orig_cat = str(orig_row["risk_category"])
    orig_ml = float(orig_row["ml_anomaly_score"])

    iso = ml_artifacts.get("model")
    scaler = ml_artifacts.get("scaler")
    feat_cols = ml_artifacts.get("feature_columns", [])
    X_raw_all = ml_artifacts.get("X_raw")

    def _evaluate_perturbed_row(overrides: Dict[str, float]) -> tuple[float, float]:
        # Clone scored_df single row for rule engine re-scoring
        temp_df = scored_df.loc[[row_idx]].copy()
        for k, v in overrides.items():
            if k in temp_df.columns:
                temp_df.loc[row_idx, k] = v

        re_ruled = compute_rule_based_signals(temp_df)
        new_rule = float(re_ruled["rule_score"].iloc[0])

        # Re-evaluate ML Isolation Forest score against population decision range
        new_ml = orig_ml
        if iso is not None and scaler is not None and X_raw_all is not None and len(feat_cols) > 0:
            pop_scores = -iso.decision_function(scaler.transform(X_raw_all))
            s_min = float(np.min(pop_scores))
            s_max = float(np.max(pop_scores))

            vec = temp_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
            if "avg_holding_time_hours" in vec.columns:
                vec["avg_holding_time_hours"] = vec["avg_holding_time_hours"].clip(upper=96.0)
            raw_pt = float(-iso.decision_function(scaler.transform(vec))[0])
            if s_max - s_min > 1e-12:
                new_ml = float(np.clip((raw_pt - s_min) / (s_max - s_min), 0.0, 1.0) * 100.0)

        w = DEFAULT_CONFIG.risk_weights
        # Recompute normalized sub-components relative to population maxima
        max_bet = max(float(scored_df["betweenness_centrality"].max()), 1e-6)
        norm_bet = min(1.0, float(temp_df["betweenness_centrality"].iloc[0]) / max_bet) * 100.0
        norm_cyc = min(1.0, float(temp_df["cycle_count"].iloc[0]) / 3.0) * 100.0
        norm_chain = min(1.0, float(temp_df["multihop_chain_count"].iloc[0]) / 4.0) * 100.0
        norm_burst = min(1.0, float(temp_df["burstiness_score"].iloc[0])) * 100.0
        l_boost = 0.0 if overrides.get("burstiness_score", 1.0) <= 0.25 else float(orig_row.get("lifecycle_risk_boost", 0.0))

        new_base = (
            w["rule_score"] * new_rule
            + w["ml_anomaly"] * new_ml
            + w["graph_centrality"] * norm_bet
            + w["cycle_involvement"] * norm_cyc
            + w["multihop_layering"] * norm_chain
            + w["temporal_burst"] * norm_burst
            + l_boost
        )
        new_risk = float(np.clip(new_base + float(orig_row.get("network_propagation_delta", 0.0)) * 0.5, 0.0, 100.0))
        return round(new_risk, 2), round(new_ml, 2)

    presets = [
        (
            "Longer Holding Time (48h) & Low Pass-Through",
            "What if funds were held >= 48 hours and rapid pass-through dropped to 15%?",
            {"avg_holding_time_hours": 48.0, "rapid_passthrough_ratio": 0.15},
        ),
        (
            "No Circular Cycle Participation",
            "What if this account were not part of any circular transaction cycles?",
            {"cycle_count": 0},
        ),
        (
            "No Multi-Hop Layering Chains",
            "What if rapid multi-hop layering involvement dropped to zero?",
            {"multihop_chain_count": 0},
        ),
        (
            "Steady Cadence (Low Burstiness)",
            "What if transaction activity were evenly spaced (burstiness = 0.15) across days?",
            {"burstiness_score": 0.15},
        ),
    ]

    scenarios: List[CounterfactualScenario] = []
    for name, desc, overrides in presets:
        cf_risk, cf_ml = _evaluate_perturbed_row(overrides)
        scenarios.append(
            CounterfactualScenario(
                scenario_name=name,
                description=desc,
                original_risk_score=orig_risk,
                counterfactual_risk_score=cf_risk,
                score_delta=round(cf_risk - orig_risk, 2),
                original_category=orig_cat,
                counterfactual_category=risk_category_from_score(cf_risk),
                original_ml_score=orig_ml,
                counterfactual_ml_score=cf_ml,
            )
        )

    if custom_overrides:
        cf_risk, cf_ml = _evaluate_perturbed_row(custom_overrides)
        scenarios.insert(
            0,
            CounterfactualScenario(
                scenario_name="Custom Investigator Probe",
                description="Interactive investigator counterfactual parameter override.",
                original_risk_score=orig_risk,
                counterfactual_risk_score=cf_risk,
                score_delta=round(cf_risk - orig_risk, 2),
                original_category=orig_cat,
                counterfactual_category=risk_category_from_score(cf_risk),
                original_ml_score=orig_ml,
                counterfactual_ml_score=cf_ml,
            ),
        )

    return scenarios
