"""Rule-based detection, Isolation Forest anomaly detection, and SHAP explainability."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from utils.config import DEFAULT_CONFIG
from utils.helpers import normalize_series

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


# Above this many accounts, SHAP is computed only for the most anomalous accounts.
SHAP_MAX_ACCOUNTS = 1500

ML_FEATURE_COLUMNS: List[str] = [
    "total_in",
    "total_out",
    "tx_in_count",
    "tx_out_count",
    "avg_tx_amount",
    "tx_frequency_per_day",
    "avg_holding_time_hours",
    "unique_counterparties",
    "in_degree",
    "out_degree",
    "betweenness_centrality",
    "rapid_passthrough_ratio",
    "in_out_symmetry",
    "burstiness_score",
    "cycle_count",
    "multihop_chain_count",
    "cross_bank_ratio",
    "consolidation_ratio",
]

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "total_in": "Total Incoming Volume",
    "total_out": "Total Outgoing Volume",
    "tx_in_count": "Incoming Transaction Count",
    "tx_out_count": "Outgoing Transaction Count",
    "avg_tx_amount": "Average Transaction Amount",
    "tx_frequency_per_day": "Daily Transaction Frequency",
    "avg_holding_time_hours": "Avg Fund Holding Time (h)",
    "unique_counterparties": "Unique Counterparties",
    "in_degree": "In-Degree",
    "out_degree": "Out-Degree",
    "betweenness_centrality": "Betweenness Centrality",
    "rapid_passthrough_ratio": "Rapid Pass-Through Ratio",
    "in_out_symmetry": "Incoming/Outgoing Symmetry",
    "burstiness_score": "Transaction Burstiness",
    "cycle_count": "Circular Cycle Involvement",
    "multihop_chain_count": "Multi-Hop Layering Chains",
    "cross_bank_ratio": "Cross-Bank Transfer Ratio",
    "consolidation_ratio": "Small-In / Large-Out Ratio",
}


def compute_rule_based_signals(features_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate transparent, domain-grounded AML mule rules with per-account reason tags."""
    if features_df.empty:
        return pd.DataFrame()

    df = features_df.copy()
    rule_scores: List[float] = []
    rule_reasons: List[List[str]] = []

    for row in df.itertuples(index=False):
        score = 0.0
        reasons: List[str] = []
        is_steady_payroll_like = (
            row.tx_in_count <= 2
            and row.tx_out_count >= 6
            and row.consolidation_ratio < 0.35
            and row.cycle_count == 0
            and row.multihop_chain_count == 0
        )
        is_steady_merchant_like = (
            row.active_days >= 10
            and row.tx_in_count >= 10
            and row.tx_out_count <= max(5, int(row.active_days / 5))
            and row.cycle_count == 0
            and row.multihop_chain_count == 0
        )

        # Rule 1: Rapid pass-through + near-symmetric inflow/outflow (excluding steady 1-to-many payroll)
        if (
            not is_steady_payroll_like
            and not is_steady_merchant_like
            and row.rapid_passthrough_ratio >= 0.60
            and row.in_out_symmetry >= 0.65
            and row.total_tx_count >= 2
        ):
            pts = 32.0 if row.avg_holding_time_hours <= 4.0 else 22.0
            score += pts
            reasons.append(
                f"Rapid pass-through ({row.rapid_passthrough_ratio:.0%} forwarded within avg {row.avg_holding_time_hours:.1f}h)"
            )

        # Rule 2: Circular laundering participation
        if row.cycle_count >= 1:
            pts = min(38.0, 26.0 + 6.0 * (row.cycle_count - 1))
            score += pts
            reasons.append(f"Participates in {row.cycle_count} chronological transaction cycle(s)")

        # Rule 3: Multi-hop layering intermediary or chain endpoint
        if row.multihop_chain_count >= 1:
            pts = min(30.0, 18.0 + 3.0 * min(row.multihop_chain_count - 1, 4))
            score += pts
            reasons.append(f"Appears in {row.multihop_chain_count} rapid multi-hop layering chain(s)")

        # Rule 4: Smurfing / consolidation (many small deposits -> fewer large outgoing transfers within short window)
        if (
            not is_steady_merchant_like
            and row.tx_in_count >= 4
            and row.consolidation_ratio >= 1.8
            and row.in_out_symmetry >= 0.65
        ):
            score += 26.0
            reasons.append(
                f"Smurfing consolidation ({row.tx_in_count} inflows consolidated at {row.consolidation_ratio:.1f}x ratio)"
            )

        # Rule 5: Sudden activity burst + high counterparty fan-in/out (guarded against steady merchants)
        if (
            not is_steady_payroll_like
            and not is_steady_merchant_like
            and row.burstiness_score >= 0.50
            and row.unique_counterparties >= 3
            and row.avg_holding_time_hours < 24.0
        ):
            score += 18.0
            reasons.append(
                f"Elevated transaction burstiness ({row.burstiness_score:.2f}) across {row.unique_counterparties} counterparties"
            )

        # Rule 6: Cross-bank bridge intermediary
        if (
            not is_steady_payroll_like
            and not is_steady_merchant_like
            and row.cross_bank_ratio >= 0.55
            and (row.betweenness_centrality >= 0.02 or row.multihop_chain_count >= 1)
            and row.rapid_passthrough_ratio >= 0.40
        ):
            score += 14.0
            reasons.append(
                f"Cross-bank bridge behavior ({row.cross_bank_ratio:.0%} cross-bank edges, betweenness {row.betweenness_centrality:.3f})"
            )

        # Benign false-positive dampener for steady long-horizon legitimate entities
        if is_steady_payroll_like or is_steady_merchant_like or (
            row.cycle_count == 0 and row.multihop_chain_count == 0 and row.avg_holding_time_hours >= 24.0 and row.rapid_passthrough_ratio < 0.25
        ):
            score = max(0.0, score - 15.0)

        rule_scores.append(min(100.0, round(score, 2)))
        rule_reasons.append(reasons)

    df["rule_score"] = rule_scores
    df["rule_reasons"] = rule_reasons
    return df


def run_isolation_forest(
    features_df: pd.DataFrame,
    contamination: float = DEFAULT_CONFIG.anomaly_contamination,
    random_state: int = DEFAULT_CONFIG.random_seed,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run Isolation Forest unsupervised anomaly detection + SHAP feature attributions."""
    if features_df.empty:
        return pd.DataFrame(), {}

    df = features_df.copy()
    avail_cols = [c for c in ML_FEATURE_COLUMNS if c in df.columns]
    X_raw = df[avail_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Cap extreme holding-time sentinel (999h for sinks/sources) at 96h so scale stays balanced
    if "avg_holding_time_hours" in X_raw.columns:
        X_raw["avg_holding_time_hours"] = X_raw["avg_holding_time_hours"].clip(upper=96.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    eff_contamination = min(max(float(contamination), 0.02), 0.40)
    iso = IsolationForest(
        n_estimators=200,
        contamination=eff_contamination,
        random_state=random_state,
    )
    iso.fit(X_scaled)

    # decision_function: higher = more normal, negative = more anomalous
    raw_decision = iso.decision_function(X_scaled)
    # Invert so higher score in [0, 100] = more anomalous
    anomaly_score = normalize_series(pd.Series(-raw_decision, index=df.index)) * 100.0
    is_iso_outlier = iso.predict(X_scaled) == -1

    df["ml_anomaly_score"] = anomaly_score.round(2)
    df["ml_is_outlier"] = is_iso_outlier

    # Compute per-account feature attributions using SHAP TreeExplainer when available,
    # otherwise fall back to signed risk-aligned standardized deviation (explicitly labeled).
    shap_values_matrix = None
    explanation_method = "Signed Standardized Feature Deviation (SHAP Fallback)"
    if HAS_SHAP and len(df) >= 5:
        try:
            explainer = shap.TreeExplainer(iso)
            # SHAP cost grows with accounts; on large inputs explain only the most anomalous
            # accounts (the ones an investigator will open) and use deviations for the rest.
            if len(df) > SHAP_MAX_ACCOUNTS:
                top_idx = np.argsort(-anomaly_score.values, kind="stable")[:SHAP_MAX_ACCOUNTS]
            else:
                top_idx = np.arange(len(df))
            sv = explainer.shap_values(X_scaled[top_idx])
            if isinstance(sv, list):
                sv = sv[0]
            candidate = -np.asarray(sv, dtype=float)
            if candidate.shape == X_scaled[top_idx].shape and np.all(np.isfinite(candidate)) and float(np.max(np.abs(candidate))) > 1e-9:
                if len(top_idx) == len(df):
                    shap_values_matrix = candidate
                    explanation_method = "SHAP TreeExplainer (Isolation Forest)"
                else:
                    signs_fb = np.array(
                        [-1.0 if col == "avg_holding_time_hours" else 1.0 for col in avail_cols],
                        dtype=float,
                    )
                    shap_values_matrix = X_scaled * signs_fb
                    shap_values_matrix[top_idx] = candidate
                    explanation_method = (
                        f"SHAP TreeExplainer (top {len(top_idx)} anomalous accounts) + "
                        "standardized deviation for the rest"
                    )
        except Exception:
            shap_values_matrix = None

    if shap_values_matrix is None:
        # Signed deviation: lower holding time increases risk; higher values of other features increase risk
        signs = np.array(
            [-1.0 if col == "avg_holding_time_hours" else 1.0 for col in avail_cols],
            dtype=float,
        )
        shap_values_matrix = X_scaled * signs

    top_drivers: List[List[Dict[str, float | str]]] = []
    for i in range(len(df)):
        contribs = []
        row_sv = shap_values_matrix[i]
        total_abs = float(np.sum(np.abs(row_sv))) or 1.0
        for j, col in enumerate(avail_cols):
            val = float(row_sv[j])
            contribs.append(
                {
                    "feature": col,
                    "label": FEATURE_DISPLAY_NAMES.get(col, col),
                    "raw_value": round(float(X_raw.iloc[i, j]), 4),
                    "attribution": round(val, 4),
                    "share_pct": round(abs(val) / total_abs * 100.0, 1),
                }
            )
        contribs.sort(key=lambda d: abs(float(d["attribution"])), reverse=True)
        top_drivers.append(contribs[:6])

    df["ml_top_drivers"] = top_drivers
    df["ml_explanation_method"] = explanation_method

    artifacts = {
        "model": iso,
        "scaler": scaler,
        "feature_columns": avail_cols,
        "X_raw": X_raw,
        "X_scaled": X_scaled,
        "shap_matrix": shap_values_matrix,
        "explanation_method": explanation_method,
    }
    return df, artifacts
