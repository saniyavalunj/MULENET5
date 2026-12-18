"""Leakage-free chronological train/test evaluation & ablation comparison."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from modules.anomaly_detection import ML_FEATURE_COLUMNS, compute_rule_based_signals
from modules.community_detection import detect_communities
from modules.cycle_detection import detect_circular_transactions
from modules.feature_engineering import extract_account_features
from modules.graph_analysis import detect_multihop_chains
from modules.graph_builder import build_transaction_graph
from modules.lifecycle_tracking import track_mule_lifecycles
from modules.risk_scoring import compute_network_risk_scores
from utils.helpers import normalize_series

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def _calc_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (scores >= threshold).astype(int)
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, scores / 100.0)) if len(np.unique(y_true)) > 1 else 0.0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
        "fpr": round(fpr, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _extract_window_features(sub_df: pd.DataFrame) -> tuple[pd.DataFrame, object, pd.DataFrame]:
    """Build graph and extract features strictly from transactions inside `sub_df`."""
    G = build_transaction_graph(sub_df)
    cycles, cyc_cnts = detect_circular_transactions(G)
    chains, ch_cnts = detect_multihop_chains(G)
    comms, acct_to_comm = detect_communities(G)
    feats = extract_account_features(sub_df, G, cyc_cnts, ch_cnts, comms, acct_to_comm)
    feats = compute_rule_based_signals(feats)
    life = track_mule_lifecycles(sub_df, feats)
    return feats, G, (life, comms)


def evaluate_detection_ablation(
    df: pd.DataFrame,
    scored_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
    threshold: float = 55.0,
) -> tuple[pd.DataFrame, Dict[str, object]]:
    """Evaluate models using strict chronological train/test separation (zero data leakage).

    - Transactions are split chronologically at the 55th timestamp percentile into:
        * `train_df` (past window `t <= cutoff_ts`) -> fits all scalers, Isolation Forests, and XGBoost.
        * `test_df` (held-out future window `t > cutoff_ts`) -> graph & features extracted strictly
          from `test_df`, transformed by train-fitted scalers, and scored without refitting on test data.
    """
    if df.empty or scored_df.empty or ground_truth_df.empty:
        return pd.DataFrame(), {}
    if "is_mule_ground_truth" not in ground_truth_df.columns:
        return pd.DataFrame(), {}

    cutoff_ts = pd.Timestamp(df["transaction_timestamp"].quantile(0.55))
    train_tx = df[df["transaction_timestamp"] <= cutoff_ts].copy()
    test_tx = df[df["transaction_timestamp"] > cutoff_ts].copy()

    if len(train_tx) < 10 or len(test_tx) < 10:
        return pd.DataFrame(), {}

    # 1. Extract TRAIN features strictly from train_tx
    feat_tr, _, _ = _extract_window_features(train_tx)
    tr_merged = feat_tr.merge(ground_truth_df, on="account_id", how="inner")

    # 2. Extract TEST features strictly from held-out test_tx (no train leakage, no future leakage)
    feat_te, G_te, (life_te, comms_te) = _extract_window_features(test_tx)
    te_merged = feat_te.merge(ground_truth_df, on="account_id", how="inner")

    if tr_merged.empty or te_merged.empty or len(te_merged["is_mule_ground_truth"].unique()) < 2:
        return pd.DataFrame(), {}

    y_tr = tr_merged["is_mule_ground_truth"].astype(int).values
    y_te = te_merged["is_mule_ground_truth"].astype(int).values

    # Fit Individual-Account Isolation Forest + Scaler ONLY on train window
    indiv_cols = ["total_in", "total_out", "tx_in_count", "tx_out_count", "avg_tx_amount"]
    indiv_scaler = StandardScaler().fit(tr_merged[indiv_cols].fillna(0.0))
    X_tr_indiv = indiv_scaler.transform(tr_merged[indiv_cols].fillna(0.0))
    X_te_indiv = indiv_scaler.transform(te_merged[indiv_cols].fillna(0.0))

    iso_indiv = IsolationForest(n_estimators=150, contamination=0.15, random_state=42).fit(X_tr_indiv)
    tr_raw_ind = -iso_indiv.decision_function(X_tr_indiv)
    te_raw_ind = -iso_indiv.decision_function(X_te_indiv)
    ind_min, ind_max = float(np.min(tr_raw_ind)), float(np.max(tr_raw_ind))
    indiv_scores_te = np.clip((te_raw_ind - ind_min) / max(ind_max - ind_min, 1e-9), 0.0, 1.0) * 100.0

    # Rule-based baseline evaluated on held-out test features
    rule_scores_te = te_merged["rule_score"].astype(float).values

    # Graph-only detection evaluated on held-out test graph
    g_bet = normalize_series(te_merged["betweenness_centrality"]) * 100.0
    g_cyc = (te_merged["cycle_count"].clip(upper=3) / 3.0) * 100.0
    g_ch = (te_merged["multihop_chain_count"].clip(upper=4) / 4.0) * 100.0
    graph_scores_te = (0.30 * g_bet + 0.40 * g_cyc + 0.30 * g_ch).values

    # Full MULENET5 ML Isolation Forest fit strictly on train_tx features, applied to test_tx
    avail_cols = [c for c in ML_FEATURE_COLUMNS if c in tr_merged.columns and c in te_merged.columns]
    X_tr_ml = tr_merged[avail_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    X_te_ml = te_merged[avail_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    if "avg_holding_time_hours" in X_tr_ml.columns:
        X_tr_ml["avg_holding_time_hours"] = X_tr_ml["avg_holding_time_hours"].clip(upper=96.0)
        X_te_ml["avg_holding_time_hours"] = X_te_ml["avg_holding_time_hours"].clip(upper=96.0)

    full_scaler = StandardScaler().fit(X_tr_ml)
    iso_full = IsolationForest(n_estimators=200, contamination=0.12, random_state=42).fit(full_scaler.transform(X_tr_ml))
    tr_raw_full = -iso_full.decision_function(full_scaler.transform(X_tr_ml))
    te_raw_full = -iso_full.decision_function(full_scaler.transform(X_te_ml))
    f_min, f_max = float(np.min(tr_raw_full)), float(np.max(tr_raw_full))

    te_scored_input = feat_te.copy()
    te_scored_input["ml_anomaly_score"] = np.clip((te_raw_full - f_min) / max(f_max - f_min, 1e-9), 0.0, 1.0) * 100.0
    te_scored_input["ml_is_outlier"] = iso_full.predict(full_scaler.transform(X_te_ml)) == -1
    te_scored_input["ml_top_drivers"] = [[] for _ in range(len(te_scored_input))]
    te_scored_input["ml_explanation_method"] = "Train-Fitted Isolation Forest"
    te_full_scored, _ = compute_network_risk_scores(G_te, te_scored_input, life_te, comms_te)
    te_full_merged = te_full_scored.merge(ground_truth_df, on="account_id", how="inner").set_index("account_id").loc[te_merged["account_id"]]
    full_scores_te = te_full_merged["risk_score"].astype(float).values

    rows = []
    models = [
        ("1. Individual-Account Anomaly (Holdout)", indiv_scores_te, threshold),
        ("2. Rule-Based Baseline (Holdout)", rule_scores_te, threshold),
        ("3. Graph-Only Detection (Holdout)", graph_scores_te, 30.0),
        ("4. MULENET5 Network + Temporal + ML (Holdout)", full_scores_te, threshold),
    ]
    for name, sc, thr in models:
        m = _calc_metrics(y_te, sc, thr)
        m["model"] = name
        m["threshold_used"] = thr
        rows.append(m)

    # 5. Supervised XGBoost trained strictly on train_tx features, tested on held-out test_tx
    xgb_note = "Insufficient class diversity in chronological split"
    if HAS_XGB and len(np.unique(y_tr)) > 1 and len(np.unique(y_te)) > 1:
        clf = XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
        )
        clf.fit(full_scaler.transform(X_tr_ml), y_tr)
        probs = clf.predict_proba(full_scaler.transform(X_te_ml))[:, 1] * 100.0
        m_xgb = _calc_metrics(y_te, probs, 50.0)
        m_xgb["model"] = "5. XGBoost Supervised (Chronological Holdout)"
        m_xgb["threshold_used"] = 50.0
        rows.append(m_xgb)
        xgb_note = (
            f"Trained on {len(train_tx)} tx ({len(tr_merged)} accts <= {cutoff_ts.strftime('%Y-%m-%d %H:%M')}); "
            f"evaluated on {len(test_tx)} held-out future tx ({len(te_merged)} accts)"
        )

    # Detection delay computed strictly inside held-out test transactions
    flagged_mules = te_full_merged[
        (te_full_merged["is_mule_ground_truth"] == 1) & (te_full_merged["risk_score"] >= threshold)
    ].index.tolist()
    delays = []
    for acct in flagged_mules:
        acct_tx = test_tx[(test_tx["sender_account"] == acct) | (test_tx["receiver_account"] == acct)].sort_values("transaction_timestamp")
        if len(acct_tx) >= 2:
            t0 = acct_tx["transaction_timestamp"].iloc[0]
            t_trig = acct_tx["transaction_timestamp"].iloc[min(2, len(acct_tx) - 1)]
            delays.append((t_trig - t0).total_seconds() / 3600.0)

    summary = {
        "total_labelled_accounts": int(len(te_merged)),
        "true_mules_count": int(y_te.sum()),
        "true_normal_count": int((1 - y_te).sum()),
        "train_tx_count": int(len(train_tx)),
        "test_tx_count": int(len(test_tx)),
        "cutoff_timestamp": cutoff_ts.strftime("%Y-%m-%d %H:%M"),
        "median_detection_delay_hours": round(float(np.median(delays)), 2) if delays else 0.0,
        "xgboost_split_note": xgb_note,
        "disclaimer": (
            f"Strict chronological holdout evaluation (cutoff {cutoff_ts.strftime('%Y-%m-%d %H:%M')}): "
            f"scalers and models fit exclusively on {len(train_tx)} earlier transactions and tested on {len(test_tx)} held-out future transactions. "
            "Synthetic benchmark labels only — not real-world banking performance."
        ),
    }
    res_df = pd.DataFrame(rows)[
        ["model", "precision", "recall", "f1_score", "pr_auc", "fpr", "tp", "fp", "fn", "tn", "threshold_used"]
    ]
    return res_df, summary
