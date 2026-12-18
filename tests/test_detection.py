"""Tests for feature engineering, community explanations, lifecycle reasons, risk propagation, and holdout evaluation."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from modules import anomaly_detection
from modules.data_ingestion import load_transactions_csv
from modules.evaluation import evaluate_detection_ablation
from modules.feature_engineering import _compute_holding_and_passthrough
from modules.pipeline import run_full_pipeline
from modules.preprocessing import preprocess_transactions


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_full_pipeline_on_sample_dataset():
    ing = load_transactions_csv(ROOT_DIR / "data" / "sample_transactions.csv", "sample_transactions.csv")
    gt = pd.read_csv(ROOT_DIR / "data" / "sample_ground_truth.csv")
    ctx = run_full_pipeline(ing, ground_truth_df=gt, persist_run=False)

    assert len(ctx.clean_df) > 350
    assert len(ctx.scored_accounts) > 70
    assert len(ctx.cycles) >= 1
    assert len(ctx.chains) >= 5
    assert len(ctx.cases) >= 3

    # 1. Community risk scores have mathematically consistent explanations
    for c in ctx.communities:
        assert c.risk_explanation
        bd = c.risk_breakdown
        factor_sum = (
            bd["Top-3 Member Risk Concentration (65% weight)"]
            + bd["All-Member Mean Risk Baseline (35% weight)"]
            + bd["Cross-Bank Activity Bonus (>=2 cross-bank tx)"]
        )
        assert abs(min(100.0, round(factor_sum, 2)) - c.risk_score) < 0.05

    # 2. Mixed taint distribution exists in sample dataset (not all 100%)
    t_pcts = ctx.taint_result.account_taint_df["taint_percentage"]
    assert ((t_pcts > 10.0) & (t_pcts < 90.0)).any()

    # 3. Lifecycle classifications include actual timestamp details and explanations
    assert set(["last_tx_date", "days_since_last_activity", "lifecycle_summary"]).issubset(
        ctx.scored_accounts.columns
    )
    assert ctx.scored_accounts["lifecycle_summary"].str.len().min() > 15
    # Low-volume DORMANT accounts are not mislabeled as ABANDONED
    dorm_rows = ctx.scored_accounts[ctx.scored_accounts["total_tx_count"] <= 2]
    assert not (dorm_rows["lifecycle_stage"] == "ABANDONED").any()

    # 4. Known mule patterns score high while benign & connected-legitimate accounts stay below High/Medium
    scores = ctx.scored_accounts.set_index("account_id")["risk_score"]
    assert scores["CYC_A"] >= 70.0
    assert scores["MULE_SINGLE_01"] >= 60.0
    assert scores["LAY_M1"] >= 60.0
    assert scores["CORP_PAYROLL_01"] < 58.0
    assert scores["MERC_RETAIL_01"] < 58.0
    assert scores["FP_ESCROW_01"] < 35.0
    assert scores["FP_REFUND_01"] < 35.0
    assert scores["LEGIT_LANDLORD_01"] < 35.0
    assert scores["LEGIT_VENDOR_01"] < 35.0

    # 5. Leakage-free chronological evaluation separates train and test transactions
    eval_df, summary = evaluate_detection_ablation(ctx.clean_df, ctx.scored_accounts, gt)
    assert not eval_df.empty
    assert summary["train_tx_count"] + summary["test_tx_count"] == len(ctx.clean_df)
    mulenet_row = eval_df[eval_df["model"].str.contains("MULENET5")].iloc[0]
    assert mulenet_row["pr_auc"] >= 0.65


def test_rapid_passthrough_prevents_double_counting():
    # A receives 1,000 at 10:00, sends 800 at 10:30 and 800 at 10:45.
    # Only 1,000 of incoming funds were available to pass through (never 1,600).
    csv_buf = io.StringIO(
        "transaction_id,sender_account,receiver_account,transaction_amount,transaction_timestamp\n"
        "T1,SRC,A,1000,2026-11-01 10:00:00\n"
        "T2,A,B,800,2026-11-01 10:30:00\n"
        "T3,A,C,800,2026-11-01 10:45:00\n"
    )
    ing = load_transactions_csv(csv_buf, "passthrough_test.csv")
    prep = preprocess_transactions(ing)
    stats = _compute_holding_and_passthrough(prep.clean_df, rapid_hours=12.0)
    assert stats["A"]["rapid_passthrough_amount"] == 1000.0
    assert abs(stats["A"]["rapid_passthrough_ratio"] - (1000.0 / 1600.0)) < 1e-4


def test_shap_fallback_label_is_accurate(monkeypatch):
    ing = load_transactions_csv(ROOT_DIR / "data" / "sample_transactions.csv", "sample_transactions.csv")
    monkeypatch.setattr(anomaly_detection, "HAS_SHAP", False)
    ctx_no_shap = run_full_pipeline(ing, persist_run=False)
    method_lbl = str(ctx_no_shap.scored_accounts["ml_explanation_method"].iloc[0])
    assert "SHAP TreeExplainer" not in method_lbl
    assert "Fallback" in method_lbl
