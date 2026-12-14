"""Tests for feature engineering, ML anomaly detection, risk scoring, cases, and evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from modules.data_ingestion import load_transactions_csv
from modules.evaluation import evaluate_detection_ablation
from modules.pipeline import run_full_pipeline


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_full_pipeline_on_sample_dataset():
    ing = load_transactions_csv(ROOT_DIR / "data" / "sample_transactions.csv", "sample_transactions.csv")
    gt = pd.read_csv(ROOT_DIR / "data" / "sample_ground_truth.csv")
    ctx = run_full_pipeline(ing, ground_truth_df=gt, persist_run=False)

    assert len(ctx.clean_df) > 300
    assert len(ctx.scored_accounts) > 60
    assert len(ctx.cycles) >= 1
    assert len(ctx.chains) >= 5
    assert len(ctx.cases) >= 3

    # Verify known mule patterns score high while benign false-positive tests stay below High threshold
    scores = ctx.scored_accounts.set_index("account_id")["risk_score"]
    assert scores["CYC_A"] >= 70.0
    assert scores["MULE_SINGLE_01"] >= 60.0
    assert scores["LAY_M1"] >= 60.0
    assert scores["CORP_PAYROLL_01"] < 58.0
    assert scores["MERC_RETAIL_01"] < 58.0
    assert scores["FP_ESCROW_01"] < 35.0
    assert scores["FP_REFUND_01"] < 35.0

    # Verify ablation evaluation produces valid precision/recall metrics
    eval_df, summary = evaluate_detection_ablation(ctx.clean_df, ctx.scored_accounts, gt)
    assert not eval_df.empty
    mulenet_row = eval_df[eval_df["model"].str.contains("MULENET5")].iloc[0]
    assert mulenet_row["f1_score"] >= 0.80
    assert summary["true_mules_count"] > 0
