"""Tests for taint conservation, temporal cutoff safety, freeze sim, counterfactuals, multi-bank & PDF."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from dashboard.reports import build_executive_pdf_bytes
from modules.counterfactual import run_counterfactual_analysis
from modules.data_ingestion import load_transactions_csv
from modules.freeze_simulator import simulate_account_freeze
from modules.multi_bank import run_multi_bank_simulation
from modules.pipeline import run_full_pipeline
from modules.preprocessing import preprocess_transactions
from modules.taint_analysis import run_taint_analysis
from modules.temporal_analysis import build_time_travel_snapshot


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_taint_proportional_accounting_no_double_counting():
    # A receives 10,000 tainted from SEED; sends 6,000 to B and 4,000 to C.
    # Total tainted outflow from A must not exceed 10,000 * haircut.
    csv_buf = io.StringIO(
        "transaction_id,sender_account,receiver_account,transaction_amount,transaction_timestamp\n"
        "T1,SEED,A,10000,2026-11-01 10:00:00\n"
        "T2,A,B,6000,2026-11-01 11:00:00\n"
        "T3,A,C,4000,2026-11-01 12:00:00\n"
    )
    ing = load_transactions_csv(csv_buf, "taint_test.csv")
    prep = preprocess_transactions(ing)
    res = run_taint_analysis(prep.clean_df, seed_accounts=["SEED"], hop_haircut=1.0)

    acct_map = res.account_taint_df.set_index("account_id")
    assert acct_map.at["A", "taint_percentage"] == 100.0
    assert acct_map.at["B", "tainted_in_amount"] == 6000.0
    assert acct_map.at["C", "tainted_in_amount"] == 4000.0
    assert acct_map.at["A", "retained_tainted_balance"] == 0.0


def test_time_travel_snapshot_has_no_future_leakage():
    ing = load_transactions_csv(ROOT_DIR / "data" / "sample_transactions.csv", "sample.csv")
    prep = preprocess_transactions(ing)
    mid_ts = prep.clean_df["transaction_timestamp"].median()
    snap = build_time_travel_snapshot(prep.clean_df, cutoff_ts=mid_ts)
    assert snap.tx_count <= len(prep.clean_df)
    if not snap.recent_events.empty:
        assert snap.recent_events["transaction_timestamp"].max() <= mid_ts


def test_simulations_and_pdf_export():
    ing = load_transactions_csv(ROOT_DIR / "data" / "sample_transactions.csv", "sample.csv")
    gt = pd.read_csv(ROOT_DIR / "data" / "sample_ground_truth.csv")
    ctx = run_full_pipeline(ing, ground_truth_df=gt, persist_run=False)

    frz = simulate_account_freeze(ctx.graph, ctx.scored_accounts, ["MULE_RING_03", "LAY_M2"])
    assert frz.baseline_max_flow > 0
    assert frz.post_freeze_max_flow <= frz.baseline_max_flow
    assert frz.disrupted_flow_amount >= 0

    cf = run_counterfactual_analysis("CYC_A", ctx.scored_accounts, ctx.ml_artifacts)
    assert len(cf) >= 3

    mb = run_multi_bank_simulation(
        ctx.clean_df, ctx.scored_accounts, len(ctx.cycles), len(ctx.chains), ground_truth_df=gt
    )
    assert len(mb.silo_results) == 3
    assert len(mb.federated_flagged) >= len(mb.union_silo_flagged)

    pdf_bytes = build_executive_pdf_bytes(ctx)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
