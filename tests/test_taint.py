"""Tests for mixed taint balance accounting, temporal cutoff safety, timing-aware freeze sim & PDF."""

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
from modules.storage import load_freeze_audit_history, load_freeze_statuses, save_freeze_approvals
from modules.taint_analysis import run_taint_analysis
from modules.temporal_analysis import build_time_travel_snapshot


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_taint_proportional_accounting_no_double_counting():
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


def test_taint_mixed_opening_balance_and_balance_cap():
    # Account A starts with 1,000 clean opening balance + receives 500 from SEED = 1,500 total (33.3% tainted).
    # When A sends 600 to B, only 200 (33.3%) is tainted, and A retains 300 tainted + 600 clean.
    # Sending 5,000 with enforce_available_balance=True cannot exceed remaining 900 available.
    csv_buf = io.StringIO(
        "transaction_id,sender_account,receiver_account,transaction_amount,transaction_timestamp\n"
        "T1,SEED,A,500,2026-11-01 10:00:00\n"
        "T2,A,B,600,2026-11-01 11:00:00\n"
        "T3,A,C,5000,2026-11-01 12:00:00\n"
    )
    ing = load_transactions_csv(csv_buf, "mixed_taint.csv")
    prep = preprocess_transactions(ing)
    res = run_taint_analysis(
        prep.clean_df,
        seed_accounts=["SEED"],
        hop_haircut=1.0,
        opening_clean_balances={"A": 1000.0},
        enforce_available_balance=True,
    )
    acct_map = res.account_taint_df.set_index("account_id")
    assert abs(acct_map.at["A", "taint_percentage"] - 33.3) < 0.2
    assert abs(acct_map.at["B", "tainted_in_amount"] - 200.0) < 0.5
    # C could receive at most A's remaining 900 available (300 tainted + 600 clean), NOT 5,000
    assert abs(acct_map.at["C", "tainted_in_amount"] - 300.0) < 0.5
    assert abs(acct_map.at["C", "legitimate_in_amount"] - 600.0) < 0.5


def test_time_travel_snapshot_has_no_future_leakage():
    ing = load_transactions_csv(ROOT_DIR / "data" / "sample_transactions.csv", "sample.csv")
    prep = preprocess_transactions(ing)

    # Day 10: MULE_DORM_01 only had its Day 1 150-INR tx -> must be DORMANT & Low risk (no future burst leakage)
    snap_day10 = build_time_travel_snapshot(prep.clean_df, cutoff_ts=pd.Timestamp("2026-11-10 23:59:00"))
    assert snap_day10.recent_events["transaction_timestamp"].max() <= pd.Timestamp("2026-11-10 23:59:00")
    d10_row = snap_day10.scored_accounts[snap_day10.scored_accounts["account_id"] == "MULE_DORM_01"].iloc[0]
    assert d10_row["lifecycle_stage"] == "DORMANT"
    assert d10_row["risk_score"] < 35.0

    # Day 27: MULE_DORM_01 has completed its Day 16-19 burst and gone silent -> ABANDONED & High risk
    snap_day27 = build_time_travel_snapshot(prep.clean_df, cutoff_ts=pd.Timestamp("2026-11-27 23:59:00"))
    d27_row = snap_day27.scored_accounts[snap_day27.scored_accounts["account_id"] == "MULE_DORM_01"].iloc[0]
    assert d27_row["lifecycle_stage"] == "ABANDONED"
    assert d27_row["risk_score"] >= 58.0


def test_simulations_timing_and_pdf_export():
    ing = load_transactions_csv(ROOT_DIR / "data" / "sample_transactions.csv", "sample_transactions.csv")
    gt = pd.read_csv(ROOT_DIR / "data" / "sample_ground_truth.csv")
    ctx = run_full_pipeline(ing, ground_truth_df=gt, persist_run=False)

    # Timing-aware freeze: freezing before layering burst prevents flow; freezing at end prevents 0
    t_early = ctx.clean_df["transaction_timestamp"].quantile(0.25)
    t_end = ctx.clean_df["transaction_timestamp"].max()
    frz_early = simulate_account_freeze(
        ctx.graph, ctx.scored_accounts, ["LAY_M2"], df=ctx.clean_df, freeze_timestamp=t_early
    )
    frz_end = simulate_account_freeze(
        ctx.graph, ctx.scored_accounts, ["LAY_M2"], df=ctx.clean_df, freeze_timestamp=t_end
    )
    assert frz_early.baseline_max_flow > 0
    assert frz_early.disrupted_flow_amount > 0
    assert frz_end.disrupted_flow_amount == 0.0
    assert frz_end.already_moved_flow > frz_early.already_moved_flow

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


def test_freeze_recommendation_persistence_and_audit_history(tmp_path):
    db_file = str(tmp_path / "test_freeze.db")
    records = [
        {"account_id": "CYC_A", "risk_score": 78.0, "risk_category": "Critical"},
        {"account_id": "MULE_SINGLE_01", "risk_score": 72.0, "risk_category": "High"},
    ]
    save_freeze_approvals(
        dataset_name="sample_transactions.csv",
        account_records=records,
        analyst_note="Confirmed cycle & smurfing burst",
        db_path=db_file,
    )
    statuses = load_freeze_statuses("sample_transactions.csv", db_path=db_file)
    assert statuses["CYC_A"] == "Freeze Approved (Simulated)"
    assert statuses["MULE_SINGLE_01"] == "Freeze Approved (Simulated)"
    # Unrelated dataset must remain clean
    assert load_freeze_statuses("other.csv", db_path=db_file) == {}

    history = load_freeze_audit_history("sample_transactions.csv", db_path=db_file)
    assert len(history) == 2
    assert {h["account_id"] for h in history} == {"CYC_A", "MULE_SINGLE_01"}
    assert all(h["action"] == "Freeze Approved (Simulated)" for h in history)

