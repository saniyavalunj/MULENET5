"""Unit and integration tests for ingestion, preprocessing, graph, cycles, and chains."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from modules.community_detection import detect_communities
from modules.cycle_detection import detect_circular_transactions
from modules.data_ingestion import load_transactions_csv
from modules.graph_analysis import compute_graph_centrality, detect_multihop_chains
from modules.graph_builder import build_transaction_graph
from modules.preprocessing import preprocess_transactions


def test_ingestion_handles_missing_required_columns():
    csv_buf = io.StringIO("foo,bar\n1,2\n")
    res = load_transactions_csv(csv_buf, "bad.csv")
    assert res.success is False
    assert len(res.missing_required) > 0
    assert len(res.errors) > 0


def test_ingestion_handles_paysim_aliases_and_preprocessing():
    csv_buf = io.StringIO(
        "step,type,amount,nameOrig,nameDest\n"
        "1,TRANSFER,5000,ACC_A,ACC_B\n"
        "2,TRANSFER,4800,ACC_B,ACC_C\n"
        "2,TRANSFER,-100,ACC_B,ACC_C\n"
    )
    res = load_transactions_csv(csv_buf, "paysim_sample.csv")
    assert res.success is True
    prep = preprocess_transactions(res)
    assert prep.report.valid_rows == 2
    assert prep.report.invalid_amount_count == 1


def test_graph_cycle_and_multihop_detection():
    csv_buf = io.StringIO(
        "transaction_id,sender_account,receiver_account,transaction_amount,transaction_timestamp\n"
        "T1,A,B,10000,2026-11-01 10:00:00\n"
        "T2,B,C,9800,2026-11-01 10:30:00\n"
        "T3,C,D,9600,2026-11-01 11:00:00\n"
        "T4,D,A,9400,2026-11-01 11:30:00\n"
        "T5,D,E,9000,2026-11-01 12:00:00\n"
        # Benign slow 2-node refund (>48h, low retention) should NOT be flagged as laundering
        "T6,X,Y,20000,2026-11-01 09:00:00\n"
        "T7,Y,X,2500,2026-11-05 14:00:00\n"
    )
    ing = load_transactions_csv(csv_buf, "cycle_test.csv")
    prep = preprocess_transactions(ing)
    G = build_transaction_graph(prep.clean_df)
    assert G.number_of_nodes() == 7
    assert G.number_of_edges() == 7

    cycles, cyc_counts = detect_circular_transactions(G)
    assert len(cycles) == 1
    assert set(cycles[0].accounts) == {"A", "B", "C", "D"}
    assert cyc_counts.get("X", 0) == 0

    chains, _ = detect_multihop_chains(G, min_hops=3)
    assert any(ch.path[:5] == ["A", "B", "C", "D", "E"] for ch in chains)

    cent_df = compute_graph_centrality(G)
    assert len(cent_df) == 7

    comms, acct_to_comm = detect_communities(G)
    assert len(comms) >= 2
    assert acct_to_comm["A"] == acct_to_comm["D"]
