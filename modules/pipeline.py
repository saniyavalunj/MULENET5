"""End-to-end MULENET5 analytical pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import networkx as nx
import pandas as pd

from modules.anomaly_detection import compute_rule_based_signals, run_isolation_forest
from modules.case_generation import InvestigationCase, generate_investigation_cases
from modules.community_detection import CommunitySummary, detect_communities
from modules.cycle_detection import DetectedCycle, detect_circular_transactions
from modules.data_ingestion import IngestionResult
from modules.feature_engineering import extract_account_features
from modules.graph_analysis import MultihopChain, detect_multihop_chains
from modules.graph_builder import build_transaction_graph
from modules.lifecycle_tracking import track_mule_lifecycles
from modules.preprocessing import PreprocessingOutput, preprocess_transactions
from modules.risk_scoring import compute_network_risk_scores
from modules.storage import load_case_states, log_analysis_run
from modules.taint_analysis import TaintAnalysisResult, run_taint_analysis
from modules.temporal_analysis import build_temporal_activity_series
from utils.config import DEFAULT_CONFIG


@dataclass
class PipelineContext:
    """Complete computed analytical state consumed by all MULENET5 dashboard pages."""

    dataset_name: str
    ingestion: IngestionResult
    preprocessing: PreprocessingOutput
    clean_df: pd.DataFrame
    graph: nx.MultiDiGraph
    cycles: List[DetectedCycle]
    cycle_counts: Dict[str, int]
    chains: List[MultihopChain]
    chain_counts: Dict[str, int]
    communities: List[CommunitySummary]
    account_to_comm: Dict[str, str]
    scored_accounts: pd.DataFrame
    lifecycle_df: pd.DataFrame
    taint_result: TaintAnalysisResult
    cases: List[InvestigationCase]
    temporal_daily_df: pd.DataFrame
    temporal_weekly_df: pd.DataFrame
    ml_artifacts: Dict[str, object]
    processing_seconds: float
    ground_truth_df: Optional[pd.DataFrame] = None


def run_full_pipeline(
    ingestion: IngestionResult,
    drop_duplicates: bool = True,
    exclude_failed: bool = False,
    contamination: float = DEFAULT_CONFIG.anomaly_contamination,
    ground_truth_df: Optional[pd.DataFrame] = None,
    persist_run: bool = True,
) -> PipelineContext:
    """Execute every stage of MULENET5 from validated ingestion through cases and taint."""
    t0 = time.perf_counter()
    prep = preprocess_transactions(
        ingestion, drop_duplicates=drop_duplicates, exclude_failed=exclude_failed
    )
    clean_df = prep.clean_df

    G = build_transaction_graph(clean_df)
    cycles, cycle_counts = detect_circular_transactions(G)
    chains, chain_counts = detect_multihop_chains(G)
    communities, account_to_comm = detect_communities(G)

    feats = extract_account_features(
        clean_df, G, cycle_counts, chain_counts, communities, account_to_comm
    )
    feats = compute_rule_based_signals(feats)
    feats, ml_artifacts = run_isolation_forest(feats, contamination=contamination)
    lifecycle_df = track_mule_lifecycles(clean_df, feats)

    # First-pass risk scoring to automatically identify high-risk taint seed originators
    prelim_scored, _ = compute_network_risk_scores(G, feats, lifecycle_df, communities)

    if not prelim_scored.empty:
        # Select at most one representative upstream originator per suspicious community
        # so downstream & commingled accounts retain genuine mixed taint proportions.
        scored_lookup = prelim_scored.set_index("account_id")
        seeds: List[str] = []
        seen_comms = set()

        # Include flagged accounts and direct net-sender feeders (tx_in == 0) into flagged nodes
        cand_rows = prelim_scored[
            (prelim_scored["risk_score"] >= 55.0)
            | ((prelim_scored["tx_in_count"] == 0) & (prelim_scored["multihop_chain_count"] >= 1))
        ].copy()
        if cand_rows.empty:
            cand_rows = prelim_scored.head(3).copy()

        # Prefer true originators (pure senders, then highest out/in ratio, then highest risk)
        cand_rows["is_pure_sender"] = (cand_rows["tx_in_count"] == 0).astype(int)
        cand_rows["net_out_ratio"] = cand_rows["total_out"] / cand_rows["total_in"].clip(lower=1.0)
        cand_rows = cand_rows.sort_values(
            ["is_pure_sender", "net_out_ratio", "risk_score", "total_out"],
            ascending=[False, False, False, False],
        )
        for r in cand_rows.itertuples(index=False):
            cid = str(r.community_id)
            if cid not in seen_comms:
                seeds.append(str(r.account_id))
                seen_comms.add(cid)
            if len(seeds) >= 6:
                break
    else:
        seeds = []

    taint_res = run_taint_analysis(clean_df, seed_accounts=seeds)
    scored_accounts, updated_comms = compute_network_risk_scores(
        G, feats, lifecycle_df, communities, taint_df=taint_res.account_taint_df
    )

    # Propagate risk categories back onto graph nodes for direct explorer styling
    if not scored_accounts.empty:
        score_map = scored_accounts.set_index("account_id").to_dict(orient="index")
        for n in G.nodes():
            info = score_map.get(n, {})
            G.nodes[n]["risk_score"] = info.get("risk_score", 0.0)
            G.nodes[n]["risk_category"] = info.get("risk_category", "Low")
            G.nodes[n]["taint_percentage"] = info.get("taint_percentage", 0.0)
            G.nodes[n]["lifecycle_stage"] = info.get("lifecycle_stage", "STEADY")
            G.nodes[n]["community_id"] = info.get("community_id", "COMM_00")

    cases = generate_investigation_cases(clean_df, G, scored_accounts, cycles, chains)
    # Restore any saved case status from SQLite
    saved_states = load_case_states()
    for c in cases:
        if c.case_id in saved_states:
            c.status = saved_states[c.case_id]["status"]

    daily_df = build_temporal_activity_series(clean_df, scored_accounts, freq="D")
    weekly_df = build_temporal_activity_series(clean_df, scored_accounts, freq="7D")

    elapsed = time.perf_counter() - t0
    if persist_run and not scored_accounts.empty:
        flagged_cnt = int((scored_accounts["risk_score"] >= 58.0).sum())
        log_analysis_run(
            dataset_name=ingestion.source_name,
            tx_count=len(clean_df),
            account_count=len(scored_accounts),
            flagged_count=flagged_cnt,
            case_count=len(cases),
            duration_sec=elapsed,
        )

    return PipelineContext(
        dataset_name=ingestion.source_name,
        ingestion=ingestion,
        preprocessing=prep,
        clean_df=clean_df,
        graph=G,
        cycles=cycles,
        cycle_counts=cycle_counts,
        chains=chains,
        chain_counts=chain_counts,
        communities=updated_comms,
        account_to_comm=account_to_comm,
        scored_accounts=scored_accounts,
        lifecycle_df=lifecycle_df,
        taint_result=taint_res,
        cases=cases,
        temporal_daily_df=daily_df,
        temporal_weekly_df=weekly_df,
        ml_artifacts=ml_artifacts,
        processing_seconds=round(elapsed, 3),
        ground_truth_df=ground_truth_df,
    )
