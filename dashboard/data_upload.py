"""Page 2: Data Upload, Validation, and Preprocessing Diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.styles import render_kpi_strip, render_page_header, render_section_label
from modules.data_ingestion import load_transactions_csv
from modules.pipeline import PipelineContext, run_full_pipeline
from utils.config import BASE_DIR
from utils.helpers import format_currency


def render_data_upload(ctx: PipelineContext) -> None:
    """Allow investigators to upload CSVs, inspect validation reports, or switch sample datasets."""
    render_page_header(
        title="Data Ingestion & Preprocessing",
        subtitle="Upload transaction logs, inspect schema mappings, validate timestamps/amounts, and audit data quality.",
        context_items=[
            ("Active Dataset", ctx.dataset_name),
            ("Valid Rows", f"{ctx.preprocessing.report.valid_rows:,}"),
            ("Dropped Rows", f"{ctx.preprocessing.report.dropped_rows:,}"),
        ],
    )

    col_up, col_opts = st.columns([1.5, 1.0], gap="large")
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Financial Transactions CSV (MULENET5, PaySim, or IBM AMLSim compatible)",
            type=["csv"],
            help="Expected columns: transaction_id, sender_account, receiver_account, transaction_amount, transaction_timestamp. Optional: transaction_type, transaction_status, originating_bank.",
        )
    with col_opts:
        drop_dups = st.checkbox("Deduplicate duplicate transaction_id rows", value=True)
        excl_failed = st.checkbox("Exclude FAILED / REVERSED / DECLINED rows", value=False)
        contamination = st.slider(
            "Isolation Forest contamination prior",
            min_value=0.04,
            max_value=0.25,
            value=0.12,
            step=0.02,
        )

    b_col1, b_col2, b_col3 = st.columns([1, 1, 1])
    with b_col1:
        if st.button("Load Built-In Sample Dataset", width='stretch'):
            ing = load_transactions_csv(BASE_DIR / "data" / "sample_transactions.csv", "sample_transactions.csv")
            gt_path = BASE_DIR / "data" / "sample_ground_truth.csv"
            gt = pd.read_csv(gt_path) if gt_path.exists() else None
            st.session_state["pipeline_ctx"] = run_full_pipeline(
                ing,
                drop_duplicates=drop_dups,
                exclude_failed=excl_failed,
                contamination=contamination,
                ground_truth_df=gt,
            )
            st.success("Loaded built-in sample dataset (334 transactions across 10 test scenarios).")
            st.rerun()

    with b_col2:
        if st.button("Load Synthetic Benchmark Dataset", width='stretch'):
            ing = load_transactions_csv(BASE_DIR / "data" / "synthetic_transactions.csv", "synthetic_transactions.csv")
            gt_path = BASE_DIR / "data" / "synthetic_ground_truth.csv"
            gt = pd.read_csv(gt_path) if gt_path.exists() else None
            st.session_state["pipeline_ctx"] = run_full_pipeline(
                ing,
                drop_duplicates=drop_dups,
                exclude_failed=excl_failed,
                contamination=contamination,
                ground_truth_df=gt,
            )
            st.success("Loaded larger synthetic benchmark dataset with ground-truth labels.")
            st.rerun()

    with b_col3:
        if uploaded_file is not None and st.button("Process Uploaded CSV", type="primary", width='stretch'):
            ing = load_transactions_csv(uploaded_file, source_name=uploaded_file.name)
            if not ing.success:
                for err in ing.errors:
                    st.error(err)
                for note in ing.capability_notes:
                    st.warning(note)
            else:
                st.session_state["pipeline_ctx"] = run_full_pipeline(
                    ing,
                    drop_duplicates=drop_dups,
                    exclude_failed=excl_failed,
                    contamination=contamination,
                    ground_truth_df=None,
                )
                st.success(f"Processed '{uploaded_file.name}' successfully.")
                st.rerun()

    rep = ctx.preprocessing.report
    render_section_label("Validation & Preprocessing Summary")
    render_kpi_strip(
        [
            ("Input Rows", f"{rep.total_input_rows:,}", f"Dropped: {rep.dropped_rows:,}"),
            ("Validated Transactions", f"{rep.valid_rows:,}", f"Duplicate IDs: {rep.duplicate_id_count}"),
            ("Unique Accounts", f"{rep.unique_accounts:,}", f"Self-transfers: {rep.self_transfer_count}"),
            ("Processed Volume", format_currency(rep.total_volume), f"{rep.date_min} to {rep.date_max}"),
        ]
    )

    if ctx.ingestion.column_mappings:
        st.info(
            "Applied schema column mappings: "
            + ", ".join(f"{k} -> {v}" for k, v in ctx.ingestion.column_mappings.items())
        )

    if rep.warnings:
        with st.expander(f"Preprocessing Warnings & Capability Notes ({len(rep.warnings)})", expanded=True):
            for w in rep.warnings:
                st.warning(w)
            for note in ctx.ingestion.capability_notes:
                st.info(note)

    if not rep.issues_df.empty:
        render_section_label("Row-Level Data Quality Issues")
        st.dataframe(rep.issues_df, width='stretch', hide_index=True)

    render_section_label("Preprocessed Transaction Preview")
    if not ctx.clean_df.empty:
        st.dataframe(ctx.clean_df.head(50), width='stretch', hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Preprocessed Transactions (CSV)",
                data=ctx.clean_df.to_csv(index=False).encode("utf-8"),
                file_name=f"preprocessed_{ctx.dataset_name}",
                mime="text/csv",
                width='stretch',
            )
        with d2:
            audit_payload = {
                "dataset_name": ctx.dataset_name,
                "total_input_rows": rep.total_input_rows,
                "valid_rows": rep.valid_rows,
                "dropped_rows": rep.dropped_rows,
                "duplicate_id_count": rep.duplicate_id_count,
                "invalid_amount_count": rep.invalid_amount_count,
                "invalid_timestamp_count": rep.invalid_timestamp_count,
                "invalid_account_count": rep.invalid_account_count,
                "self_transfer_count": rep.self_transfer_count,
                "unique_accounts": rep.unique_accounts,
                "total_volume": rep.total_volume,
                "warnings": rep.warnings,
            }
            st.download_button(
                "Download Preprocessing Audit Report (JSON)",
                data=json.dumps(audit_payload, indent=2).encode("utf-8"),
                file_name="preprocessing_audit.json",
                mime="application/json",
                width='stretch',
            )
