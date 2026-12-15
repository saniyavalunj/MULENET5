"""MULENET5 — AI-Powered Money Mule Network Detection & Investigation Platform."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.data_upload import render_data_upload
from dashboard.investigations import render_investigations
from dashboard.network_intelligence import render_network_intelligence
from dashboard.network_view import render_network_explorer
from dashboard.overview import render_overview
from dashboard.reports import render_reports
from dashboard.simulation_lab import render_simulation_lab
from dashboard.styles import inject_custom_css
from dashboard.suspicious_accounts import render_suspicious_accounts
from dashboard.taint_dashboard import render_taint_dashboard
from dashboard.time_replay import render_time_replay
from modules.data_ingestion import load_transactions_csv
from modules.pipeline import PipelineContext, run_full_pipeline
from utils.config import BASE_DIR, PALETTE


st.set_page_config(
    page_title="MULENET5 — Financial Network Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Overview",
    "Investigations",
    "Network Explorer",
    "Suspicious Accounts",
    "Network Intelligence",
    "Taint Analysis",
    "Timeline Replay",
    "Simulation Lab",
    "Data Upload",
    "Reports",
]


def _initialize_default_pipeline() -> PipelineContext:
    sample_path = BASE_DIR / "data" / "sample_transactions.csv"
    gt_path = BASE_DIR / "data" / "sample_ground_truth.csv"
    ingestion = load_transactions_csv(sample_path, source_name="sample_transactions.csv")
    gt_df = pd.read_csv(gt_path) if gt_path.exists() else None
    return run_full_pipeline(ingestion, ground_truth_df=gt_df)


def main() -> None:
    inject_custom_css()

    if "pipeline_ctx" not in st.session_state:
        with st.spinner("Initializing transaction graph and network intelligence engine..."):
            st.session_state["pipeline_ctx"] = _initialize_default_pipeline()

    ctx: PipelineContext = st.session_state["pipeline_ctx"]

    with st.sidebar:
        st.markdown('<div class="mn-brand">MULENET5</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="mn-brand-sub">Uncover the Network. Follow the Money.</div>',
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("<hr style='margin:0.85rem 0; border-color:rgba(147, 197, 253, 0.25);'>", unsafe_allow_html=True)

        # Bottom operational status block (crisp light text on deep navy sidebar)
        st.markdown(
            f"""
            <div style="font-size:0.78rem; color:#CBD5E1; line-height:1.6;">
                <div style="font-weight:700; color:#93C5FD; letter-spacing:0.06em; margin-bottom:0.25rem;">SYSTEM STATUS</div>
                <div>Dataset: <span class="mn-mono" style="color:#FFFFFF;">{ctx.dataset_name}</span></div>
                <div>Transactions: <span class="mn-mono" style="color:#FFFFFF;">{len(ctx.clean_df):,}</span></div>
                <div>Accounts: <span class="mn-mono" style="color:#FFFFFF;">{len(ctx.scored_accounts):,}</span></div>
                <div>Compute Time: <span class="mn-mono" style="color:#FFFFFF;">{ctx.processing_seconds:.2f}s</span></div>
                <div style="margin-top:0.65rem; padding-top:0.55rem; border-top:1px solid rgba(147, 197, 253, 0.25); color:#E2E8F0;">
                    <strong style="color:#FFFFFF;">AML Desk 04</strong> · Senior Investigator
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if selected_page == "Overview":
        render_overview(ctx)
    elif selected_page == "Data Upload":
        render_data_upload(ctx)
    elif selected_page == "Network Explorer":
        render_network_explorer(ctx)
    elif selected_page == "Suspicious Accounts":
        render_suspicious_accounts(ctx)
    elif selected_page == "Network Intelligence":
        render_network_intelligence(ctx)
    elif selected_page == "Investigations":
        render_investigations(ctx)
    elif selected_page == "Taint Analysis":
        render_taint_dashboard(ctx)
    elif selected_page == "Timeline Replay":
        render_time_replay(ctx)
    elif selected_page == "Simulation Lab":
        render_simulation_lab(ctx)
    elif selected_page == "Reports":
        render_reports(ctx)


if __name__ == "__main__":
    main()
