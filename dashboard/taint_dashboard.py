"""Page 7: Proportional Taint Analysis & Sankey Money-Flow Tracing."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles import (
    apply_editorial_plotly_layout,
    render_kpi_strip,
    render_page_header,
    render_section_label,
    render_styled_table,
)
from modules.pipeline import PipelineContext
from modules.taint_analysis import run_taint_analysis
from utils.config import PALETTE
from utils.helpers import format_currency


def render_taint_dashboard(ctx: PipelineContext) -> None:
    """Render proportional taint flow propagation, Sankey diagram, and tainted ledger."""
    render_page_header(
        title="Taint Analysis",
        subtitle="Trace suspicious-origin funds chronologically through commingled accounts using proportional haircut accounting.",
        context_items=[
            ("Default Seeds", f"{len(ctx.taint_result.seed_accounts)}"),
            ("Downstream Tainted", f"{ctx.taint_result.downstream_tainted_accounts} accounts"),
            ("Accounting Mode", "Time-Ordered Proportional (No Double Counting)"),
        ],
    )

    st.markdown(
        '<div class="mn-disclaimer">Analytical Estimate Notice: Taint percentages estimate the proportional share of '
        'funds traceable to selected suspicious source accounts. They represent investigative leads, not legal proof of criminal proceeds.</div>',
        unsafe_allow_html=True,
    )

    if ctx.clean_df.empty or ctx.scored_accounts.empty:
        st.info("No transaction data available for taint propagation.")
        return

    all_accts = ctx.scored_accounts["account_id"].tolist()
    default_seeds = [s for s in ctx.taint_result.seed_accounts if s in all_accts] or all_accts[:3]

    c1, c2 = st.columns([2.2, 1.0])
    with c1:
        selected_seeds = st.multiselect(
            "Suspicious Seed Origin Accounts",
            options=all_accts,
            default=default_seeds,
        )
    with c2:
        haircut = st.slider(
            "Per-Hop Taint Retention Factor",
            min_value=0.70,
            max_value=1.00,
            value=0.95,
            step=0.05,
        )

    taint_res = (
        ctx.taint_result
        if (set(selected_seeds) == set(ctx.taint_result.seed_accounts) and abs(haircut - 0.95) < 1e-6)
        else run_taint_analysis(ctx.clean_df, seed_accounts=selected_seeds, hop_haircut=haircut)
    )

    render_kpi_strip(
        [
            ("Seed Accounts", f"{len(taint_res.seed_accounts)}", "Originating suspicious sources"),
            ("Seeded Suspicious Outflow", format_currency(taint_res.total_seeded_taint), "Initial traced principal"),
            ("Total Tainted Flow Volume", format_currency(taint_res.total_tainted_flow_volume), "Cumulative downstream hops"),
            ("Downstream Tainted Accounts", f"{taint_res.downstream_tainted_accounts}", "Accounts with >5% tainted inflow"),
        ]
    )

    flows_df = taint_res.tainted_flows_df
    render_section_label("Directed Taint Flow Diagram (Sankey)")
    if flows_df.empty:
        st.info("No downstream tainted transfers originated from the selected seed accounts.")
    else:
        # Aggregate parallel flows for a clean Sankey diagram (top 35 flows by tainted amount)
        agg = (
            flows_df.groupby(["sender_account", "receiver_account"], as_index=False)
            .agg(tainted_amount=("tainted_amount", "sum"), avg_pct=("edge_taint_pct", "mean"))
            .sort_values("tainted_amount", ascending=False)
            .head(35)
        )
        nodes = sorted(set(agg["sender_account"]) | set(agg["receiver_account"]))
        node_idx = {n: i for i, n in enumerate(nodes)}
        seed_set = set(taint_res.seed_accounts)

        node_colors = [
            PALETTE["risk_critical"] if n in seed_set else PALETTE["risk_high"]
            for n in nodes
        ]
        link_colors = [
            "rgba(220, 38, 38, 0.35)" if pct >= 60 else "rgba(37, 99, 235, 0.28)"
            for pct in agg["avg_pct"]
        ]

        fig_sankey = go.Figure(
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=16,
                    thickness=16,
                    line=dict(color=PALETTE["border"], width=0.8),
                    label=nodes,
                    color=node_colors,
                ),
                link=dict(
                    source=[node_idx[s] for s in agg["sender_account"]],
                    target=[node_idx[t] for t in agg["receiver_account"]],
                    value=agg["tainted_amount"].tolist(),
                    color=link_colors,
                    customdata=[f"{p:.1f}% tainted" for p in agg["avg_pct"]],
                    hovertemplate="%{source.label} -> %{target.label}<br>Tainted Flow: %{value:,.2f} (%{customdata})<extra></extra>",
                ),
            )
        )
        apply_editorial_plotly_layout(fig_sankey, height=440, show_legend=False)
        st.plotly_chart(fig_sankey, width='stretch')

    col_a, col_b = st.columns([1.0, 1.15], gap="large")
    with col_a:
        render_section_label("Account Taint Exposure")
        acct_t = taint_res.account_taint_df
        exposed = acct_t[acct_t["taint_percentage"] > 0.0].copy()
        if not exposed.empty:
            render_styled_table(
                exposed[
                    [
                        "account_id",
                        "taint_role",
                        "taint_percentage",
                        "tainted_in_amount",
                        "legitimate_in_amount",
                        "opening_clean_balance",
                        "tainted_out_amount",
                        "hop_distance",
                    ]
                ].rename(
                    columns={
                        "account_id": "Account",
                        "taint_role": "Taint Role",
                        "taint_percentage": "Taint %",
                        "tainted_in_amount": "Tainted In",
                        "legitimate_in_amount": "Clean In",
                        "opening_clean_balance": "Opening Clean",
                        "tainted_out_amount": "Tainted Out",
                        "hop_distance": "Hops",
                    }
                ),
                height=340,
            )
        else:
            st.caption("No tainted accounts.")

    with col_b:
        render_section_label("Chronological Tainted Transfer Ledger")
        if not flows_df.empty:
            render_styled_table(
                flows_df.sort_values("timestamp")[
                    [
                        "transaction_id",
                        "timestamp",
                        "sender_account",
                        "receiver_account",
                        "transaction_amount",
                        "tainted_amount",
                        "edge_taint_pct",
                        "hop_from_seed",
                    ]
                ],
                height=340,
            )
        else:
            st.caption("No tainted transfers recorded.")
