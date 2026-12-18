"""Page 3: Interactive Network Explorer with click-to-inspect forensic sidebar."""

from __future__ import annotations

from typing import Set, Tuple

import pandas as pd
import streamlit as st

from dashboard.graph_viz import build_interactive_network_figure, compute_clustered_layout
from dashboard.styles import render_page_header, render_section_label, render_styled_table, risk_badge_html
from modules.graph_builder import build_transaction_graph, get_account_neighbors_summary
from modules.pipeline import PipelineContext
from utils.config import PALETTE, RISK_ORDER
from utils.helpers import format_currency


def render_network_explorer(ctx: PipelineContext) -> None:
    """Render interactive MultiDiGraph workspace and right-side Account Inspector."""
    render_page_header(
        title="Network Explorer",
        subtitle="Inspect directed money flows, community clusters, circular paths, and click any node to examine forensic evidence.",
        context_items=[
            ("Nodes", f"{ctx.graph.number_of_nodes()}"),
            ("Edges", f"{ctx.graph.number_of_edges()}"),
            ("Communities", f"{len(ctx.communities)}"),
        ],
    )

    if ctx.clean_df.empty or ctx.scored_accounts.empty:
        st.info("No graph data available.")
        return

    # Filter bar
    f1, f2, f3, f4, f5 = st.columns([1.2, 1.1, 1.0, 1.0, 1.2])
    with f1:
        risk_filter = st.multiselect(
            "Risk Levels",
            options=RISK_ORDER,
            default=RISK_ORDER,
        )
    with f2:
        comm_opts = ["All Communities"] + [c.community_id for c in ctx.communities]
        comm_choice = st.selectbox("Community Filter", options=comm_opts)
    with f3:
        max_amt_val = float(ctx.clean_df["transaction_amount"].max())
        min_amt = st.number_input(
            "Min Tx Amount",
            min_value=0.0,
            max_value=max_amt_val,
            value=0.0,
            step=1000.0,
        )
    with f4:
        highlight_mode = st.selectbox(
            "Highlight Pattern",
            options=["None", "Circular Cycles", "Multi-Hop Chains"],
        )
    with f5:
        acct_options = ["(Click graph or choose)"] + ctx.scored_accounts["account_id"].tolist()
        default_idx = 0
        if st.session_state.get("selected_account") in acct_options:
            default_idx = acct_options.index(st.session_state["selected_account"])
        search_choice = st.selectbox("Search / Focus Account", options=acct_options, index=default_idx)
        if search_choice != "(Click graph or choose)":
            st.session_state["selected_account"] = search_choice

    # Date filter slider
    t_min = ctx.clean_df["transaction_timestamp"].min().to_pydatetime()
    t_max = ctx.clean_df["transaction_timestamp"].max().to_pydatetime()
    d_col1, d_col2 = st.columns([3.0, 1.0])
    with d_col1:
        if t_min < t_max:
            date_range = st.slider(
                "Transaction Date Window",
                min_value=t_min,
                max_value=t_max,
                value=(t_min, t_max),
                format="YYYY-MM-DD",
            )
        else:
            date_range = (t_min, t_max)
    with d_col2:
        show_labels = st.checkbox("Show all node labels", value=False)

    # Apply filters to transaction dataframe and subgraph
    filt_df = ctx.clean_df[
        (ctx.clean_df["transaction_timestamp"] >= pd.Timestamp(date_range[0]))
        & (ctx.clean_df["transaction_timestamp"] <= pd.Timestamp(date_range[1]))
        & (ctx.clean_df["transaction_amount"] >= float(min_amt))
    ]
    G_filt = build_transaction_graph(filt_df)

    # Filter nodes by risk & community
    allowed_accts = set(
        ctx.scored_accounts[ctx.scored_accounts["risk_category"].isin(risk_filter)]["account_id"].tolist()
    )
    if comm_choice != "All Communities":
        comm_members = next(
            (set(c.accounts) for c in ctx.communities if c.community_id == comm_choice), set()
        )
        allowed_accts &= comm_members

    # Always keep the currently selected node + its 1-hop context if searched directly
    selected_acct = st.session_state.get("selected_account")
    if selected_acct and selected_acct in G_filt and comm_choice == "All Communities":
        allowed_accts.add(selected_acct)

    G_view = G_filt.subgraph([n for n in G_filt.nodes() if n in allowed_accts]).copy()

    # Determine highlighted pattern nodes/edges
    hl_nodes: Set[str] = set()
    hl_edges: Set[Tuple[str, str]] = set()
    if highlight_mode == "Circular Cycles":
        for cyc in ctx.cycles[:10]:
            for i in range(len(cyc.accounts)):
                u = cyc.accounts[i]
                v = cyc.accounts[(i + 1) % len(cyc.accounts)]
                if u in G_view and v in G_view:
                    hl_nodes.update([u, v])
                    hl_edges.add((u, v))
    elif highlight_mode == "Multi-Hop Chains":
        for ch in ctx.chains[:8]:
            for i in range(len(ch.path) - 1):
                u, v = ch.path[i], ch.path[i + 1]
                if u in G_view and v in G_view:
                    hl_nodes.update([u, v])
                    hl_edges.add((u, v))

    # Main 2-pane Network + Right Inspector layout
    graph_col, insp_col = st.columns([2.15, 1.0], gap="medium")

    with graph_col:
        pos = compute_clustered_layout(G_view)
        fig, ordered_nodes = build_interactive_network_figure(
            G_view,
            ctx.scored_accounts,
            pos=pos,
            selected_account=selected_acct if selected_acct in G_view else None,
            highlighted_nodes=hl_nodes,
            highlighted_edges=hl_edges,
            show_all_labels=show_labels,
            height=620,
        )
        event = st.plotly_chart(
            fig,
            width='stretch',
            on_select="rerun",
            selection_mode="points",
            key="network_explorer_plot",
        )
        # Map clicked Plotly point back to account_id
        if event and hasattr(event, "selection") and event.selection and event.selection.points:
            pt = event.selection.points[0]
            cd = pt.get("customdata")
            if isinstance(cd, str) and cd in G_view:
                if st.session_state.get("selected_account") != cd:
                    st.session_state["selected_account"] = cd
                    st.rerun()
            elif "point_index" in pt and pt.get("curve_number") == len(fig.data) - 1:
                idx = int(pt["point_index"])
                if 0 <= idx < len(ordered_nodes):
                    picked = ordered_nodes[idx]
                    if st.session_state.get("selected_account") != picked:
                        st.session_state["selected_account"] = picked
                        st.rerun()

        st.caption(
            "Legend: Critical (#DC2626) · High (#EA580C) · Medium (#D97706) · Low (#16A34A). "
            "Drag to pan, scroll to zoom, click any node to inspect."
        )

    with insp_col:
        render_section_label("Account Inspector")
        sel = st.session_state.get("selected_account")
        if not sel or sel not in ctx.scored_accounts["account_id"].values:
            st.markdown(
                f"""
                <div class="mn-panel">
                    <div style="font-weight:600; margin-bottom:0.4rem;">No Account Selected</div>
                    <div style="font-size:0.84rem; color:{PALETTE['text_secondary']};">
                        Click a node on the transaction graph or use the Search box above to inspect risk scores,
                        taint exposure, lifecycle stage, and incoming/outgoing counterparties.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            row = ctx.scored_accounts[ctx.scored_accounts["account_id"] == sel].iloc[0]
            badge = risk_badge_html(str(row["risk_category"]), f"{row['risk_category']} · {row['risk_score']:.1f}")
            st.markdown(
                f"""
                <div class="mn-panel">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.55rem;">
                        <span class="mn-card-title" style="font-size:1.02rem;">{sel}</span>
                        {badge}
                    </div>
                    <div class="mn-card-meta" style="margin-bottom:0.6rem;">
                        Bank: <strong style="color:{PALETTE['text_primary']};">{row['primary_bank']}</strong> ·
                        Community: <span class="mn-mono">{row['community_id']}</span> ·
                        Stage: <span class="mn-mono">{row['lifecycle_stage']}</span>
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.45rem; font-size:0.8rem;">
                        <div>Inflow: <span class="mn-mono">{format_currency(row['total_in'])}</span></div>
                        <div>Outflow: <span class="mn-mono">{format_currency(row['total_out'])}</span></div>
                        <div>Counterparties: <span class="mn-mono">{int(row['unique_counterparties'])}</span></div>
                        <div>Taint Share: <span class="mn-mono">{row['taint_percentage']:.1f}%</span></div>
                        <div>Avg Hold: <span class="mn-mono">{row['avg_holding_time_hours']:.1f}h</span></div>
                        <div>Direct / Prop: <span class="mn-mono">{row['base_risk_score']:.1f} / +{row['network_propagation_delta']:.1f}</span></div>
                        <div>Last Tx: <span class="mn-mono">{row.get('last_tx_date', 'N/A')}</span></div>
                        <div>Inactive: <span class="mn-mono">{float(row.get('days_since_last_activity', 0.0)):.1f}d</span></div>
                    </div>
                    <div style="font-size:0.78rem; color:#334155; margin-top:0.5rem; padding-top:0.45rem; border-top:1px solid #E2E8F0;">
                        <strong>Lifecycle ({row['lifecycle_stage']}):</strong> {row.get('lifecycle_summary', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Detection Reasons**")
            st.markdown(
                f'<div class="mn-disclaimer" style="margin-top:0.2rem;">{row["risk_explanation"]}</div>',
                unsafe_allow_html=True,
            )

            susp_nbrs = row["connected_suspicious_accounts"]
            if isinstance(susp_nbrs, list) and susp_nbrs:
                st.markdown("**Connected Flagged Accounts:** " + ", ".join(f"`{a}`" for a in susp_nbrs))

            in_df, out_df = get_account_neighbors_summary(ctx.graph, sel)
            t1, t2 = st.tabs([f"Incoming ({len(in_df)})", f"Outgoing ({len(out_df)})"])
            with t1:
                if not in_df.empty:
                    render_styled_table(in_df[["counterparty", "amount", "timestamp", "bank"]], height=210)
                else:
                    st.caption("No incoming transactions.")
            with t2:
                if not out_df.empty:
                    render_styled_table(out_df[["counterparty", "amount", "timestamp", "bank"]], height=210)
                else:
                    st.caption("No outgoing transactions.")
