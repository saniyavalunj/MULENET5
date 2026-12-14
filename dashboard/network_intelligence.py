"""Page 5: Network Intelligence (Communities, Circular Flows, Multi-Hop Chains & Centrality)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.graph_viz import build_interactive_network_figure, compute_clustered_layout
from dashboard.styles import apply_editorial_plotly_layout, render_page_header, render_section_label
from modules.pipeline import PipelineContext
from utils.config import PALETTE, RISK_COLORS
from utils.helpers import format_currency, format_timestamp


def render_network_intelligence(ctx: PipelineContext) -> None:
    """Render community structure, circular transactions, multi-hop chains, and centrality."""
    render_page_header(
        title="Network Intelligence",
        subtitle="Examine Louvain account communities, chronological laundering cycles, multi-hop layering chains, and network choke points.",
        context_items=[
            ("Communities", f"{len(ctx.communities)}"),
            ("Chronological Cycles", f"{len(ctx.cycles)}"),
            ("Layering Chains", f"{len(ctx.chains)}"),
        ],
    )

    tab_comm, tab_cyc, tab_chain, tab_cent = st.tabs(
        ["Suspicious Communities", "Circular Transactions", "Multi-Hop Layering", "Centrality & Choke Points"]
    )

    with tab_comm:
        render_section_label("Detected Louvain Communities")
        comm_rows = [
            {
                "Community ID": c.community_id,
                "Size": c.size,
                "Flagged Accounts": len(c.suspicious_accounts),
                "Internal Tx": c.internal_tx_count,
                "Internal Volume": format_currency(c.internal_volume),
                "External Inflow": format_currency(c.external_in_volume),
                "Internal Density": c.internal_density,
                "Cross-Bank Tx": c.cross_bank_tx_count,
                "Risk Score": c.risk_score,
                "Risk Level": c.risk_category,
            }
            for c in sorted(ctx.communities, key=lambda x: x.risk_score, reverse=True)
        ]
        st.dataframe(pd.DataFrame(comm_rows), width='stretch', hide_index=True)

        if ctx.communities:
            sel_cid = st.selectbox(
                "Inspect Community Subgraph",
                options=[c.community_id for c in sorted(ctx.communities, key=lambda x: x.risk_score, reverse=True)],
            )
            comm_obj = next(c for c in ctx.communities if c.community_id == sel_cid)
            sub_g = ctx.graph.subgraph(comm_obj.accounts).copy()
            c_left, c_right = st.columns([1.6, 1.0], gap="medium")
            with c_left:
                fig_c, _ = build_interactive_network_figure(
                    sub_g,
                    ctx.scored_accounts,
                    pos=compute_clustered_layout(sub_g),
                    show_all_labels=True,
                    height=400,
                    title=f"{sel_cid} Subgraph ({comm_obj.size} accounts)",
                )
                st.plotly_chart(fig_c, width='stretch')
            with c_right:
                st.markdown("**Member Accounts**")
                mem_df = ctx.scored_accounts[ctx.scored_accounts["account_id"].isin(comm_obj.accounts)][
                    ["account_id", "risk_score", "risk_category", "lifecycle_stage", "total_volume"]
                ]
                st.dataframe(mem_df, width='stretch', hide_index=True, height=360)

    with tab_cyc:
        render_section_label("Chronological Circular Transaction Patterns")
        if not ctx.cycles:
            st.info("No chronological circular laundering cycles detected in the current dataset.")
        else:
            cyc_df = pd.DataFrame(
                [
                    {
                        "Cycle ID": c.cycle_id,
                        "Path": " -> ".join(c.accounts + [c.accounts[0]]),
                        "Length": c.cycle_length,
                        "Total Volume": format_currency(c.total_cycle_volume),
                        "Retention": f"{c.amount_retention_ratio:.0%}",
                        "Duration (h)": c.duration_hours,
                        "Cross-Bank Hops": c.cross_bank_hops,
                        "Classification": c.suspicion_label,
                    }
                    for c in ctx.cycles
                ]
            )
            st.dataframe(cyc_df, width='stretch', hide_index=True)

            pick_cyc = st.selectbox("Preview Cycle Subgraph", options=[c.cycle_id for c in ctx.cycles])
            cyc_obj = next(c for c in ctx.cycles if c.cycle_id == pick_cyc)
            cyc_edges = {
                (cyc_obj.accounts[i], cyc_obj.accounts[(i + 1) % len(cyc_obj.accounts)])
                for i in range(len(cyc_obj.accounts))
            }
            sub_g = ctx.graph.subgraph(cyc_obj.accounts).copy()
            fig_cyc, _ = build_interactive_network_figure(
                sub_g,
                ctx.scored_accounts,
                pos=compute_clustered_layout(sub_g),
                highlighted_nodes=set(cyc_obj.accounts),
                highlighted_edges=cyc_edges,
                show_all_labels=True,
                height=380,
                title=f"{cyc_obj.cycle_id}: {' -> '.join(cyc_obj.accounts + [cyc_obj.accounts[0]])}",
            )
            st.plotly_chart(fig_cyc, width='stretch')

    with tab_chain:
        render_section_label("Multi-Hop Layering & Rapid Pass-Through Chains")
        if not ctx.chains:
            st.info("No rapid multi-hop layering chains detected.")
        else:
            ch_df = pd.DataFrame(
                [
                    {
                        "Chain ID": ch.chain_id,
                        "Path": " -> ".join(ch.path),
                        "Hops": ch.hop_count,
                        "Start Amount": format_currency(ch.start_amount),
                        "End Amount": format_currency(ch.end_amount),
                        "Retention": f"{ch.retention_ratio:.0%}",
                        "Duration (h)": ch.duration_hours,
                        "Cross-Bank": ch.cross_bank_hops,
                        "Started": format_timestamp(ch.start_timestamp),
                    }
                    for ch in ctx.chains
                ]
            )
            st.dataframe(ch_df, width='stretch', hide_index=True, height=360)

    with tab_cent:
        render_section_label("Graph Centrality vs Behavioral Risk")
        st.markdown(
            '<div class="mn-disclaimer">Analytical Guardrail: High centrality (such as a corporate payroll or retail hub) '
            'does NOT imply criminal activity on its own. MULENET5 separates structural hubs from behavioral pass-through mules.</div>',
            unsafe_allow_html=True,
        )
        df = ctx.scored_accounts
        if not df.empty:
            fig_sc = go.Figure()
            for cat in ["Low", "Medium", "High", "Critical"]:
                sub = df[df["risk_category"] == cat]
                if sub.empty:
                    continue
                fig_sc.add_trace(
                    go.Scatter(
                        x=sub["degree_centrality"],
                        y=sub["betweenness_centrality"],
                        mode="markers",
                        name=cat,
                        text=sub["account_id"],
                        hovertemplate="<b>%{text}</b><br>Degree Cent: %{x:.3f}<br>Betweenness: %{y:.3f}<extra></extra>",
                        marker=dict(
                            size=9 + sub["risk_score"] * 0.14,
                            color=RISK_COLORS[cat],
                            line=dict(width=1, color="#FFFFFF"),
                        ),
                    )
                )
            apply_editorial_plotly_layout(fig_sc, title="Degree Centrality vs Betweenness Centrality", height=370)
            fig_sc.update_xaxes(title_text="Degree Centrality")
            fig_sc.update_yaxes(title_text="Betweenness Centrality")
            st.plotly_chart(fig_sc, width='stretch')
