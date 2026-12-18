"""Page 6: Automatic Investigation Case Management & Evidence Workspace."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard.graph_viz import build_interactive_network_figure, compute_clustered_layout
from dashboard.styles import render_page_header, render_section_label, render_styled_table, risk_badge_html
from modules.pipeline import PipelineContext
from modules.storage import load_case_states, save_case_state
from utils.config import PALETTE
from utils.helpers import format_currency, format_timestamp


CASE_STATUS_OPTIONS = ["Open", "In Review", "Escalated", "Closed - Confirmed Mule", "Closed - False Positive"]


def render_investigations(ctx: PipelineContext) -> None:
    """Render consolidated investigation cases, case network explorer, and analyst workflow."""
    render_page_header(
        title="Investigation Cases",
        subtitle="Related account alerts consolidated by community cohesion, shared cycles, and temporal overlap.",
        context_items=[
            ("Total Cases", f"{len(ctx.cases)}"),
            ("Open / Active", f"{sum(1 for c in ctx.cases if not c.status.startswith('Closed'))}"),
            ("Flagged Accounts Consolidated", f"{sum(c.account_count for c in ctx.cases)}"),
        ],
    )

    if not ctx.cases:
        st.info("No consolidated investigation cases were generated for the current dataset.")
        return

    saved_states = load_case_states()
    summary_rows = []
    for c in ctx.cases:
        cur_status = saved_states.get(c.case_id, {}).get("status", c.status)
        summary_rows.append(
            {
                "Case ID": c.case_id,
                "Title": c.title,
                "Detection Window": f"{format_timestamp(c.earliest_timestamp)} -> {format_timestamp(c.latest_timestamp)}",
                "Network Size": c.account_count,
                "Risk Score": c.risk_score,
                "Risk Level": c.risk_level,
                "Suspicious Volume": format_currency(c.total_volume),
                "Primary Pattern": c.primary_patterns[0] if c.primary_patterns else "",
                "Status": cur_status,
            }
        )
    render_styled_table(pd.DataFrame(summary_rows))

    render_section_label("Open Investigation Workspace")
    case_ids = [f"{c.case_id} — {c.title}" for c in ctx.cases]
    picked_label = st.selectbox("Select Case to Inspect", options=case_ids)
    picked_id = picked_label.split(" — ")[0]
    case = next(c for c in ctx.cases if c.case_id == picked_id)
    persisted = saved_states.get(case.case_id, {})
    current_status = persisted.get("status", case.status)
    current_notes = persisted.get("analyst_notes", "")

    badge = risk_badge_html(case.risk_level, f"{case.risk_level} · {case.risk_score:.1f}")
    st.markdown(
        f"""
        <div class="mn-panel">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span class="mn-card-title" style="font-size:1.05rem;">{case.case_id} · {case.title}</span>
                {badge}
            </div>
            <div class="mn-card-meta">
                Accounts: <span class="mn-mono">{case.account_count}</span> ·
                Volume: <span class="mn-mono">{format_currency(case.total_volume)}</span> ·
                Transactions: <span class="mn-mono">{case.suspicious_tx_count}</span> ·
                Status: <span class="mn-mono">{current_status}</span>
            </div>
            <div style="margin-top:0.55rem; font-size:0.86rem;">
                <strong>Grouping Rationale:</strong> {case.grouping_explanation}
            </div>
            <div style="margin-top:0.35rem; font-size:0.84rem;">
                <strong>Detected Patterns:</strong> {', '.join(case.primary_patterns)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    trail = ctx.clean_df[
        ctx.clean_df["transaction_id"].isin(case.tx_ids)
    ].sort_values("transaction_timestamp")

    tx_state_key = f"selected_trail_tx_{case.case_id}"
    selected_tx_edge = None
    if not trail.empty:
        tx_choices = ["(None — show full case network)"] + [
            f"{r.transaction_id} | {format_timestamp(r.transaction_timestamp)} | {r.sender_account} -> {r.receiver_account} | {format_currency(r.transaction_amount)}"
            for r in trail.itertuples(index=False)
        ]
        prev_choice = st.session_state.get(tx_state_key, tx_choices[0])
        if prev_choice not in tx_choices:
            prev_choice = tx_choices[0]
        sel_col1, sel_col2 = st.columns([3.8, 1.0])
        with sel_col1:
            chosen_tx_lbl = st.selectbox(
                "Synchronize Transaction with Network Graph (Select to Highlight Edge)",
                options=tx_choices,
                index=tx_choices.index(prev_choice),
                key=tx_state_key,
            )
        with sel_col2:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            if st.button("Clear Highlight", key=f"clear_tx_{case.case_id}", width='stretch'):
                st.session_state[tx_state_key] = tx_choices[0]
                st.rerun()

        if chosen_tx_lbl != tx_choices[0]:
            picked_tx_id = chosen_tx_lbl.split(" | ")[0]
            tx_row = trail[trail["transaction_id"] == picked_tx_id].iloc[0]
            selected_tx_edge = {
                "transaction_id": str(tx_row["transaction_id"]),
                "sender_account": str(tx_row["sender_account"]),
                "receiver_account": str(tx_row["receiver_account"]),
                "transaction_amount": float(tx_row["transaction_amount"]),
                "transaction_timestamp": format_timestamp(tx_row["transaction_timestamp"]),
                "transaction_type": str(tx_row.get("transaction_type", "TRANSFER")),
                "originating_bank": str(tx_row.get("originating_bank", "")),
                "receiving_bank": str(tx_row.get("receiving_bank", "")),
            }

    left_col, right_col = st.columns([1.45, 1.0], gap="large")
    with left_col:
        # Include 1-hop context around case accounts if single-hub case
        case_nodes = set(case.accounts)
        if len(case_nodes) <= 2:
            for a in list(case_nodes):
                if a in ctx.graph:
                    case_nodes |= set(ctx.graph.predecessors(a)) | set(ctx.graph.successors(a))
        sub_g = ctx.graph.subgraph(case_nodes).copy()
        fig_case, _ = build_interactive_network_figure(
            sub_g,
            ctx.scored_accounts,
            pos=compute_clustered_layout(sub_g),
            highlighted_nodes=set(case.accounts),
            selected_tx_edge=selected_tx_edge,
            show_all_labels=True,
            height=420,
            title=f"{case.case_id} Network Topology",
        )
        st.plotly_chart(fig_case, width='stretch')

        if selected_tx_edge is not None:
            st.markdown(
                f"""
                <div class="mn-panel" style="padding:0.7rem 0.95rem; border-left:4px solid #2563EB;">
                    <div class="mn-card-title">Selected Edge: {selected_tx_edge['transaction_id']} · {selected_tx_edge['sender_account']} → {selected_tx_edge['receiver_account']}</div>
                    <div class="mn-card-meta">
                        Amount: <span class="mn-mono">{format_currency(selected_tx_edge['transaction_amount'])}</span> ·
                        Time: <span class="mn-mono">{selected_tx_edge['transaction_timestamp']}</span> ·
                        Type: <span class="mn-mono">{selected_tx_edge['transaction_type']}</span>
                        ({selected_tx_edge['originating_bank']} → {selected_tx_edge['receiving_bank']})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if case.suspicious_paths:
            st.markdown("**Key Suspicious Paths**")
            for p in case.suspicious_paths:
                st.code(p, language=None)

    with right_col:
        st.markdown("**Linked Accounts**")
        linked_df = ctx.scored_accounts[ctx.scored_accounts["account_id"].isin(case.accounts)][
            ["account_id", "risk_score", "risk_category", "taint_percentage", "lifecycle_stage"]
        ]
        render_styled_table(linked_df, height=220)

        st.markdown("**Analyst Disposition (Persisted to SQLite)**")
        new_status = st.selectbox(
            "Case Status",
            options=CASE_STATUS_OPTIONS,
            index=CASE_STATUS_OPTIONS.index(current_status) if current_status in CASE_STATUS_OPTIONS else 0,
            key=f"status_{case.case_id}",
        )
        new_notes = st.text_area(
            "Investigation Notes",
            value=current_notes,
            height=110,
            placeholder="Record evidence review, KYC check findings, or SAR escalation rationale...",
            key=f"notes_{case.case_id}",
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save Case Disposition", type="primary", width='stretch'):
                save_case_state(case.case_id, new_status, new_notes)
                case.status = new_status
                st.success(f"Saved disposition for {case.case_id}.")
        with b2:
            export_json = json.dumps(
                {
                    "case_id": case.case_id,
                    "title": case.title,
                    "risk_score": case.risk_score,
                    "risk_level": case.risk_level,
                    "status": new_status,
                    "accounts": case.accounts,
                    "total_volume": case.total_volume,
                    "patterns": case.primary_patterns,
                    "paths": case.suspicious_paths,
                    "grouping_explanation": case.grouping_explanation,
                    "analyst_notes": new_notes,
                },
                indent=2,
            )
            st.download_button(
                "Export Case JSON",
                data=export_json.encode("utf-8"),
                file_name=f"{case.case_id}.json",
                mime="application/json",
                width='stretch',
            )

    render_section_label("Chronological Transaction Trail")
    if not trail.empty:
        hl_pair = ("transaction_id", selected_tx_edge["transaction_id"]) if selected_tx_edge else None
        render_styled_table(
            trail[
                [
                    "transaction_id",
                    "transaction_timestamp",
                    "sender_account",
                    "receiver_account",
                    "transaction_amount",
                    "transaction_type",
                    "originating_bank",
                    "receiving_bank",
                ]
            ],
            height=280,
            highlight_match=hl_pair,
        )
