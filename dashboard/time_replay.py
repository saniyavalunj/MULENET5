"""Page 8: Forensic Time-Travel Transaction Replay."""

from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.graph_viz import build_interactive_network_figure, compute_clustered_layout
from dashboard.styles import (
    apply_editorial_plotly_layout,
    render_kpi_strip,
    render_page_header,
    render_section_label,
    render_styled_table,
)
from modules.pipeline import PipelineContext
from modules.temporal_analysis import build_time_travel_snapshot, generate_timeline_checkpoints
from utils.config import PALETTE
from utils.helpers import format_currency, format_timestamp


def render_time_replay(ctx: PipelineContext) -> None:
    """Render forensic chronological replay with play/pause and time-filtered snapshots."""
    render_page_header(
        title="Timeline Replay",
        subtitle="Step chronologically through transaction emergence without future data leakage to observe how mule networks form.",
        context_items=[
            ("Timeline Span", f"{ctx.preprocessing.report.date_min} to {ctx.preprocessing.report.date_max}"),
            ("Temporal Guard", "Strict causal cutoff (t <= selected checkpoint)"),
        ],
    )

    if ctx.clean_df.empty:
        st.info("No transactions available for timeline replay.")
        return

    checkpoints = generate_timeline_checkpoints(ctx.clean_df, num_steps=15)
    if "replay_step_idx" not in st.session_state:
        st.session_state["replay_step_idx"] = len(checkpoints) - 1
    if "replay_playing" not in st.session_state:
        st.session_state["replay_playing"] = False

    # Keep index bounded if dataset changed
    st.session_state["replay_step_idx"] = min(
        max(0, int(st.session_state["replay_step_idx"])), len(checkpoints) - 1
    )

    # Controls bar
    c_prev, c_play, c_next, c_reset, c_slider = st.columns([0.55, 0.65, 0.55, 0.65, 3.6])
    with c_prev:
        if st.button("Step -1", width='stretch'):
            st.session_state["replay_playing"] = False
            st.session_state["replay_step_idx"] = max(0, st.session_state["replay_step_idx"] - 1)
    with c_play:
        play_lbl = "Pause" if st.session_state["replay_playing"] else "Play"
        if st.button(play_lbl, type="primary", width='stretch'):
            st.session_state["replay_playing"] = not st.session_state["replay_playing"]
            if st.session_state["replay_playing"] and st.session_state["replay_step_idx"] >= len(checkpoints) - 1:
                st.session_state["replay_step_idx"] = 0
    with c_next:
        if st.button("Step +1", width='stretch'):
            st.session_state["replay_playing"] = False
            st.session_state["replay_step_idx"] = min(len(checkpoints) - 1, st.session_state["replay_step_idx"] + 1)
    with c_reset:
        if st.button("Reset", width='stretch'):
            st.session_state["replay_playing"] = False
            st.session_state["replay_step_idx"] = 0
    with c_slider:
        step_idx = st.select_slider(
            "Forensic Cutoff Timestamp",
            options=list(range(len(checkpoints))),
            value=st.session_state["replay_step_idx"],
            format_func=lambda i: checkpoints[i].strftime("%Y-%m-%d %H:%M"),
            label_visibility="collapsed",
        )
        if step_idx != st.session_state["replay_step_idx"]:
            st.session_state["replay_step_idx"] = step_idx
            st.session_state["replay_playing"] = False

    cur_idx = st.session_state["replay_step_idx"]
    cutoff_ts = checkpoints[cur_idx]
    prev_ts = checkpoints[cur_idx - 1] if cur_idx > 0 else None
    snap = build_time_travel_snapshot(ctx.clean_df, cutoff_ts=cutoff_ts, prev_cutoff_ts=prev_ts)

    render_kpi_strip(
        [
            ("Cutoff Timestamp", cutoff_ts.strftime("%Y-%m-%d %H:%M"), f"Checkpoint {cur_idx + 1} / {len(checkpoints)}"),
            ("Cumulative Transactions", f"{snap.tx_count:,}", f"Volume {format_currency(snap.total_volume)}"),
            ("Active Accounts", f"{snap.account_count}", f"{len(snap.newly_activated_accounts)} new since prior step"),
            ("Active Cycles Detected", f"{snap.active_cycles_count}", "Chronological loops formed up to cutoff"),
        ]
    )

    # Event activity timeline strip
    if not ctx.temporal_daily_df.empty:
        tdf = ctx.temporal_daily_df
        fig_tl = go.Figure()
        fig_tl.add_trace(
            go.Bar(
                x=tdf["period"],
                y=tdf["newly_activated_accounts"],
                name="Newly Activated Accounts",
                marker_color=PALETTE["accent_secondary"],
            )
        )
        fig_tl.add_trace(
            go.Scatter(
                x=tdf["period"],
                y=tdf["suspicious_tx_count"],
                name="Suspicious-Linked Tx",
                mode="lines+markers",
                line=dict(color=PALETTE["risk_critical"], width=2),
            )
        )
        fig_tl.add_vline(
            x=cutoff_ts,
            line_width=2,
            line_dash="dash",
            line_color=PALETTE["accent_primary"],
        )
        apply_editorial_plotly_layout(fig_tl, title="Activation & Suspicious Event Timeline", height=220)
        st.plotly_chart(fig_tl, width='stretch')

    # Compute stable global node positions from full graph so nodes don't jump around during replay!
    global_pos = compute_clustered_layout(ctx.graph)

    left_g, right_log = st.columns([1.7, 1.0], gap="large")
    with left_g:
        render_section_label("Network State at Checkpoint")
        fig_snap, _ = build_interactive_network_figure(
            snap.graph,
            snap.scored_accounts,
            pos=global_pos,
            highlighted_nodes=set(snap.newly_activated_accounts),
            show_all_labels=False,
            height=480,
        )
        st.plotly_chart(fig_snap, width='stretch')

    with right_log:
        render_section_label("Newly Activated Accounts")
        if snap.newly_activated_accounts:
            st.write(", ".join(f"`{a}`" for a in snap.newly_activated_accounts[:24]))
        else:
            st.caption("No new accounts activated in this step.")

        if not snap.scored_accounts.empty:
            render_section_label("Point-in-Time Account Risk & Lifecycle")
            pit_df = snap.scored_accounts.head(8)[
                ["account_id", "risk_score", "risk_category", "lifecycle_stage", "taint_percentage"]
            ].rename(
                columns={
                    "account_id": "Account",
                    "risk_score": "Risk",
                    "risk_category": "Level",
                    "lifecycle_stage": "Lifecycle",
                    "taint_percentage": "Taint %",
                }
            )
            render_styled_table(pit_df, height=220)

        render_section_label("Window Transaction Events")
        if not snap.recent_events.empty:
            render_styled_table(
                snap.recent_events[
                    ["transaction_timestamp", "sender_account", "receiver_account", "transaction_amount"]
                ].rename(
                    columns={
                        "transaction_timestamp": "Time",
                        "sender_account": "From",
                        "receiver_account": "To",
                        "transaction_amount": "Amount",
                    }
                ),
                height=340,
            )
        else:
            st.caption("No new transactions in this window.")

    # Auto-advance if Play mode is active
    if st.session_state.get("replay_playing"):
        if cur_idx < len(checkpoints) - 1:
            time.sleep(0.85)
            st.session_state["replay_step_idx"] = cur_idx + 1
            st.rerun()
        else:
            st.session_state["replay_playing"] = False
