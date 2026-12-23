"""Page 1: Financial Network Intelligence (Overview) dashboard."""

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
    risk_badge_html,
)
from modules.pipeline import PipelineContext
from modules.storage import load_freeze_audit_history, load_freeze_statuses, save_freeze_approvals
from utils.config import PALETTE, RISK_COLORS, RISK_ORDER
from utils.helpers import format_currency, format_timestamp


def _navigate_to_suspicious_accounts() -> None:
    st.session_state["nav_page"] = "Suspicious Accounts"


@st.dialog("Confirm Simulated Account Freeze")
def _confirm_freeze_dialog(dataset_name: str, selected_records: list[dict]) -> None:
    """Confirmation dialog before recording simulated freeze approvals."""
    st.markdown(
        '<div class="mn-disclaimer">'
        "Simulation Notice: Approving this action updates the account status to "
        "<strong>Freeze Approved (Simulated)</strong> and records an investigator audit log. "
        "No real bank accounts will be frozen or modified."
        "</div>",
        unsafe_allow_html=True,
    )
    preview_df = pd.DataFrame(
        [
            {
                "Account ID": r["account_id"],
                "Risk Score": r["risk_score"],
                "Risk Category": r["risk_category"],
                "Suspicious Transaction Amount": format_currency(r["suspicious_tx_amount"]),
            }
            for r in selected_records
        ]
    )
    render_styled_table(preview_df)
    analyst_note = st.text_input(
        "Investigator Decision Note (Optional)",
        placeholder="e.g., Confirmed multi-hop pass-through and cycle involvement.",
        key="freeze_dialog_note",
    )
    c_confirm, c_cancel = st.columns(2)
    with c_confirm:
        if st.button("Confirm Simulated Freeze", type="primary", width="stretch"):
            save_freeze_approvals(
                dataset_name=dataset_name,
                account_records=selected_records,
                analyst_note=analyst_note,
            )
            st.session_state["freeze_confirm_toast"] = (
                f"Simulated freeze approved for {len(selected_records)} account(s)."
            )
            st.rerun()
    with c_cancel:
        if st.button("Cancel", width="stretch"):
            st.rerun()


def _render_freeze_recommendations(ctx: PipelineContext, scored: pd.DataFrame) -> None:
    """Render ACCOUNTS RECOMMENDED FOR FREEZE immediately below the KPI strip."""
    hdr_col, btn_col = st.columns([4.5, 1.0])
    with hdr_col:
        render_section_label("ACCOUNTS RECOMMENDED FOR FREEZE")
    with btn_col:
        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        st.button(
            "View All",
            key="overview_freeze_view_all",
            on_click=_navigate_to_suspicious_accounts,
            width="stretch",
        )

    if st.session_state.get("freeze_confirm_toast"):
        st.success(st.session_state.pop("freeze_confirm_toast"))

    # Retrieve actual flagged / suspicious accounts sorted by risk score descending
    susp_pool = scored[scored["risk_score"] >= 58.0].sort_values("risk_score", ascending=False)
    if susp_pool.empty:
        susp_pool = scored[scored["risk_score"] >= 45.0].sort_values("risk_score", ascending=False)
    if susp_pool.empty:
        st.info("No suspicious accounts exceeded the freeze recommendation threshold for this dataset.")
        return

    top5 = susp_pool.head(5).copy()
    freeze_statuses = load_freeze_statuses(ctx.dataset_name)

    table_rows = []
    record_lookup = {}
    for row in top5.itertuples(index=False):
        acct_id = str(row.account_id)
        reason_full = str(row.risk_explanation)
        primary_reason = reason_full.split(" | ")[0] if reason_full else "Elevated network risk"
        susp_amt = float(row.total_volume)
        status = freeze_statuses.get(acct_id, "Pending Review")
        table_rows.append(
            {
                "Account ID": acct_id,
                "Risk Score": float(row.risk_score),
                "Risk Category": str(row.risk_category),
                "Detection Reason": primary_reason,
                "Suspicious Transaction Amount": format_currency(susp_amt),
                "Freeze Status": status,
            }
        )
        record_lookup[acct_id] = {
            "account_id": acct_id,
            "risk_score": float(row.risk_score),
            "risk_category": str(row.risk_category),
            "suspicious_tx_amount": susp_amt,
        }

    render_styled_table(pd.DataFrame(table_rows), wrap_columns={"Detection Reason"})

    # Compact selection checkboxes + Review Freeze Recommendations button
    st.markdown(
        '<div style="font-size:0.8rem; font-weight:600; color:#334155; margin-bottom:0.35rem;">'
        "Select Accounts for Simulated Freeze Review:"
        "</div>",
        unsafe_allow_html=True,
    )
    chk_cols = st.columns(len(table_rows))
    selected_records = []
    for idx, rec in enumerate(table_rows):
        acct_id = rec["Account ID"]
        with chk_cols[idx]:
            is_checked = st.checkbox(
                f"{acct_id} ({rec['Risk Score']:.1f})",
                key=f"freeze_chk_{ctx.dataset_name}_{acct_id}",
            )
            if is_checked:
                selected_records.append(record_lookup[acct_id])

    act_col, note_col = st.columns([1.4, 2.8])
    with act_col:
        if st.button(
            "Review Freeze Recommendations",
            type="primary",
            key="overview_review_freeze_btn",
            width="stretch",
        ):
            if not selected_records:
                st.warning("Select at least one account above before reviewing simulated freeze recommendations.")
            else:
                _confirm_freeze_dialog(ctx.dataset_name, selected_records)
    with note_col:
        st.caption(
            f"Showing top {len(table_rows)} of {len(susp_pool)} flagged accounts sorted by risk score. "
            "Simulated freeze approvals are logged for investigation review only."
        )

    audit_rows = load_freeze_audit_history(dataset_name=ctx.dataset_name, limit=15)
    if audit_rows:
        with st.expander(f"Simulated Freeze Decision Audit History ({len(audit_rows)})", expanded=False):
            audit_df = pd.DataFrame(audit_rows).rename(
                columns={
                    "dataset_name": "Dataset",
                    "account_id": "Account ID",
                    "action": "Status / Action",
                    "risk_score": "Risk Score",
                    "risk_category": "Risk Category",
                    "analyst_note": "Investigator Note",
                    "decided_at": "Decision Timestamp",
                }
            )
            render_styled_table(audit_df, height=220, wrap_columns={"Investigator Note"})


def render_overview(ctx: PipelineContext) -> None:
    """Render the Financial Network Intelligence overview screen."""
    render_page_header(
        title="Financial Network Intelligence",
        subtitle="Monitor suspicious transaction activity and connected account behaviour.",
        context_items=[
            ("Dataset", ctx.dataset_name),
            ("Window", f"{ctx.preprocessing.report.date_min} to {ctx.preprocessing.report.date_max}"),
            ("Pipeline", f"Completed in {ctx.processing_seconds:.2f}s"),
        ],
    )

    scored = ctx.scored_accounts
    if scored.empty:
        st.info("No processed account data available. Load or upload a dataset on the Data Upload page.")
        return

    susp_accounts = scored[scored["risk_score"] >= 58.0]
    susp_comms = [c for c in ctx.communities if c.risk_score >= 50.0]
    open_cases = [c for c in ctx.cases if c.status != "Closed - False Positive"]
    susp_tx_vol = (
        float(ctx.temporal_daily_df["suspicious_volume"].sum())
        if not ctx.temporal_daily_df.empty
        else 0.0
    )

    render_kpi_strip(
        [
            (
                "Accounts Analysed",
                f"{len(scored):,}",
                f"{ctx.preprocessing.report.unique_senders} senders · {ctx.preprocessing.report.unique_receivers} receivers",
            ),
            (
                "Transactions Processed",
                f"{len(ctx.clean_df):,}",
                f"Total volume {format_currency(ctx.preprocessing.report.total_volume)}",
            ),
            (
                "Suspicious Networks",
                f"{len(susp_comms)}",
                f"{len(ctx.cycles)} chronological cycle(s) · {len(ctx.chains)} layering chains",
            ),
            (
                "Open Investigation Cases",
                f"{len(open_cases)}",
                f"{len(susp_accounts)} High/Critical accounts · {format_currency(susp_tx_vol)} exposed",
            ),
        ]
    )

    _render_freeze_recommendations(ctx, scored)

    # Balanced two-column intelligence layout
    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        render_section_label("Suspicious Activity & Transaction Volume Trends")
        tdf = ctx.temporal_daily_df
        if not tdf.empty:
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Bar(
                    x=tdf["period"],
                    y=tdf["total_volume"],
                    name="Total Daily Volume",
                    marker_color="#BFDBFE",
                    marker_line=dict(color="#93C5FD", width=0.8),
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=tdf["period"],
                    y=tdf["suspicious_volume"],
                    name="Suspicious-Linked Volume",
                    mode="lines+markers",
                    line=dict(color=PALETTE["risk_critical"], width=2.5),
                    marker=dict(size=6, color=PALETTE["risk_critical"]),
                )
            )
            apply_editorial_plotly_layout(fig_trend, height=300)
            fig_trend.update_yaxes(title_text="Volume")
            st.plotly_chart(fig_trend, width='stretch')
        else:
            st.caption("Insufficient temporal points for trend chart.")

        render_section_label("Emerging Suspicious Communities")
        if ctx.communities:
            sorted_comms = sorted(ctx.communities, key=lambda x: x.risk_score, reverse=True)[:8]
            comm_rows = [
                {
                    "Community": c.community_id,
                    "Accounts": c.size,
                    "Flagged": f"{len(c.suspicious_accounts)}/{c.size}",
                    "Internal Volume": format_currency(c.internal_volume),
                    "Density": f"{c.internal_density:.2f}",
                    "Cross-Bank Tx": c.cross_bank_tx_count,
                    "Risk Score": c.risk_score,
                    "Level": c.risk_category,
                }
                for c in sorted_comms
            ]
            render_styled_table(pd.DataFrame(comm_rows))

            comm_choices = [f"{c.community_id} — Risk {c.risk_score:.2f} ({c.risk_category})" for c in sorted_comms]
            picked_comm_lbl = st.selectbox(
                "Inspect Community Risk Score Explanation",
                options=comm_choices,
                key="overview_comm_explain_select",
            )
            picked_cid = picked_comm_lbl.split(" — ")[0]
            c_obj = next(c for c in sorted_comms if c.community_id == picked_cid)
            c_badge = risk_badge_html(c_obj.risk_category, f"{c_obj.risk_category} · {c_obj.risk_score:.2f}")
            breakdown_items = "".join(
                f"<div style='display:flex; justify-content:space-between; padding:0.2rem 0; border-bottom:1px solid #E2E8F0; font-size:0.82rem;'>"
                f"<span>{k}</span><span class='mn-mono' style='font-weight:600;'>{v:.2f}</span></div>"
                for k, v in c_obj.risk_breakdown.items()
            )
            st.markdown(
                f"""
                <div class="mn-panel" style="padding:0.85rem 1rem; margin-top:0.4rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                        <span class="mn-card-title">{c_obj.community_id} · Risk Score Decomposition</span>
                        {c_badge}
                    </div>
                    <div class="mn-card-meta" style="margin-bottom:0.55rem;">{c_obj.risk_explanation}</div>
                    {breakdown_items}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        render_section_label("Account Risk Distribution")
        counts = scored["risk_category"].value_counts().reindex(RISK_ORDER, fill_value=0)
        fig_dist = go.Figure(
            go.Bar(
                x=counts.index.tolist(),
                y=counts.values.tolist(),
                marker_color=[RISK_COLORS[k] for k in counts.index],
                text=counts.values.tolist(),
                textposition="outside",
                textfont=dict(family="IBM Plex Mono, monospace", size=11.5, color="#0F172A"),
            )
        )
        apply_editorial_plotly_layout(fig_dist, height=245, show_legend=False)
        fig_dist.update_yaxes(title_text="Accounts", range=[0, max(int(counts.max()) * 1.18, 5)])
        st.plotly_chart(fig_dist, width='stretch')

        render_section_label("Recently Generated Investigation Cases")
        if ctx.cases:
            for c in ctx.cases[:4]:
                badge = risk_badge_html(c.risk_level, f"{c.risk_level} · {c.risk_score:.0f}")
                st.markdown(
                    f"""
                    <div class="mn-panel" style="padding:0.8rem 1rem; margin-bottom:0.6rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
                            <span class="mn-card-title">{c.case_id} · {c.title}</span>
                            {badge}
                        </div>
                        <div class="mn-card-meta">
                            {c.account_count} accounts · {format_currency(c.total_volume)} · {', '.join(c.primary_patterns[:2])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No investigation cases exceeded the case grouping threshold.")

    render_section_label("Latest Suspicious Account Activity & Recent Detection Events")
    b1, b2 = st.columns([1.2, 1.0], gap="large")
    with b1:
        top_accts = scored.head(10)[
            [
                "account_id",
                "risk_score",
                "risk_category",
                "lifecycle_stage",
                "taint_percentage",
                "rapid_passthrough_ratio",
                "cycle_count",
                "multihop_chain_count",
            ]
        ].rename(
            columns={
                "account_id": "Account",
                "risk_score": "Risk",
                "risk_category": "Level",
                "lifecycle_stage": "Lifecycle",
                "taint_percentage": "Taint %",
                "rapid_passthrough_ratio": "Pass-Through",
                "cycle_count": "Cycles",
                "multihop_chain_count": "Chains",
            }
        )
        render_styled_table(top_accts, height=340)

    with b2:
        events = []
        for cyc in ctx.cycles[:4]:
            events.append(
                {
                    "Timestamp": format_timestamp(cyc.end_timestamp),
                    "Event": f"Circular Flow ({cyc.cycle_length} hops)",
                    "Entities": " -> ".join(cyc.accounts[:4]),
                    "Volume": format_currency(cyc.total_cycle_volume),
                }
            )
        for ch in ctx.chains[:4]:
            events.append(
                {
                    "Timestamp": format_timestamp(ch.end_timestamp),
                    "Event": f"Layering Chain ({ch.hop_count} hops)",
                    "Entities": f"{ch.path[0]} -> ... -> {ch.path[-1]}",
                    "Volume": format_currency(ch.start_amount),
                }
            )
        if events:
            render_styled_table(pd.DataFrame(events), height=340, wrap_columns={"Entities"})
        else:
            st.caption("No circular or multi-hop detection events in current dataset.")
