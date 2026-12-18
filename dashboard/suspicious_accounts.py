"""Page 4: Suspicious Accounts Directory & Explainable Account Dossier."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles import (
    apply_editorial_plotly_layout,
    render_page_header,
    render_section_label,
    render_styled_table,
    risk_badge_html,
)
from modules.pipeline import PipelineContext
from utils.config import PALETTE, RISK_ORDER
from utils.helpers import format_currency


def render_suspicious_accounts(ctx: PipelineContext) -> None:
    """Render searchable suspicious accounts table and SHAP/feature attribution dossier."""
    render_page_header(
        title="Suspicious Accounts",
        subtitle="Sortable risk register with explainable feature attributions, lifecycle traces, and rule evidence.",
        context_items=[
            ("Total Accounts", f"{len(ctx.scored_accounts)}"),
            ("Critical/High", f"{int((ctx.scored_accounts['risk_score'] >= 58.0).sum())}"),
            ("Attribution", str(ctx.scored_accounts['ml_explanation_method'].iloc[0]) if not ctx.scored_accounts.empty else "N/A"),
        ],
    )

    df = ctx.scored_accounts
    if df.empty:
        st.info("No account analysis results available.")
        return

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        query = st.text_input("Search Account ID or Reason", placeholder="e.g. MULE, CYC, LAY, or keyword...")
    with c2:
        cats = st.multiselect("Risk Category", options=RISK_ORDER, default=["Critical", "High", "Medium", "Low"])
    with c3:
        min_risk = st.slider("Minimum Risk Score", 0, 100, 0)

    filtered = df[df["risk_category"].isin(cats) & (df["risk_score"] >= min_risk)].copy()
    if query.strip():
        q = query.strip().lower()
        filtered = filtered[
            filtered["account_id"].str.lower().str.contains(q)
            | filtered["risk_explanation"].str.lower().str.contains(q)
            | filtered["lifecycle_stage"].str.lower().str.contains(q)
        ]

    disp = filtered[
        [
            "account_id",
            "risk_score",
            "risk_category",
            "ml_anomaly_score",
            "taint_percentage",
            "lifecycle_stage",
            "unique_counterparties",
            "total_volume",
            "risk_explanation",
        ]
    ].rename(
        columns={
            "account_id": "Account ID",
            "risk_score": "Risk Score",
            "risk_category": "Category",
            "ml_anomaly_score": "Anomaly Score",
            "taint_percentage": "Taint %",
            "lifecycle_stage": "Lifecycle Stage",
            "unique_counterparties": "Counterparties",
            "total_volume": "Total Volume",
            "risk_explanation": "Main Detection Reasons",
        }
    )
    render_styled_table(disp, height=340)

    render_section_label("Individual Account Forensic Dossier")
    acct_choices = filtered["account_id"].tolist() if not filtered.empty else df["account_id"].tolist()
    default_idx = 0
    if st.session_state.get("selected_account") in acct_choices:
        default_idx = acct_choices.index(st.session_state["selected_account"])

    chosen = st.selectbox("Select Account to Investigate", options=acct_choices, index=default_idx)
    st.session_state["selected_account"] = chosen
    row = df[df["account_id"] == chosen].iloc[0]

    badge = risk_badge_html(str(row["risk_category"]), f"{row['risk_category']} · Score {row['risk_score']:.1f}")
    st.markdown(
        f"""
        <div class="mn-panel">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span class="mn-card-title" style="font-size:1.1rem;">{chosen}</span>
                {badge}
            </div>
            <div class="mn-card-meta">
                Community <span class="mn-mono">{row['community_id']}</span> ·
                Primary Bank <strong>{row['primary_bank']}</strong> ·
                Lifecycle <span class="mn-mono">{row['lifecycle_stage']}</span>
                ({row['lifecycle_trace']})
            </div>
            <div class="mn-card-meta" style="margin-top:0.45rem;">
                <strong>Lifecycle Reason:</strong> {row.get('lifecycle_summary', '')}<br>
                <strong>Last Activity:</strong> <span class="mn-mono">{row.get('last_tx_date', 'N/A')}</span>
                (<span class="mn-mono">{float(row.get('days_since_last_activity', 0.0)):.1f}d</span> before cutoff ·
                In/Out: <span class="mn-mono">{int(row.get('lifecycle_in_count', row['tx_in_count']))} in / {int(row.get('lifecycle_out_count', row['tx_out_count']))} out</span>)
            </div>
            <div style="margin-top:0.6rem; font-size:0.86rem;">
                <strong>Assessment Summary:</strong> {row['risk_explanation']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.2, 1.0], gap="large")
    with left:
        drivers = row["ml_top_drivers"] if isinstance(row["ml_top_drivers"], list) else []
        if drivers:
            drv_df = pd.DataFrame(drivers).iloc[::-1]
            fig_shap = go.Figure(
                go.Bar(
                    x=drv_df["attribution"],
                    y=drv_df["label"],
                    orientation="h",
                    marker_color=[
                        PALETTE["risk_critical"] if v > 0 else PALETTE["accent_primary"]
                        for v in drv_df["attribution"]
                    ],
                    text=[f"{s:.1f}% share" for s in drv_df["share_pct"]],
                    textposition="auto",
                )
            )
            apply_editorial_plotly_layout(
                fig_shap,
                title=f"Feature Attribution ({row['ml_explanation_method']})",
                height=310,
                show_legend=False,
            )
            fig_shap.update_xaxes(title_text="Attribution Impact on Anomaly Score")
            st.plotly_chart(fig_shap, width='stretch')

    with right:
        st.markdown("**Score Component Breakdown**")
        comp_df = pd.DataFrame(
            [
                {"Signal Component": "Direct Behavioral Evidence Score", "Value": f"{row['base_risk_score']:.1f} / 100"},
                {"Signal Component": "Propagated Network Exposure", "Value": f"+{row['network_propagation_delta']:.1f}"},
                {"Signal Component": "Rule Engine Score", "Value": f"{row['rule_score']:.1f} / 100"},
                {"Signal Component": "Isolation Forest Anomaly", "Value": f"{row['ml_anomaly_score']:.1f} / 100"},
                {"Signal Component": "Attribution Method", "Value": str(row['ml_explanation_method'])},
                {"Signal Component": "Betweenness Centrality", "Value": f"{row['betweenness_centrality']:.4f}"},
                {"Signal Component": "Circular Cycle / Multi-Hop", "Value": f"{int(row['cycle_count'])} cycles / {int(row['multihop_chain_count'])} chains"},
                {"Signal Component": "Rapid Pass-Through (FIFO)", "Value": f"{row['rapid_passthrough_ratio']:.1%} (avg hold {row['avg_holding_time_hours']:.1f}h)"},
                {"Signal Component": "Mixed Taint vs Clean Funds", "Value": f"{row['taint_percentage']:.1f}% tainted ({format_currency(row['tainted_in_amount'])} tainted vs {format_currency(float(row.get('legitimate_in_amount', 0.0)) + float(row.get('opening_clean_balance', 0.0)))} clean)"},
            ]
        )
        render_styled_table(comp_df, height=310)
