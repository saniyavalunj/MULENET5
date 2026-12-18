"""Page 9: Simulation Lab (Freeze Disruption, Counterfactuals, Multi-Bank & Evaluation)."""

from __future__ import annotations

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
from modules.counterfactual import run_counterfactual_analysis
from modules.evaluation import evaluate_detection_ablation
from modules.freeze_simulator import simulate_account_freeze
from modules.graph_builder import build_transaction_graph
from modules.multi_bank import run_multi_bank_simulation
from modules.pipeline import PipelineContext
from utils.config import PALETTE
from utils.helpers import format_currency


def render_simulation_lab(ctx: PipelineContext) -> None:
    """Render the 4 interactive simulation and benchmark validation modules."""
    render_page_header(
        title="Simulation Lab",
        subtitle="Test hypothetical disruption interventions, counterfactual behavioral probes, multi-bank visibility gains, and ablation benchmarks.",
        context_items=[
            ("Dataset", ctx.dataset_name),
            ("Ground Truth", "Loaded" if ctx.ground_truth_df is not None else "Not attached"),
        ],
    )

    if ctx.scored_accounts.empty or ctx.clean_df.empty:
        st.info("No processed network data available.")
        return

    tab_freeze, tab_cf, tab_mb, tab_eval = st.tabs(
        [
            "Freeze / Disruption Simulator",
            "Counterfactual Explanations",
            "Multi-Bank Intelligence",
            "Ablation & Evaluation",
        ]
    )

    # 1. FREEZE / NETWORK DISRUPTION SIMULATOR
    with tab_freeze:
        st.markdown(
            '<div class="mn-disclaimer">Simulation Only: This what-if model estimates hypothetical flow disruption '
            'using max-flow / min-cut analysis. It never initiates banking restrictions, and alternative routes may remain.</div>',
            unsafe_allow_html=True,
        )

        cand_accounts = ctx.scored_accounts[ctx.scored_accounts["risk_score"] >= 35.0]["account_id"].tolist()
        if not cand_accounts:
            cand_accounts = ctx.scored_accounts["account_id"].head(15).tolist()

        # Timing-aware freeze timestamp selector (transactions <= freeze_ts already settled)
        ts_sorted = ctx.clean_df["transaction_timestamp"].sort_values().reset_index(drop=True)
        t_choices = pd.date_range(start=ts_sorted.iloc[0], end=ts_sorted.iloc[-1], periods=12)
        default_freeze_idx = min(3, len(t_choices) - 2) if len(t_choices) >= 3 else 0
        freeze_ts_idx = st.select_slider(
            "Simulated Freeze Effective Timestamp (Prior Transactions Already Settled)",
            options=list(range(len(t_choices))),
            value=default_freeze_idx,
            format_func=lambda i: t_choices[i].strftime("%Y-%m-%d %H:%M"),
        )
        freeze_ts = pd.Timestamp(t_choices[freeze_ts_idx])

        # Run initial baseline at selected freeze timestamp to get recommended choke points
        base_probe = simulate_account_freeze(
            ctx.graph,
            ctx.scored_accounts,
            restricted_accounts=[],
            df=ctx.clean_df,
            freeze_timestamp=freeze_ts,
        )
        top_choke = [r["account_id"] for r in base_probe.recommended_chokepoints[:3]]

        c1, c2 = st.columns([2.2, 1.0])
        with c1:
            selected_freeze = st.multiselect(
                "Select Accounts to Hypothetically Restrict",
                options=ctx.scored_accounts["account_id"].tolist(),
                default=[a for a in top_choke if a in ctx.scored_accounts["account_id"].values],
            )
        with c2:
            st.markdown("**Top Greedy Choke-Points (Post-Freeze)**")
            if base_probe.recommended_chokepoints:
                choke_df = pd.DataFrame(base_probe.recommended_chokepoints).rename(
                    columns={
                        "account_id": "Account",
                        "single_freeze_flow_drop": "Flow Drop",
                        "single_freeze_drop_pct": "Drop %",
                    }
                )
                render_styled_table(choke_df, height=165)

        sim_res = simulate_account_freeze(
            ctx.graph,
            ctx.scored_accounts,
            restricted_accounts=selected_freeze,
            df=ctx.clean_df,
            freeze_timestamp=freeze_ts,
        )

        render_kpi_strip(
            [
                ("Already Moved (Pre-Freeze)", format_currency(sim_res.already_moved_flow), f"{sim_res.pre_freeze_tx_count} tx settled before {freeze_ts.strftime('%m-%d %H:%M')} (not preventable)"),
                ("Post-Freeze Baseline Max Flow", format_currency(sim_res.baseline_max_flow), f"{sim_res.baseline_reachable_paths} chronological path(s)"),
                ("Post-Freeze Residual Max Flow", format_currency(sim_res.post_freeze_max_flow), f"{sim_res.remaining_reachable_paths} remaining path(s)"),
                ("Theoretical Preventable Flow", format_currency(sim_res.disrupted_flow_amount), f"{sim_res.disruption_pct:.1f}% post-freeze reduction (sim only)"),
            ]
        )

        # Before vs After Network Visualization strictly on post-freeze flows
        post_df_viz = ctx.clean_df[ctx.clean_df["transaction_timestamp"] > freeze_ts]
        post_G_viz = build_transaction_graph(post_df_viz)
        susp_nodes = (set(ctx.scored_accounts[ctx.scored_accounts["risk_score"] >= 45.0]["account_id"].tolist()) | set(sim_res.source_accounts) | set(sim_res.sink_accounts)) & set(post_G_viz.nodes())
        sub_before = post_G_viz.subgraph(susp_nodes).copy()
        sub_after = sub_before.subgraph([n for n in sub_before.nodes() if n not in set(selected_freeze)]).copy()
        shared_pos = compute_clustered_layout(sub_before)

        role_lookup = {}
        for n in sub_before.nodes():
            if n in set(selected_freeze):
                role_lookup[n] = "Targeted Choke Point (Restricted in Sim)"
            elif n in set(sim_res.source_accounts):
                role_lookup[n] = "Suspicious Source"
            elif n in set(sim_res.sink_accounts):
                role_lookup[n] = "Cashout / Sink"
            else:
                role_lookup[n] = "Active Intermediary"

        plot_cfg = {
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
        }

        g_before, g_after = st.columns(2, gap="medium")
        with g_before:
            fig_b, _ = build_interactive_network_figure(
                sub_before,
                ctx.scored_accounts,
                pos=shared_pos,
                highlighted_nodes=set(selected_freeze),
                node_roles=role_lookup,
                show_all_labels=True,
                height=470,
                title="Before Simulation (Diamonds = Target Choke Points)",
            )
            st.plotly_chart(fig_b, width='stretch', config=plot_cfg)
        with g_after:
            fig_a, _ = build_interactive_network_figure(
                sub_after,
                ctx.scored_accounts,
                pos=shared_pos,
                node_roles=role_lookup,
                show_all_labels=True,
                height=470,
                title="After Hypothetical Restriction (Choke Points Removed)",
            )
            st.plotly_chart(fig_a, width='stretch', config=plot_cfg)

        st.markdown(
            f"""
            <div class="mn-panel" style="padding:0.65rem 1rem; display:flex; flex-wrap:wrap; gap:1.15rem; align-items:center; font-size:0.82rem;">
                <strong style="color:#1E3A8A;">Graph Legend:</strong>
                <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{PALETTE['risk_critical']};margin-right:5px;vertical-align:middle;"></span>Critical Risk</span>
                <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{PALETTE['risk_high']};margin-right:5px;vertical-align:middle;"></span>High Risk</span>
                <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{PALETTE['risk_medium']};margin-right:5px;vertical-align:middle;"></span>Medium Risk</span>
                <span><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{PALETTE['risk_low']};margin-right:5px;vertical-align:middle;"></span>Low / Normal</span>
                <span><span style="display:inline-block;width:11px;height:11px;transform:rotate(45deg);border:2px solid #0F172A;background:#EA580C;margin-right:6px;vertical-align:middle;"></span>Targeted Choke Point</span>
                <span><span style="display:inline-block;width:18px;height:3px;background:#64748B;margin-right:5px;vertical-align:middle;"></span>Active Flow</span>
                <span><span style="display:inline-block;width:18px;height:3px;background:#DC2626;margin-right:5px;vertical-align:middle;"></span>Disrupted / Choke-Point Path</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if sim_res.alternative_routes:
            render_section_label("Remaining Alternative Bypass Routes")
            for r in sim_res.alternative_routes:
                st.code(" -> ".join(r), language=None)
        else:
            st.success("No reachable source-to-sink paths remain in the analyzed suspicious subgraph under this simulation.")

    # 2. COUNTERFACTUAL EXPLANATIONS
    with tab_cf:
        st.markdown(
            '<div class="mn-disclaimer">Hypothetical Probe Disclaimer: Counterfactuals demonstrate how the risk engine '
            'responds to feature changes. Changing one feature hypothetically does not prove real-world legitimacy.</div>',
            unsafe_allow_html=True,
        )

        acct_opts = ctx.scored_accounts["account_id"].tolist()
        default_i = 0
        if st.session_state.get("selected_account") in acct_opts:
            default_i = acct_opts.index(st.session_state["selected_account"])
        cf_acct = st.selectbox("Target Account for Counterfactual Probe", options=acct_opts, index=default_i)
        cur_row = ctx.scored_accounts[ctx.scored_accounts["account_id"] == cf_acct].iloc[0]

        st.markdown(
            f"**Current Assessment:** `{cf_acct}` — Risk Score `{cur_row['risk_score']:.1f}` (`{cur_row['risk_category']}`), "
            f"ML Anomaly `{cur_row['ml_anomaly_score']:.1f}`, Avg Hold `{cur_row['avg_holding_time_hours']:.1f}h`, "
            f"Pass-Through `{cur_row['rapid_passthrough_ratio']:.0%}`, Cycles `{int(cur_row['cycle_count'])}`"
        )

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            cf_hold = st.slider("Hypothetical Holding Time (h)", 0.5, 72.0, min(72.0, float(cur_row["avg_holding_time_hours"])))
        with p2:
            cf_pass = st.slider("Hypothetical Pass-Through Ratio", 0.0, 1.0, float(cur_row["rapid_passthrough_ratio"]))
        with p3:
            cf_cyc = st.number_input("Hypothetical Cycle Count", 0, 5, int(cur_row["cycle_count"]))
        with p4:
            cf_burst = st.slider("Hypothetical Burstiness", 0.0, 1.0, float(cur_row["burstiness_score"]))

        cf_results = run_counterfactual_analysis(
            cf_acct,
            ctx.scored_accounts,
            ctx.ml_artifacts,
            custom_overrides={
                "avg_holding_time_hours": cf_hold,
                "rapid_passthrough_ratio": cf_pass,
                "cycle_count": int(cf_cyc),
                "burstiness_score": cf_burst,
            },
        )
        if cf_results:
            cf_df = pd.DataFrame(
                [
                    {
                        "Scenario": r.scenario_name,
                        "Original Score": r.original_risk_score,
                        "Counterfactual Score": r.counterfactual_risk_score,
                        "Delta": r.score_delta,
                        "Original Level": r.original_category,
                        "New Level": r.counterfactual_category,
                        "Description": r.description,
                    }
                    for r in cf_results
                ]
            )
            render_styled_table(cf_df, wrap_columns={"Description", "Scenario"})

    # 3. SIMULATED MULTI-BANK INTELLIGENCE
    with tab_mb:
        st.markdown(
            '<div class="mn-disclaimer">Simulated Multi-Bank Environment: Compares isolated per-bank visibility against '
            'combined network intelligence across Bank A, Bank B, and Bank C. No cryptographic MPC protocol is claimed.</div>',
            unsafe_allow_html=True,
        )

        mb_thr = st.slider("Flagging Threshold for Multi-Bank Comparison", 40.0, 75.0, 55.0, 5.0)
        mb_res = run_multi_bank_simulation(
            ctx.clean_df,
            ctx.scored_accounts,
            federated_cycles_count=len(ctx.cycles),
            federated_chains_count=len(ctx.chains),
            risk_threshold=mb_thr,
            ground_truth_df=ctx.ground_truth_df,
        )

        render_kpi_strip(
            [
                ("Cross-Bank Transactions", f"{mb_res.cross_bank_tx_count:,}", "Transactions spanning 2+ banks"),
                ("Siloed Union Flagged", f"{len(mb_res.union_silo_flagged)}", "Accounts caught by any single bank"),
                ("Combined Network Flagged", f"{len(mb_res.federated_flagged)}", f"+{len(mb_res.newly_discovered_accounts)} uncovered via collaboration"),
                ("Cycles: Silo vs Combined", f"{mb_res.silo_cycles_total} vs {mb_res.federated_cycles_total}", f"Chains: {mb_res.silo_chains_total} vs {mb_res.federated_chains_total}"),
            ]
        )

        silo_df = pd.DataFrame(
            [
                {
                    "Institution": s.bank_name,
                    "Visible Transactions": s.visible_tx_count,
                    "Visible Accounts": s.visible_accounts,
                    "Cycles Detected Solo": s.cycles_detected,
                    "Chains Detected Solo": s.chains_detected,
                    "Flagged Accounts Solo": len(s.flagged_accounts),
                }
                for s in mb_res.silo_results
            ]
        )
        c_left, c_right = st.columns([1.2, 1.0], gap="large")
        with c_left:
            st.markdown("**Scenario 1: Isolated Institution Detection**")
            render_styled_table(silo_df)
            if mb_res.newly_discovered_accounts:
                st.markdown("**Accounts Missed by Every Siloed Bank, Uncovered Together:**")
                st.write(", ".join(f"`{a}`" for a in mb_res.newly_discovered_accounts))
        with c_right:
            if mb_res.recall_comparison:
                rec_items = list(mb_res.recall_comparison.items())
                fig_mb = go.Figure(
                    go.Bar(
                        x=[k for k, _ in rec_items],
                        y=[v * 100 for _, v in rec_items],
                        marker_color=[
                            "#93C5FD" if "Combined" not in k else PALETTE["accent_primary"]
                            for k, _ in rec_items
                        ],
                        text=[f"{v:.1%}" for _, v in rec_items],
                        textposition="outside",
                        textfont=dict(family="IBM Plex Mono, monospace", size=11, color="#0F172A"),
                    )
                )
                apply_editorial_plotly_layout(fig_mb, title="Detection Recall: Siloed vs Combined (%)", height=320, show_legend=False)
                fig_mb.update_yaxes(range=[0, 114])
                st.plotly_chart(fig_mb, width='stretch')

    # 4. ABLATION & EVALUATION
    with tab_eval:
        render_section_label("Model Ablation & Benchmark Evaluation")
        if ctx.ground_truth_df is None or ctx.ground_truth_df.empty:
            st.info(
                "No ground-truth label file is attached to the current dataset. Load the Built-In Sample Dataset or "
                "Synthetic Benchmark Dataset on the Data Upload page to compute Precision, Recall, F1, PR-AUC, and FPR."
            )
        else:
            eval_df, eval_sum = evaluate_detection_ablation(
                ctx.clean_df, ctx.scored_accounts, ctx.ground_truth_df, threshold=55.0
            )
            st.markdown(f'<div class="mn-disclaimer">{eval_sum.get("disclaimer", "")}</div>', unsafe_allow_html=True)
            render_kpi_strip(
                [
                    ("Labelled Accounts", f"{eval_sum['total_labelled_accounts']}", f"{eval_sum['true_mules_count']} mules · {eval_sum['true_normal_count']} benign"),
                    ("Median Detection Delay", f"{eval_sum['median_detection_delay_hours']:.1f} h", "From first tx to burst trigger"),
                    ("XGBoost Holdout", "Chronological Split", eval_sum["xgboost_split_note"]),
                    ("Best Paradigm", "MULENET5", "Network + Temporal + ML + Lifecycle"),
                ]
            )
            render_styled_table(eval_df)

            if not eval_df.empty:
                fig_ab = go.Figure()
                fig_ab.add_trace(go.Bar(name="Precision", x=eval_df["model"], y=eval_df["precision"], marker_color="#93C5FD"))
                fig_ab.add_trace(go.Bar(name="Recall", x=eval_df["model"], y=eval_df["recall"], marker_color=PALETTE["accent_primary"]))
                fig_ab.add_trace(go.Bar(name="F1-Score", x=eval_df["model"], y=eval_df["f1_score"], marker_color="#1E3A8A"))
                fig_ab.update_layout(barmode="group")
                apply_editorial_plotly_layout(fig_ab, title="Ablation Comparison Across Detection Paradigms", height=360)
                fig_ab.update_yaxes(range=[0, 1.12])
                st.plotly_chart(fig_ab, width='stretch')
