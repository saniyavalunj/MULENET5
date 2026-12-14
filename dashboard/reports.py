"""Page 10: Investigation Reports & Export Center (PDF, CSV, JSON)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from dashboard.styles import render_kpi_strip, render_page_header, render_section_label
from modules.pipeline import PipelineContext
from utils.helpers import format_currency, format_timestamp


def _pdf_safe(text: object) -> str:
    """Sanitize Unicode characters (e.g., rupee symbol) into Latin-1 safe text for standard PDF fonts."""
    s = str(text) if text is not None else ""
    return (
        s.replace("₹", "INR ")
        .replace("—", "-")
        .replace("–", "-")
        .replace("·", "|")
        .replace("→", "->")
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


def build_executive_pdf_bytes(ctx: PipelineContext) -> bytes:
    """Generate a clean institutional PDF investigation report using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _pdf_safe("MULENET5 - FINANCIAL NETWORK INTELLIGENCE REPORT"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(0, 6, _pdf_safe(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Dataset: {ctx.dataset_name}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, _pdf_safe(f"Observation Window: {ctx.preprocessing.report.date_min} to {ctx.preprocessing.report.date_max}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Executive Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    scored = ctx.scored_accounts
    high_crit = int((scored["risk_score"] >= 58.0).sum()) if not scored.empty else 0
    lines = [
        f"Accounts Analysed: {len(scored)}",
        f"Transactions Processed: {len(ctx.clean_df)}",
        f"Total Volume: {format_currency(ctx.preprocessing.report.total_volume)}",
        f"High/Critical Accounts Flagged: {high_crit}",
        f"Chronological Circular Cycles Detected: {len(ctx.cycles)}",
        f"Multi-Hop Layering Chains Detected: {len(ctx.chains)}",
        f"Consolidated Investigation Cases: {len(ctx.cases)}",
    ]
    for ln_txt in lines:
        pdf.cell(0, 6, _pdf_safe(ln_txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Consolidated Investigation Cases", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    for c in ctx.cases[:10]:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 6, _pdf_safe(f"{c.case_id} | {c.title} | Risk: {c.risk_score:.1f} ({c.risk_level}) | Status: {c.status}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(
            0,
            5,
            _pdf_safe(
                f"Accounts ({c.account_count}): {', '.join(c.accounts[:8])} | "
                f"Volume: {format_currency(c.total_volume)} | Rationale: {c.grouping_explanation}"
            ),
        )
        pdf.ln(1.5)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Top Flagged Accounts", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8.8)
    for row in scored.head(15).itertuples(index=False):
        pdf.multi_cell(
            0,
            5,
            _pdf_safe(
                f"{row.account_id} | Score: {row.risk_score:.1f} ({row.risk_category}) | "
                f"Stage: {row.lifecycle_stage} | Taint: {row.taint_percentage:.1f}% | "
                f"Reason: {row.risk_explanation}"
            ),
        )
        pdf.ln(1)

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.multi_cell(
        0,
        4.5,
        "Disclaimer: Risk scores, taint estimates, and anomaly attributions indicate investigation priority "
        "and analytical leads; they are not definitive accusations of criminal activity.",
    )
    return bytes(pdf.output())


def render_reports(ctx: PipelineContext) -> None:
    """Render export center for account, network, case, and path reports."""
    render_page_header(
        title="Reports & Exports",
        subtitle="Generate structured PDF, CSV, and JSON investigation deliverables from live computed results.",
        context_items=[
            ("Dataset", ctx.dataset_name),
            ("Cases", f"{len(ctx.cases)}"),
            ("Accounts", f"{len(ctx.scored_accounts)}"),
        ],
    )

    if ctx.scored_accounts.empty:
        st.info("No processed results to export.")
        return

    render_kpi_strip(
        [
            ("Flagged Accounts", f"{int((ctx.scored_accounts['risk_score'] >= 45.0).sum())}", "Ready for CSV/PDF export"),
            ("Investigation Cases", f"{len(ctx.cases)}", "Includes grouping rationale"),
            ("Circular & Chain Paths", f"{len(ctx.cycles) + len(ctx.chains)}", "Full path audit trail"),
            ("Tainted Transfers", f"{len(ctx.taint_result.tainted_flows_df)}", "Chronological taint ledger"),
        ]
    )

    render_section_label("Downloadable Investigation Packages")
    c1, c2 = st.columns(2, gap="large")

    with c1:
        pdf_bytes = build_executive_pdf_bytes(ctx)
        st.download_button(
            "Download Executive Network Intelligence Report (PDF)",
            data=pdf_bytes,
            file_name="MULENET5_Executive_Report.pdf",
            mime="application/pdf",
            type="primary",
            width='stretch',
        )

        acct_export = ctx.scored_accounts.drop(columns=["ml_top_drivers", "rule_reasons", "connected_suspicious_accounts"], errors="ignore")
        st.download_button(
            "Download Account Risk Register (CSV)",
            data=acct_export.to_csv(index=False).encode("utf-8"),
            file_name="MULENET5_Account_Risk_Register.csv",
            mime="text/csv",
            width='stretch',
        )

        if not ctx.taint_result.tainted_flows_df.empty:
            st.download_button(
                "Download Tainted Money-Flow Ledger (CSV)",
                data=ctx.taint_result.tainted_flows_df.to_csv(index=False).encode("utf-8"),
                file_name="MULENET5_Tainted_Flows.csv",
                mime="text/csv",
                width='stretch',
            )

    with c2:
        cases_payload = [
            {
                "case_id": c.case_id,
                "title": c.title,
                "risk_score": c.risk_score,
                "risk_level": c.risk_level,
                "status": c.status,
                "accounts": c.accounts,
                "total_volume": c.total_volume,
                "patterns": c.primary_patterns,
                "paths": c.suspicious_paths,
                "earliest": format_timestamp(c.earliest_timestamp),
                "latest": format_timestamp(c.latest_timestamp),
                "grouping_explanation": c.grouping_explanation,
            }
            for c in ctx.cases
        ]
        st.download_button(
            "Download Investigation Cases Summary (JSON)",
            data=json.dumps(cases_payload, indent=2).encode("utf-8"),
            file_name="MULENET5_Investigation_Cases.json",
            mime="application/json",
            width='stretch',
        )

        path_rows = []
        for cyc in ctx.cycles:
            path_rows.append(
                {
                    "pattern_id": cyc.cycle_id,
                    "pattern_type": "Circular Cycle",
                    "path": " -> ".join(cyc.accounts + [cyc.accounts[0]]),
                    "hops": cyc.cycle_length,
                    "volume": cyc.total_cycle_volume,
                    "duration_hours": cyc.duration_hours,
                    "label": cyc.suspicion_label,
                }
            )
        for ch in ctx.chains:
            path_rows.append(
                {
                    "pattern_id": ch.chain_id,
                    "pattern_type": "Multi-Hop Layering",
                    "path": " -> ".join(ch.path),
                    "hops": ch.hop_count,
                    "volume": ch.start_amount,
                    "duration_hours": ch.duration_hours,
                    "label": "Rapid Multi-Hop Chain",
                }
            )
        if path_rows:
            st.download_button(
                "Download Suspicious Transaction Paths (CSV)",
                data=pd.DataFrame(path_rows).to_csv(index=False).encode("utf-8"),
                file_name="MULENET5_Suspicious_Paths.csv",
                mime="text/csv",
                width='stretch',
            )

    render_section_label("Single-Account Investigation Report Preview")
    sel = st.selectbox("Choose Account", options=ctx.scored_accounts["account_id"].tolist())
    r = ctx.scored_accounts[ctx.scored_accounts["account_id"] == sel].iloc[0]
    md_dossier = (
        f"# MULENET5 Account Investigation Dossier: {sel}\n\n"
        f"- **Risk Score:** {r['risk_score']:.1f} ({r['risk_category']})\n"
        f"- **ML Anomaly Score:** {r['ml_anomaly_score']:.1f}\n"
        f"- **Taint Exposure:** {r['taint_percentage']:.1f}% ({format_currency(r['tainted_in_amount'])})\n"
        f"- **Lifecycle Stage:** {r['lifecycle_stage']} ({r['lifecycle_trace']})\n"
        f"- **Community:** {r['community_id']} | **Primary Bank:** {r['primary_bank']}\n"
        f"- **Total Inflow / Outflow:** {format_currency(r['total_in'])} / {format_currency(r['total_out'])}\n"
        f"- **Detection Rationale:** {r['risk_explanation']}\n"
    )
    st.code(md_dossier, language="markdown")
    st.download_button(
        f"Download {sel} Dossier (Markdown)",
        data=md_dossier.encode("utf-8"),
        file_name=f"MULENET5_Dossier_{sel}.md",
        mime="text/markdown",
    )
