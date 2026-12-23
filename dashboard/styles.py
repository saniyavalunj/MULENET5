"""Blue & White institutional forensic design system, styled tables, and Plotly helpers."""

from __future__ import annotations

import html
from typing import Iterable, Optional, Set

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.config import PALETTE, RISK_COLORS


# Pill badge color schemes (text, background, border)
_RISK_PILL_STYLES = {
    "Critical": ("#B91C1C", "#FEE2E2", "#FECACA"),
    "High": ("#C2410C", "#FFEDD5", "#FED7AA"),
    "Medium": ("#B45309", "#FEF3C7", "#FDE68A"),
    "Low": ("#15803D", "#DCFCE7", "#BBF7D0"),
}

_LIFECYCLE_PILL_STYLES = {
    "ABANDONED": ("#B91C1C", "#FEE2E2", "#FECACA"),
    "BURST": ("#C2410C", "#FFEDD5", "#FED7AA"),
    "ACTIVATED": ("#B45309", "#FEF3C7", "#FDE68A"),
    "DORMANT": ("#475569", "#F1F5F9", "#CBD5E1"),
    "STEADY": ("#1D4ED8", "#EFF6FF", "#BFDBFE"),
}

_STATUS_PILL_STYLES = {
    "Open": ("#1D4ED8", "#EFF6FF", "#BFDBFE"),
    "In Review": ("#B45309", "#FEF3C7", "#FDE68A"),
    "Escalated": ("#B91C1C", "#FEE2E2", "#FECACA"),
    "Closed - Confirmed Mule": ("#7C2D12", "#FFEDD5", "#FED7AA"),
    "Closed - False Positive": ("#15803D", "#DCFCE7", "#BBF7D0"),
    "Pending Review": ("#334155", "#F1F5F9", "#CBD5E1"),
    "Freeze Approved (Simulated)": ("#B91C1C", "#FEE2E2", "#FECACA"),
}


def inject_custom_css() -> None:
    """Inject high-contrast Blue & White institutional forensic CSS across Streamlit."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --bg-main: {PALETTE['bg_main']};
            --surface: {PALETTE['surface']};
            --text-primary: {PALETTE['text_primary']};
            --text-secondary: {PALETTE['text_secondary']};
            --accent-primary: {PALETTE['accent_primary']};
            --accent-secondary: {PALETTE['accent_secondary']};
            --navy-dark: {PALETTE['navy_dark']};
            --table-header: {PALETTE['table_header']};
            --border: {PALETTE['border']};
            --risk-critical: {PALETTE['risk_critical']};
            --risk-high: {PALETTE['risk_high']};
            --risk-medium: {PALETTE['risk_medium']};
            --risk-low: {PALETTE['risk_low']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {PALETTE['text_primary']};
        }}

        /* Main application canvas: unmistakable soft blue gradient */
        html, body,
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        section.main,
        .main {{
            background: linear-gradient(180deg, #DBEAFE 0%, #EFF6FF 100%) !important;
            background-color: #DBEAFE !important;
            background-attachment: fixed !important;
            color: {PALETTE['text_primary']} !important;
        }}

        /* Top header bar: seamlessly match soft blue background */
        header[data-testid="stHeader"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {{
            background: #DBEAFE !important;
            background-color: #DBEAFE !important;
            border-bottom: 1px solid #BFDBFE !important;
            color: #0F172A !important;
            box-shadow: none !important;
        }}

        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] svg {{
            color: #0F172A !important;
            fill: #0F172A !important;
        }}

        /* Generous top padding so page title never clips behind top header bar */
        .block-container,
        .stMainBlockContainer,
        [data-testid="stMainBlockContainer"],
        section.main > div.block-container {{
            padding-top: 5.0rem !important;
            padding-bottom: 2.75rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            max-width: 1460px;
        }}

        h1, h2, h3, h4, .mn-heading {{
            font-family: 'DM Sans', 'Inter', sans-serif !important;
            color: {PALETTE['text_primary']} !important;
            letter-spacing: -0.02em;
        }}

        /* High-contrast page titles & subtitles */
        .mn-page-title {{
            font-family: 'DM Sans', sans-serif;
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.025em;
            line-height: 1.25;
        }}

        .mn-page-subtitle {{
            font-size: 0.94rem;
            font-weight: 400;
            color: #334155;
            margin: 0 0 1.05rem 0;
        }}

        .mn-context-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 1.35rem;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            color: #1E293B;
            background: #FFFFFF;
            padding: 0.55rem 0.9rem;
            border: 1px solid {PALETTE['border']};
            border-radius: 6px;
            box-shadow: 0 1px 4px rgba(15, 41, 74, 0.04);
            margin-bottom: 1.25rem;
        }}

        .mn-context-bar strong {{
            color: #1E3A8A;
        }}

        .mn-section-label {{
            font-family: 'DM Sans', sans-serif;
            font-size: 0.84rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #1E3A8A;
            margin: 1.35rem 0 0.7rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid {PALETTE['border']};
        }}

        /* KPI cards */
        .mn-kpi-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.95rem;
            margin-bottom: 1.3rem;
        }}

        .mn-kpi-cell {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-top: 3px solid {PALETTE['accent_primary']};
            border-radius: 8px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 41, 74, 0.05);
        }}

        .mn-kpi-label {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #334155;
            margin-bottom: 0.35rem;
            font-weight: 700;
        }}

        .mn-kpi-value {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.58rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }}

        .mn-kpi-note {{
            font-size: 0.77rem;
            color: #475569;
            margin-top: 0.3rem;
        }}

        /* Panels & Case cards */
        .mn-panel {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 2px 8px rgba(15, 41, 74, 0.05);
            color: #0F172A;
        }}

        .mn-card-title {{
            font-family: 'IBM Plex Mono', monospace;
            font-weight: 700;
            font-size: 0.86rem;
            color: #0F172A !important;
        }}

        .mn-card-meta {{
            font-size: 0.8rem;
            color: #334155 !important;
            margin-top: 0.32rem;
        }}

        .mn-mono {{
            font-family: 'IBM Plex Mono', monospace;
        }}

        .mn-badge {{
            display: inline-block;
            padding: 0.16rem 0.56rem;
            border-radius: 9999px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            border: 1px solid transparent;
            white-space: nowrap;
        }}

        .mn-disclaimer {{
            background: #EFF6FF;
            border-left: 4px solid {PALETTE['accent_primary']};
            border-top: 1px solid {PALETTE['border']};
            border-right: 1px solid {PALETTE['border']};
            border-bottom: 1px solid {PALETTE['border']};
            padding: 0.7rem 0.95rem;
            font-size: 0.84rem;
            color: #1E293B;
            border-radius: 6px;
            margin: 0.65rem 0 1rem 0;
        }}

        /* Crisp White Sidebar with high-contrast dark navy text & royal blue active highlight */
        section[data-testid="stSidebar"],
        [data-testid="stSidebar"],
        [data-testid="stSidebarContent"],
        [data-testid="stSidebarUserContent"] {{
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
        }}

        section[data-testid="stSidebar"] {{
            border-right: 1px solid #BFDBFE !important;
            box-shadow: 2px 0 10px rgba(15, 41, 74, 0.04);
        }}

        section[data-testid="stSidebar"] .block-container,
        [data-testid="stSidebarUserContent"] {{
            padding-top: 1.5rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}

        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg {{
            color: #0F172A !important;
            fill: #0F172A !important;
        }}

        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] div,
        section[data-testid="stSidebar"] label {{
            color: #0F172A;
        }}

        .mn-brand {{
            font-family: 'DM Sans', sans-serif;
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #1E3A8A !important;
            margin-bottom: 0.15rem;
        }}

        .mn-brand-sub {{
            font-size: 0.77rem;
            font-weight: 500;
            color: #334155 !important;
            margin-bottom: 0.95rem;
            padding-bottom: 0.8rem;
            border-bottom: 1px solid #E2E8F0;
        }}

        .mn-sys-status,
        .mn-sys-status div {{
            color: #334155 !important;
        }}

        .mn-sys-status .mn-mono,
        .mn-sys-status strong {{
            color: #0F172A !important;
        }}

        /* Sidebar radio navigation items: high-contrast dark navy text & royal blue active pill */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.25rem !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background-color: transparent !important;
            border-radius: 6px !important;
            padding: 0.48rem 0.75rem !important;
            margin: 0 !important;
            width: 100% !important;
            border: 1px solid transparent !important;
            transition: background-color 140ms ease, border-color 140ms ease;
            cursor: pointer !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: #EFF6FF !important;
            border-color: #BFDBFE !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label p,
        section[data-testid="stSidebar"] div[role="radiogroup"] label span,
        section[data-testid="stSidebar"] div[role="radiogroup"] label div {{
            color: #0F172A !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            opacity: 1 !important;
        }}

        /* Selected active radio item */
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked),
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {{
            background-color: #2563EB !important;
            border-color: #1D4ED8 !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.22);
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p,
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) span,
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) div,
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] p,
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] span,
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] div {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}

        /* Main area widget labels, markdown text, captions */
        [data-testid="stMain"] label[data-testid="stWidgetLabel"] p,
        [data-testid="stMain"] .stSelectbox label,
        [data-testid="stMain"] .stMultiSelect label,
        [data-testid="stMain"] .stSlider label,
        [data-testid="stMain"] .stTextInput label,
        [data-testid="stMain"] .stNumberInput label,
        [data-testid="stMain"] .stCheckbox label p,
        [data-testid="stMain"] .stTextArea label {{
            color: #0F172A !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
        }}

        [data-testid="stMain"] p,
        [data-testid="stMain"] li {{
            color: #0F172A;
        }}

        [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
            color: #334155 !important;
            font-size: 0.8rem !important;
        }}

        /* Restrained Blue & White buttons */
        .stButton > button,
        .stDownloadButton > button {{
            background-color: {PALETTE['surface']};
            color: #0F172A;
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            font-size: 0.84rem;
            font-weight: 600;
            padding: 0.45rem 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 41, 74, 0.04);
            transition: border-color 120ms ease, background-color 120ms ease;
        }}

        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            border-color: {PALETTE['accent_primary']};
            color: {PALETTE['accent_primary']};
            background-color: #EFF6FF;
        }}

        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {{
            background-color: {PALETTE['accent_primary']} !important;
            color: #FFFFFF !important;
            border-color: {PALETTE['accent_primary']} !important;
        }}

        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover {{
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
            color: #FFFFFF !important;
        }}

        /* Tabs */
        button[data-baseweb="tab"] {{
            font-family: 'Inter', sans-serif;
            font-size: 0.87rem;
            font-weight: 600;
            color: #334155 !important;
        }}

        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {PALETTE['accent_primary']} !important;
            border-bottom-color: {PALETTE['accent_primary']} !important;
        }}

        /* Plotly chart wrapper card */
        [data-testid="stPlotlyChart"] {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            padding: 0.35rem 0.45rem;
            box-shadow: 0 2px 8px rgba(15, 41, 74, 0.05);
        }}

        /* Beautified HTML tables */
        .mn-table-wrap {{
            width: 100%;
            overflow-x: auto;
            overflow-y: auto;
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(15, 41, 74, 0.05);
            margin-bottom: 0.95rem;
        }}

        table.mn-table {{
            width: 100%;
            border-collapse: collapse;
            font-family: 'Inter', sans-serif;
            font-size: 0.83rem;
            color: #0F172A;
        }}

        table.mn-table thead th {{
            background-color: #1E3A8A;
            color: #FFFFFF;
            font-weight: 600;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            text-align: left;
            padding: 0.68rem 0.9rem;
            white-space: nowrap;
            position: sticky;
            top: 0;
            z-index: 2;
            border-bottom: 2px solid #1D4ED8;
        }}

        table.mn-table tbody tr:nth-child(odd) {{
            background-color: #FFFFFF;
        }}

        table.mn-table tbody tr:nth-child(even) {{
            background-color: #EFF6FF;
        }}

        table.mn-table tbody tr:hover {{
            background-color: #DBEAFE !important;
            transition: background-color 100ms ease;
        }}

        table.mn-table tbody td {{
            padding: 0.56rem 0.9rem;
            color: #0F172A;
            border-bottom: 1px solid #E2E8F0;
            vertical-align: middle;
            white-space: nowrap;
        }}

        table.mn-table tbody td.mn-wrap-cell {{
            white-space: normal;
            min-width: 240px;
            line-height: 1.4;
        }}

        table.mn-table tbody td.mn-num-cell {{
            font-family: 'IBM Plex Mono', monospace;
            font-weight: 500;
        }}

        /* Fallback border for any native dataframe */
        [data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            background: {PALETTE['surface']};
        }}

        .stDeployButton {{
            display: none !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    context_items: Optional[list[tuple[str, str]]] = None,
) -> None:
    """Render a consistent high-contrast page title, subtitle, and context bar."""
    st.markdown(
        f'<div class="mn-page-title">{html.escape(title)}</div>'
        f'<div class="mn-page-subtitle">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )
    if context_items:
        spans = "".join(
            f'<span><strong>{html.escape(k)}:</strong> {html.escape(v)}</span>'
            for k, v in context_items
        )
        st.markdown(f'<div class="mn-context-bar">{spans}</div>', unsafe_allow_html=True)


def render_section_label(label: str) -> None:
    """Render an uppercase high-contrast blue section divider."""
    st.markdown(
        f'<div class="mn-section-label">{html.escape(label)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[tuple[str, str, str]]) -> None:
    """Render a 4-column summary metric strip with IBM Plex Mono figures."""
    cards = []
    for label, value, note in items:
        cards.append(
            f'<div class="mn-kpi-cell">'
            f'<div class="mn-kpi-label">{html.escape(label)}</div>'
            f'<div class="mn-kpi-value">{html.escape(value)}</div>'
            f'<div class="mn-kpi-note">{html.escape(note)}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="mn-kpi-strip">{"".join(cards)}</div>', unsafe_allow_html=True)


def risk_badge_html(category: str, text: Optional[str] = None) -> str:
    """Return an inline high-contrast pill badge for risk levels."""
    fg, bg, bdr = _RISK_PILL_STYLES.get(category, ("#334155", "#F1F5F9", "#CBD5E1"))
    label = text if text is not None else category
    return (
        f'<span class="mn-badge" style="color:{fg}; border-color:{bdr}; background-color:{bg};">'
        f'{html.escape(label)}</span>'
    )


def _format_cell_html(col_name: str, val: object) -> tuple[str, str]:
    """Render cell text with optional pill badges and monospace/wrap classes."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—", ""
    s = str(val)

    if s in _RISK_PILL_STYLES and any(
        k in col_name.lower() for k in ("level", "category", "risk")
    ):
        return risk_badge_html(s), ""

    if s in _LIFECYCLE_PILL_STYLES and "lifecycle" in col_name.lower():
        fg, bg, bdr = _LIFECYCLE_PILL_STYLES[s]
        pill = (
            f'<span class="mn-badge" style="color:{fg}; border-color:{bdr}; background-color:{bg};">'
            f'{html.escape(s)}</span>'
        )
        return pill, ""

    if s in _STATUS_PILL_STYLES and "status" in col_name.lower():
        fg, bg, bdr = _STATUS_PILL_STYLES[s]
        pill = (
            f'<span class="mn-badge" style="color:{fg}; border-color:{bdr}; background-color:{bg};">'
            f'{html.escape(s)}</span>'
        )
        return pill, ""

    lower_col = col_name.lower()
    if any(
        k in lower_col
        for k in ("reason", "description", "explanation", "classification", "title", "issue")
    ):
        return html.escape(s), "mn-wrap-cell"

    if isinstance(val, (int, float)) or any(
        k in lower_col
        for k in ("score", "volume", "amount", "taint", "density", "time", "duration", "ratio", "precision", "recall", "f1", "auc", "fpr", "delay")
    ):
        if isinstance(val, float):
            s = f"{val:,.4f}".rstrip("0").rstrip(".") if abs(val) < 1 and val != 0 else f"{val:,.2f}"
        return html.escape(s), "mn-num-cell"

    return html.escape(s), ""


def render_styled_table(
    df: pd.DataFrame,
    height: Optional[int] = None,
    wrap_columns: Optional[Iterable[str]] = None,
    highlight_match: Optional[tuple[str, str]] = None,
) -> None:
    """Render a clean light Blue & White HTML table with sticky navy headers and pill badges."""
    if df is None or df.empty:
        st.caption("No records to display.")
        return

    wrap_set: Set[str] = set(wrap_columns or [])
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    hl_col, hl_val = highlight_match if highlight_match else (None, None)

    body_rows = []
    for row in df.itertuples(index=False, name=None):
        tds = []
        is_hl_row = False
        for col, val in zip(df.columns, row):
            if hl_col is not None and str(col) == hl_col and str(val) == hl_val:
                is_hl_row = True
            cell_html, cls = _format_cell_html(str(col), val)
            if str(col) in wrap_set:
                cls = "mn-wrap-cell"
            cls_attr = f' class="{cls}"' if cls else ""
            tds.append(f"<td{cls_attr}>{cell_html}</td>")
        row_style = ' style="background-color:#BFDBFE; outline:2px solid #2563EB;"' if is_hl_row else ""
        body_rows.append(f"<tr{row_style}>{''.join(tds)}</tr>")

    style_attr = f' style="max-height:{int(height)}px;"' if height else ""
    table_html = (
        f'<div class="mn-table-wrap"{style_attr}>'
        f'<table class="mn-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f'<tbody>{"".join(body_rows)}</tbody>'
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def apply_editorial_plotly_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 340,
    show_legend: bool = True,
) -> go.Figure:
    """Apply high-contrast Blue & White styling to Plotly charts."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="DM Sans, sans-serif", size=14.5, color="#0F172A"),
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top",
        )
        if title
        else None,
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Inter, sans-serif", size=12, color="#0F172A"),
        margin=dict(l=22, r=22, t=58 if title else 24, b=24),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11.5, color="#1E293B"),
        ),
        xaxis=dict(
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zeroline=False,
            title_font=dict(family="DM Sans, sans-serif", size=12, color="#0F172A"),
            tickfont=dict(family="IBM Plex Mono, monospace", size=11, color="#1E293B"),
        ),
        yaxis=dict(
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zeroline=False,
            title_font=dict(family="DM Sans, sans-serif", size=12, color="#0F172A"),
            tickfont=dict(family="IBM Plex Mono, monospace", size=11, color="#1E293B"),
        ),
    )
    return fig
