"""Swiss-inspired institutional forensic design system and Plotly helpers for MULENET5."""

from __future__ import annotations

import html
from typing import Optional

import plotly.graph_objects as go
import streamlit as st

from utils.config import PALETTE, RISK_COLORS


def inject_custom_css() -> None:
    """Inject restrained light-mode Swiss forensic CSS across the Streamlit application."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');

        :root {{
            --bg-main: {PALETTE['bg_main']};
            --surface: {PALETTE['surface']};
            --text-primary: {PALETTE['text_primary']};
            --text-secondary: {PALETTE['text_secondary']};
            --accent-primary: {PALETTE['accent_primary']};
            --accent-secondary: {PALETTE['accent_secondary']};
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

        .stApp {{
            background-color: {PALETTE['bg_main']};
        }}

        .block-container {{
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            padding-left: 2.25rem;
            padding-right: 2.25rem;
            max-width: 1460px;
        }}

        h1, h2, h3, .mn-heading {{
            font-family: 'DM Sans', 'Inter', sans-serif !important;
            color: {PALETTE['text_primary']} !important;
            letter-spacing: -0.02em;
        }}

        .mn-page-title {{
            font-family: 'DM Sans', sans-serif;
            font-size: 1.65rem;
            font-weight: 600;
            color: {PALETTE['text_primary']};
            margin: 0 0 0.2rem 0;
            letter-spacing: -0.025em;
            line-height: 1.2;
        }}

        .mn-page-subtitle {{
            font-size: 0.92rem;
            color: {PALETTE['text_secondary']};
            margin: 0 0 1.15rem 0;
        }}

        .mn-context-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 1.25rem;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.76rem;
            color: {PALETTE['text_secondary']};
            padding: 0.5rem 0;
            border-top: 1px solid {PALETTE['border']};
            border-bottom: 1px solid {PALETTE['border']};
            margin-bottom: 1.35rem;
        }}

        .mn-section-label {{
            font-family: 'DM Sans', sans-serif;
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {PALETTE['text_secondary']};
            margin: 1.35rem 0 0.65rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid {PALETTE['border']};
        }}

        .mn-kpi-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.25rem;
        }}

        .mn-kpi-cell {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 4px;
            padding: 0.95rem 1.1rem;
        }}

        .mn-kpi-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE['text_secondary']};
            margin-bottom: 0.35rem;
            font-weight: 500;
        }}

        .mn-kpi-value {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.55rem;
            font-weight: 600;
            color: {PALETTE['text_primary']};
            line-height: 1.15;
        }}

        .mn-kpi-note {{
            font-size: 0.75rem;
            color: {PALETTE['text_secondary']};
            margin-top: 0.28rem;
        }}

        .mn-panel {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-radius: 4px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
        }}

        .mn-mono {{
            font-family: 'IBM Plex Mono', monospace;
        }}

        .mn-badge {{
            display: inline-block;
            padding: 0.14rem 0.5rem;
            border-radius: 3px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            border: 1px solid transparent;
        }}

        .mn-disclaimer {{
            background: {PALETTE['surface_alt']};
            border-left: 3px solid {PALETTE['accent_primary']};
            border-top: 1px solid {PALETTE['border']};
            border-right: 1px solid {PALETTE['border']};
            border-bottom: 1px solid {PALETTE['border']};
            padding: 0.65rem 0.9rem;
            font-size: 0.82rem;
            color: {PALETTE['text_secondary']};
            border-radius: 2px;
            margin: 0.65rem 0 1rem 0;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE['surface']} !important;
            border-right: 1px solid {PALETTE['border']} !important;
        }}

        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.25rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }}

        .mn-brand {{
            font-family: 'DM Sans', sans-serif;
            font-size: 1.18rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {PALETTE['accent_primary']};
            margin-bottom: 0.1rem;
        }}

        .mn-brand-sub {{
            font-size: 0.74rem;
            color: {PALETTE['text_secondary']};
            margin-bottom: 0.9rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid {PALETTE['border']};
        }}

        /* Restrained button & input controls */
        .stButton > button {{
            background-color: {PALETTE['surface']};
            color: {PALETTE['text_primary']};
            border: 1px solid {PALETTE['border']};
            border-radius: 4px;
            font-size: 0.84rem;
            font-weight: 500;
            padding: 0.4rem 0.85rem;
            transition: border-color 120ms ease, background-color 120ms ease;
        }}

        .stButton > button:hover {{
            border-color: {PALETTE['accent_primary']};
            color: {PALETTE['accent_primary']};
            background-color: {PALETTE['surface_alt']};
        }}

        .stButton > button[kind="primary"] {{
            background-color: {PALETTE['accent_primary']};
            color: #FFFFFF;
            border-color: {PALETTE['accent_primary']};
        }}

        .stButton > button[kind="primary"]:hover {{
            background-color: #1C4839;
            border-color: #1C4839;
            color: #FFFFFF;
        }}

        /* Tabs */
        button[data-baseweb="tab"] {{
            font-family: 'Inter', sans-serif;
            font-size: 0.85rem;
            font-weight: 500;
            color: {PALETTE['text_secondary']};
        }}

        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {PALETTE['accent_primary']} !important;
            border-bottom-color: {PALETTE['accent_primary']} !important;
        }}

        /* Dataframe border */
        [data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE['border']};
            border-radius: 4px;
            background: {PALETTE['surface']};
        }}

        /* Hide noisy deploy button while preserving sidebar collapse control */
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
    """Render a consistent editorial page title, subtitle, and thin context bar."""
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
    """Render an uppercase restrained section divider."""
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
    """Return an inline restrained risk badge."""
    color = RISK_COLORS.get(category, PALETTE["text_secondary"])
    label = text if text is not None else category
    return (
        f'<span class="mn-badge" style="color:{color}; border-color:{color}33; background-color:{color}12;">'
        f'{html.escape(label)}</span>'
    )


def apply_editorial_plotly_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 340,
    show_legend: bool = True,
) -> go.Figure:
    """Apply clean Swiss editorial styling to Plotly charts."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="DM Sans, sans-serif", size=14, color=PALETTE["text_primary"]),
            x=0.0,
            xanchor="left",
        ) if title else None,
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Inter, sans-serif", size=11.5, color=PALETTE["text_primary"]),
        margin=dict(l=18, r=18, t=42 if title else 18, b=18),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=PALETTE["text_secondary"]),
        ),
        xaxis=dict(
            gridcolor=PALETTE["border"],
            linecolor=PALETTE["border"],
            zeroline=False,
            tickfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=PALETTE["text_secondary"]),
        ),
        yaxis=dict(
            gridcolor=PALETTE["border"],
            linecolor=PALETTE["border"],
            zeroline=False,
            tickfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=PALETTE["text_secondary"]),
        ),
    )
    return fig
