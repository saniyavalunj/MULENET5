"""Interactive directed Plotly network graph component for MULENET5."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from modules.graph_builder import to_weighted_digraph
from utils.config import PALETTE, RISK_COLORS
from utils.helpers import format_currency


def compute_clustered_layout(
    G: nx.MultiDiGraph | nx.DiGraph,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute deterministic layout grouping communities cleanly without clutter."""
    if G.number_of_nodes() == 0:
        return {}
    DG = to_weighted_digraph(G) if isinstance(G, nx.MultiDiGraph) else G
    pos = nx.spring_layout(
        DG,
        k=1.6 / math.sqrt(max(DG.number_of_nodes(), 1)),
        iterations=90,
        seed=seed,
        weight="weight",
    )
    return {str(k): (float(v[0]), float(v[1])) for k, v in pos.items()}


def build_interactive_network_figure(
    G: nx.MultiDiGraph,
    scored_accounts: pd.DataFrame,
    pos: Optional[Dict[str, Tuple[float, float]]] = None,
    selected_account: Optional[str] = None,
    highlighted_nodes: Optional[Set[str]] = None,
    highlighted_edges: Optional[Set[Tuple[str, str]]] = None,
    show_all_labels: bool = False,
    height: int = 620,
    title: str = "",
) -> Tuple[go.Figure, List[str]]:
    """Render a clean, directional, click-selectable transaction network figure."""
    if G.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(
            height=height,
            paper_bgcolor=PALETTE["surface"],
            plot_bgcolor=PALETTE["surface_alt"],
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            annotations=[
                dict(
                    text="No transactions match the current filter selection.",
                    showarrow=False,
                    font=dict(size=13, color=PALETTE["text_secondary"]),
                )
            ],
        )
        return fig, []

    DG = to_weighted_digraph(G)
    if pos is None:
        pos = compute_clustered_layout(DG)

    score_map: Dict[str, Dict[str, object]] = {}
    if not scored_accounts.empty:
        score_map = scored_accounts.set_index("account_id").to_dict(orient="index")

    hl_nodes = highlighted_nodes or set()
    hl_edges = highlighted_edges or set()

    # Separate regular vs highlighted edges for crisp layered rendering
    reg_x: List[Optional[float]] = []
    reg_y: List[Optional[float]] = []
    hl_x: List[Optional[float]] = []
    hl_y: List[Optional[float]] = []

    arrow_x_reg, arrow_y_reg, arrow_ang_reg = [], [], []
    arrow_x_hl, arrow_y_hl, arrow_ang_hl = [], [], []

    for u, v, data in DG.edges(data=True):
        if u not in pos or v not in pos or u == v:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            continue

        # Arrowhead positioned at 82% along the edge pointing from u -> v
        ax = x0 + 0.82 * dx
        ay = y0 + 0.82 * dy
        # Plotly triangle-up angle: 0 deg = North (+y), clockwise positive
        deg = math.degrees(math.atan2(dx, dy))

        is_hl = (u, v) in hl_edges or (
            selected_account is not None and (u == selected_account or v == selected_account)
        )
        if is_hl:
            hl_x.extend([x0, x1, None])
            hl_y.extend([y0, y1, None])
            arrow_x_hl.append(ax)
            arrow_y_hl.append(ay)
            arrow_ang_hl.append(deg)
        else:
            reg_x.extend([x0, x1, None])
            reg_y.extend([y0, y1, None])
            arrow_x_reg.append(ax)
            arrow_y_reg.append(ay)
            arrow_ang_reg.append(deg)

    fig = go.Figure()

    if reg_x:
        fig.add_trace(
            go.Scatter(
                x=reg_x,
                y=reg_y,
                mode="lines",
                line=dict(width=1.0, color="#C9CEC5"),
                hoverinfo="none",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=arrow_x_reg,
                y=arrow_y_reg,
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    size=6,
                    color="#A3AAA0",
                    angle=arrow_ang_reg,
                ),
                hoverinfo="none",
                showlegend=False,
            )
        )

    if hl_x:
        fig.add_trace(
            go.Scatter(
                x=hl_x,
                y=hl_y,
                mode="lines",
                line=dict(width=2.2, color=PALETTE["risk_critical"] if hl_edges else PALETTE["accent_primary"]),
                hoverinfo="none",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=arrow_x_hl,
                y=arrow_y_hl,
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    size=8,
                    color=PALETTE["risk_critical"] if hl_edges else PALETTE["accent_primary"],
                    angle=arrow_ang_hl,
                ),
                hoverinfo="none",
                showlegend=False,
            )
        )

    ordered_nodes = sorted(DG.nodes())
    node_x, node_y, node_colors, node_sizes, node_texts, node_hovers = [], [], [], [], [], []
    node_line_colors, node_line_widths = [], []

    for node in ordered_nodes:
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        info = score_map.get(node, {})
        g_attrs = G.nodes[node] if node in G else {}
        risk_score = float(info.get("risk_score", g_attrs.get("risk_score", 0.0)))
        risk_cat = str(info.get("risk_category", g_attrs.get("risk_category", "Low")))
        taint_pct = float(info.get("taint_percentage", g_attrs.get("taint_percentage", 0.0)))
        stage = str(info.get("lifecycle_stage", g_attrs.get("lifecycle_stage", "STEADY")))
        comm_id = str(info.get("community_id", g_attrs.get("community_id", "COMM_00")))
        t_in = float(info.get("total_in", g_attrs.get("total_in", 0.0)))
        t_out = float(info.get("total_out", g_attrs.get("total_out", 0.0)))

        base_color = RISK_COLORS.get(risk_cat, PALETTE["risk_low"])
        node_colors.append(base_color)

        deg = DG.degree(node)
        size = 11 + min(18, deg * 1.3 + risk_score * 0.10)
        if node == selected_account:
            size += 6
        node_sizes.append(size)

        if node == selected_account:
            node_line_colors.append(PALETTE["accent_primary"])
            node_line_widths.append(3.2)
        elif node in hl_nodes:
            node_line_colors.append(PALETTE["text_primary"])
            node_line_widths.append(2.2)
        else:
            node_line_colors.append("#FFFFFF")
            node_line_widths.append(1.4)

        show_lbl = (
            show_all_labels
            or node == selected_account
            or node in hl_nodes
            or risk_score >= 58.0
        )
        node_texts.append(node if show_lbl else "")

        node_hovers.append(
            f"<b>{node}</b><br>"
            f"Risk: {risk_score:.1f} ({risk_cat})<br>"
            f"Taint: {taint_pct:.1f}% · Stage: {stage}<br>"
            f"Community: {comm_id}<br>"
            f"In: {format_currency(t_in)} · Out: {format_currency(t_out)}"
        )

    # IMPORTANT: Keep this node trace as the LAST trace (or track its trace index) so selection works predictably
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_texts,
            textposition="top center",
            textfont=dict(family="IBM Plex Mono, monospace", size=9.5, color=PALETTE["text_primary"]),
            hovertext=node_hovers,
            hoverinfo="text",
            customdata=ordered_nodes,
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(color=node_line_colors, width=node_line_widths),
                opacity=0.95,
            ),
            showlegend=False,
            name="Accounts",
        )
    )

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="DM Sans, sans-serif", size=14, color=PALETTE["text_primary"]),
            x=0.01,
        ) if title else None,
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface_alt"],
        margin=dict(l=8, r=8, t=36 if title else 8, b=8),
        dragmode="pan",
        hovermode="closest",
        clickmode="event+select",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig, ordered_nodes
