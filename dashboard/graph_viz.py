"""Interactive directed Plotly network graph component for MULENET5."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from modules.graph_builder import to_weighted_digraph
from utils.config import PALETTE, RISK_COLORS
from utils.helpers import format_currency


def _normalize_and_spread_positions(
    raw_pos: Dict[str, Tuple[float, float]],
    min_dist: float,
) -> Dict[str, Tuple[float, float]]:
    """Normalize layout coordinates to [-0.95, 0.95] and separate closely packed nodes."""
    if not raw_pos:
        return {}
    if len(raw_pos) == 1:
        only = next(iter(raw_pos))
        return {only: (0.0, 0.0)}

    nodes = sorted(raw_pos.keys())
    coords = {n: [float(raw_pos[n][0]), float(raw_pos[n][1])] for n in nodes}

    def _rescale() -> None:
        xs = [coords[n][0] for n in nodes]
        ys = [coords[n][1] for n in nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)
        for n in nodes:
            coords[n][0] = ((coords[n][0] - min_x) / span_x) * 1.9 - 0.95
            coords[n][1] = ((coords[n][1] - min_y) / span_y) * 1.9 - 0.95

    _rescale()

    # Deterministic pairwise minimum-distance repulsion to prevent label/node clumping
    for _ in range(28):
        moved = False
        for i in range(len(nodes)):
            u = nodes[i]
            for j in range(i + 1, len(nodes)):
                v = nodes[j]
                dx = coords[v][0] - coords[u][0]
                dy = coords[v][1] - coords[u][1]
                d = math.hypot(dx, dy)
                if d < min_dist:
                    if d < 1e-6:
                        dx, dy, d = 0.05, 0.03, math.hypot(0.05, 0.03)
                    push = 0.5 * (min_dist - d) / d
                    coords[u][0] -= dx * push
                    coords[u][1] -= dy * push
                    coords[v][0] += dx * push
                    coords[v][1] += dy * push
                    moved = True
        if not moved:
            break

    _rescale()
    return {n: (coords[n][0], coords[n][1]) for n in nodes}


def compute_clustered_layout(
    G: nx.MultiDiGraph | nx.DiGraph,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute well-spaced deterministic layout across the full canvas without clumping."""
    n_nodes = G.number_of_nodes()
    if n_nodes == 0:
        return {}

    DG = to_weighted_digraph(G) if isinstance(G, nx.MultiDiGraph) else G
    UG = DG.to_undirected()

    if n_nodes <= 40 and nx.is_connected(UG):
        try:
            raw = nx.kamada_kawai_layout(UG, weight=None)
        except Exception:
            raw = nx.spring_layout(
                UG,
                k=2.8 / math.sqrt(max(n_nodes, 1)),
                iterations=220,
                seed=seed,
                weight=None,
            )
    else:
        raw = nx.spring_layout(
            UG,
            k=2.6 / math.sqrt(max(n_nodes, 1)),
            iterations=200,
            seed=seed,
            weight=None,
        )

    raw_tuples = {str(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
    min_dist = 0.24 if n_nodes <= 25 else (0.17 if n_nodes <= 50 else 0.11)
    return _normalize_and_spread_positions(raw_tuples, min_dist=min_dist)


def build_interactive_network_figure(
    G: nx.MultiDiGraph,
    scored_accounts: pd.DataFrame,
    pos: Optional[Dict[str, Tuple[float, float]]] = None,
    selected_account: Optional[str] = None,
    highlighted_nodes: Optional[Set[str]] = None,
    highlighted_edges: Optional[Set[Tuple[str, str]]] = None,
    selected_tx_edge: Optional[Dict[str, object]] = None,
    node_roles: Optional[Dict[str, str]] = None,
    show_all_labels: bool = False,
    height: int = 620,
    title: str = "",
) -> Tuple[go.Figure, List[str]]:
    """Render a high-contrast, directional, click-selectable transaction network figure."""
    if G.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(
            height=height,
            paper_bgcolor=PALETTE["surface"],
            plot_bgcolor=PALETTE["surface_alt"],
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=14, r=14, t=72 if title else 16, b=16),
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
            annotations=[
                dict(
                    text="No transactions or nodes remain in this view.",
                    showarrow=False,
                    font=dict(size=13, color="#334155"),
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

    hl_nodes = set(highlighted_nodes or set())
    hl_edges = set(highlighted_edges or set())
    roles_map = dict(node_roles or {})

    tx_edge_pair = None
    if selected_tx_edge:
        tx_u = str(selected_tx_edge.get("sender_account", ""))
        tx_v = str(selected_tx_edge.get("receiver_account", ""))
        if tx_u in pos and tx_v in pos:
            tx_edge_pair = (tx_u, tx_v)
            hl_nodes.add(tx_u)
            hl_nodes.add(tx_v)
            roles_map[tx_u] = f"Selected Tx Sender ({selected_tx_edge.get('transaction_id', '')})"
            roles_map[tx_v] = f"Selected Tx Receiver ({selected_tx_edge.get('transaction_id', '')})"

    reg_x: List[Optional[float]] = []
    reg_y: List[Optional[float]] = []
    hl_x: List[Optional[float]] = []
    hl_y: List[Optional[float]] = []

    arrow_x_reg, arrow_y_reg, arrow_ang_reg = [], [], []
    arrow_x_hl, arrow_y_hl, arrow_ang_hl = [], [], []

    for u, v, _ in DG.edges(data=True):
        if u not in pos or v not in pos or u == v:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-9:
            continue

        # Place directional arrowhead cleanly at 80% along edge
        ax = x0 + 0.80 * dx
        ay = y0 + 0.80 * dy
        deg = math.degrees(math.atan2(dx, dy))

        is_hl = (
            (u, v) in hl_edges
            or (selected_account is not None and (u == selected_account or v == selected_account))
            or (bool(hl_nodes) and (u in hl_nodes or v in hl_nodes) and not hl_edges)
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
                line=dict(width=1.7, color="#64748B"),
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
                    size=9,
                    color="#475569",
                    angle=arrow_ang_reg,
                ),
                hoverinfo="none",
                showlegend=False,
            )
        )

    if hl_x:
        hl_color = PALETTE["risk_critical"] if (hl_edges or hl_nodes) else PALETTE["accent_primary"]
        fig.add_trace(
            go.Scatter(
                x=hl_x,
                y=hl_y,
                mode="lines",
                line=dict(width=2.9, color=hl_color),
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
                    size=11,
                    color=hl_color,
                    angle=arrow_ang_hl,
                ),
                hoverinfo="none",
                showlegend=False,
            )
        )

    # Distinct overlay for synchronized Chronological Transaction Trail selection
    tx_annotations = []
    if tx_edge_pair is not None and selected_tx_edge is not None:
        tu, tv = tx_edge_pair
        if tu != tv:
            x0, y0 = pos[tu]
            x1, y1 = pos[tv]
            dx, dy = x1 - x0, y1 - y0
            deg = math.degrees(math.atan2(dx, dy))
            tx_id = str(selected_tx_edge.get("transaction_id", ""))
            tx_amt = float(selected_tx_edge.get("transaction_amount", 0.0))
            tx_ts = str(selected_tx_edge.get("transaction_timestamp", ""))
            hover_tx = (
                f"<b>Selected Transaction: {tx_id}</b><br>"
                f"{tu} -> {tv}<br>"
                f"Amount: {format_currency(tx_amt)}<br>"
                f"Time: {tx_ts}"
            )
            fig.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line=dict(width=4.2, color="#2563EB"),
                    hovertext=hover_tx,
                    hoverinfo="text",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[x0 + 0.76 * dx],
                    y=[y0 + 0.76 * dy],
                    mode="markers",
                    marker=dict(symbol="triangle-up", size=14, color="#1D4ED8", angle=deg),
                    hovertext=hover_tx,
                    hoverinfo="text",
                    showlegend=False,
                )
            )
            tx_annotations.append(
                dict(
                    x=(x0 + x1) / 2.0,
                    y=(y0 + y1) / 2.0,
                    text=f"<b>{tx_id}</b> · {format_currency(tx_amt)}",
                    showarrow=False,
                    font=dict(family="IBM Plex Mono, monospace", size=10, color="#1E3A8A"),
                    bgcolor="#FFFFFF",
                    bordercolor="#2563EB",
                    borderwidth=1.4,
                    borderpad=3,
                )
            )

    ordered_nodes = sorted(DG.nodes())
    node_x, node_y, node_colors, node_sizes, node_texts, node_hovers = [], [], [], [], [], []
    node_line_colors, node_line_widths, node_symbols = [], [], []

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
        role_txt = roles_map.get(node, "Standard Account" if risk_score < 58.0 else "Flagged Network Node")

        base_color = RISK_COLORS.get(risk_cat, PALETTE["risk_low"])
        node_colors.append(base_color)

        deg = DG.degree(node)
        size = 17 + min(17, deg * 1.4 + risk_score * 0.10)
        if node == selected_account:
            size += 6
        elif node in hl_nodes:
            size += 5
        node_sizes.append(size)

        if node == selected_account:
            node_line_colors.append(PALETTE["accent_primary"])
            node_line_widths.append(3.6)
            node_symbols.append("circle")
        elif node in hl_nodes:
            node_line_colors.append("#0F172A")
            node_line_widths.append(3.4)
            node_symbols.append("diamond")
        else:
            node_line_colors.append("#FFFFFF")
            node_line_widths.append(2.2)
            node_symbols.append("circle")

        show_lbl = (
            show_all_labels
            or node == selected_account
            or node in hl_nodes
            or risk_score >= 58.0
        )
        node_texts.append(f"<b>{node}</b>" if show_lbl else "")

        node_hovers.append(
            f"<b>{node}</b><br>"
            f"Role: {role_txt}<br>"
            f"Risk: {risk_score:.1f} ({risk_cat})<br>"
            f"Taint: {taint_pct:.1f}% · Stage: {stage}<br>"
            f"Community: {comm_id}<br>"
            f"In: {format_currency(t_in)} · Out: {format_currency(t_out)}"
        )

    # Keep node trace as LAST trace for predictable click selection
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_texts,
            textposition="top center",
            textfont=dict(
                family="IBM Plex Mono, monospace",
                size=10.5,
                color="#0F172A",
            ),
            hovertext=node_hovers,
            hoverinfo="text",
            customdata=ordered_nodes,
            marker=dict(
                size=node_sizes,
                color=node_colors,
                symbol=node_symbols,
                line=dict(color=node_line_colors, width=node_line_widths),
                opacity=0.98,
            ),
            showlegend=False,
            name="Accounts",
        )
    )

    # Check if coordinates are in normalized range; add padded axis ranges so labels never clip
    xs = [pos[n][0] for n in ordered_nodes]
    ys = [pos[n][1] for n in ordered_nodes]
    x_pad = max((max(xs) - min(xs)) * 0.18, 0.25)
    y_pad = max((max(ys) - min(ys)) * 0.22, 0.28)

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="DM Sans, sans-serif", size=14.5, color="#0F172A"),
            x=0.015,
            y=0.965,
            xanchor="left",
            yanchor="top",
        )
        if title
        else None,
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface_alt"],
        margin=dict(l=14, r=14, t=72 if title else 16, b=16),
        dragmode="pan",
        hovermode="closest",
        clickmode="event+select",
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(xs) - x_pad, max(xs) + x_pad],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(ys) - y_pad, max(ys) + y_pad],
        ),
        annotations=tx_annotations,
    )
    return fig, ordered_nodes
