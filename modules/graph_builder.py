"""Directed weighted temporal MultiDiGraph builder for MULENET5."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import networkx as nx
import pandas as pd


def filter_transactions_by_time(
    df: pd.DataFrame,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Filter transaction dataframe inclusively within [start_ts, end_ts]."""
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)
    if start_ts is not None:
        mask = mask & (df["transaction_timestamp"] >= pd.Timestamp(start_ts))
    if end_ts is not None:
        mask = mask & (df["transaction_timestamp"] <= pd.Timestamp(end_ts))
    return df.loc[mask].copy()


def build_transaction_graph(
    df: pd.DataFrame,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
) -> nx.MultiDiGraph:
    """Construct a directed, weighted, temporal MultiDiGraph from preprocessed transactions."""
    G = nx.MultiDiGraph()
    filtered = filter_transactions_by_time(df, start_ts=start_ts, end_ts=end_ts)
    if filtered.empty:
        return G

    # Aggregate account-level attributes cleanly before adding nodes.
    bank_votes: Dict[str, Dict[str, int]] = {}
    node_stats: Dict[str, Dict[str, object]] = {}

    def _ensure_node(acct: str) -> Dict[str, object]:
        if acct not in node_stats:
            node_stats[acct] = {
                "total_in": 0.0,
                "total_out": 0.0,
                "tx_in_count": 0,
                "tx_out_count": 0,
                "first_seen": None,
                "last_seen": None,
                "bank": "UNSPECIFIED",
            }
            bank_votes[acct] = {}
        return node_stats[acct]

    for row in filtered.itertuples(index=False):
        sender = str(row.sender_account)
        receiver = str(row.receiver_account)
        amount = float(row.transaction_amount)
        ts = pd.Timestamp(row.transaction_timestamp)
        tx_id = str(row.transaction_id)
        tx_type = str(getattr(row, "transaction_type", "TRANSFER"))
        tx_status = str(getattr(row, "transaction_status", "COMPLETED"))
        orig_bank = str(getattr(row, "originating_bank", "UNSPECIFIED"))
        recv_bank = str(getattr(row, "receiving_bank", "UNSPECIFIED"))
        is_cross_bank = bool(getattr(row, "is_cross_bank", False))

        s_info = _ensure_node(sender)
        s_info["total_out"] = float(s_info["total_out"]) + amount
        s_info["tx_out_count"] = int(s_info["tx_out_count"]) + 1
        s_info["first_seen"] = ts if s_info["first_seen"] is None or ts < s_info["first_seen"] else s_info["first_seen"]
        s_info["last_seen"] = ts if s_info["last_seen"] is None or ts > s_info["last_seen"] else s_info["last_seen"]
        if orig_bank != "UNSPECIFIED":
            bank_votes[sender][orig_bank] = bank_votes[sender].get(orig_bank, 0) + 1

        r_info = _ensure_node(receiver)
        r_info["total_in"] = float(r_info["total_in"]) + amount
        r_info["tx_in_count"] = int(r_info["tx_in_count"]) + 1
        r_info["first_seen"] = ts if r_info["first_seen"] is None or ts < r_info["first_seen"] else r_info["first_seen"]
        r_info["last_seen"] = ts if r_info["last_seen"] is None or ts > r_info["last_seen"] else r_info["last_seen"]
        if recv_bank != "UNSPECIFIED":
            bank_votes[receiver][recv_bank] = bank_votes[receiver].get(recv_bank, 0) + 1

        G.add_edge(
            sender,
            receiver,
            key=tx_id,
            transaction_id=tx_id,
            amount=amount,
            timestamp=ts,
            transaction_type=tx_type,
            transaction_status=tx_status,
            originating_bank=orig_bank,
            receiving_bank=recv_bank,
            is_cross_bank=is_cross_bank,
        )

    for acct, info in node_stats.items():
        votes = bank_votes.get(acct, {})
        if votes:
            info["bank"] = max(votes.items(), key=lambda kv: kv[1])[0]
        G.add_node(acct, **info)

    return G


def to_weighted_digraph(G: nx.MultiDiGraph) -> nx.DiGraph:
    """Collapse parallel transactions between the same (u, v) pair into a simple weighted DiGraph."""
    DG = nx.DiGraph()
    for node, attrs in G.nodes(data=True):
        DG.add_node(node, **attrs)

    for u, v, data in G.edges(data=True):
        amt = float(data.get("amount", 0.0))
        ts = data.get("timestamp")
        tx_id = data.get("transaction_id", "")
        if DG.has_edge(u, v):
            edge_data = DG[u][v]
            edge_data["weight"] += amt
            edge_data["tx_count"] += 1
            edge_data["tx_ids"].append(tx_id)
            if ts is not None:
                if edge_data["min_ts"] is None or ts < edge_data["min_ts"]:
                    edge_data["min_ts"] = ts
                if edge_data["max_ts"] is None or ts > edge_data["max_ts"]:
                    edge_data["max_ts"] = ts
            if data.get("is_cross_bank"):
                edge_data["cross_bank_count"] += 1
        else:
            DG.add_edge(
                u,
                v,
                weight=amt,
                tx_count=1,
                tx_ids=[tx_id],
                min_ts=ts,
                max_ts=ts,
                cross_bank_count=1 if data.get("is_cross_bank") else 0,
            )
    return DG


def get_account_neighbors_summary(
    G: nx.MultiDiGraph, account_id: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return structured incoming and outgoing transaction tables for a single account."""
    if account_id not in G:
        return pd.DataFrame(), pd.DataFrame()

    in_rows = []
    for u, _, data in G.in_edges(account_id, data=True):
        in_rows.append(
            {
                "transaction_id": data.get("transaction_id"),
                "counterparty": u,
                "amount": float(data.get("amount", 0.0)),
                "timestamp": data.get("timestamp"),
                "type": data.get("transaction_type"),
                "bank": data.get("originating_bank"),
            }
        )

    out_rows = []
    for _, v, data in G.out_edges(account_id, data=True):
        out_rows.append(
            {
                "transaction_id": data.get("transaction_id"),
                "counterparty": v,
                "amount": float(data.get("amount", 0.0)),
                "timestamp": data.get("timestamp"),
                "type": data.get("transaction_type"),
                "bank": data.get("receiving_bank"),
            }
        )

    in_df = pd.DataFrame(in_rows)
    out_df = pd.DataFrame(out_rows)
    if not in_df.empty:
        in_df = in_df.sort_values("timestamp", ascending=False).reset_index(drop=True)
    if not out_df.empty:
        out_df = out_df.sort_values("timestamp", ascending=False).reset_index(drop=True)
    return in_df, out_df
