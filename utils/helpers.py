"""Shared formatting and validation helper utilities for MULENET5."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from utils.config import DEFAULT_CONFIG, RISK_COLORS


def format_currency(amount: float, symbol: Optional[str] = None) -> str:
    """Format monetary values cleanly with thousands separators."""
    sym = symbol if symbol is not None else DEFAULT_CONFIG.currency_symbol
    if amount is None or (isinstance(amount, float) and np.isnan(amount)):
        return f"{sym}0.00"
    abs_val = abs(float(amount))
    sign = "-" if float(amount) < 0 else ""
    if abs_val >= 1e7:
        return f"{sign}{sym}{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}{sym}{abs_val / 1e5:.2f} L"
    return f"{sign}{sym}{abs_val:,.2f}"


def risk_category_from_score(score: float) -> str:
    """Map numeric risk score (0-100) into Low/Medium/High/Critical."""
    thresholds = DEFAULT_CONFIG.risk_thresholds
    if score >= thresholds["Critical"]:
        return "Critical"
    if score >= thresholds["High"]:
        return "High"
    if score >= thresholds["Medium"]:
        return "Medium"
    return "Low"


def risk_color(category: str) -> str:
    """Return hex color for a given risk category."""
    return RISK_COLORS.get(category, RISK_COLORS["Low"])


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide safely without raising ZeroDivisionError or returning NaN/Inf."""
    if denominator is None or abs(float(denominator)) < 1e-12:
        return default
    val = float(numerator) / float(denominator)
    if np.isnan(val) or np.isinf(val):
        return default
    return val


def normalize_series(values: pd.Series) -> pd.Series:
    """Min-max normalize a numeric pandas Series into [0, 1]."""
    if values.empty:
        return values.astype(float)
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax - vmin < 1e-12:
        return pd.Series(0.0, index=values.index, dtype=float)
    return ((values - vmin) / (vmax - vmin)).clip(0.0, 1.0)


def format_timestamp(ts: object) -> str:
    """Format timestamp cleanly in ISO-like forensic notation."""
    if ts is None or pd.isna(ts):
        return "N/A"
    if isinstance(ts, (pd.Timestamp, datetime)):
        return ts.strftime("%Y-%m-%d %H:%M")
    return str(ts)


def truncate_list(items: Iterable[str], limit: int = 5) -> str:
    """Join a short list with ellipsis indicator if longer than limit."""
    items_list: List[str] = list(items)
    if len(items_list) <= limit:
        return ", ".join(items_list)
    return ", ".join(items_list[:limit]) + f" (+{len(items_list) - limit} more)"
