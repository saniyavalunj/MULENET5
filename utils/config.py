"""Central configuration, palette, and thresholds for MULENET5."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


PALETTE: Dict[str, str] = {
    "bg_main": "#DBEAFE",
    "surface": "#FFFFFF",
    "surface_alt": "#F8FAFC",
    "text_primary": "#0F172A",
    "text_secondary": "#334155",
    "accent_primary": "#2563EB",
    "accent_secondary": "#60A5FA",
    "navy_dark": "#0F294A",
    "table_header": "#1E3A8A",
    "border": "#BFDBFE",
    "risk_critical": "#DC2626",
    "risk_high": "#EA580C",
    "risk_medium": "#D97706",
    "risk_low": "#16A34A",
}

RISK_ORDER = ["Critical", "High", "Medium", "Low"]

RISK_COLORS: Dict[str, str] = {
    "Critical": PALETTE["risk_critical"],
    "High": PALETTE["risk_high"],
    "Medium": PALETTE["risk_medium"],
    "Low": PALETTE["risk_low"],
}


@dataclass(frozen=True)
class AnalysisConfig:
    """Configurable thresholds and model hyperparameters for MULENET5."""

    db_path: str = field(
        default_factory=lambda: str(
            BASE_DIR / os.getenv("MULENET_DB_PATH", "data/mulenet5.db")
        )
    )
    currency_symbol: str = field(
        default_factory=lambda: os.getenv("MULENET_CURRENCY_SYMBOL", "₹")
    )
    random_seed: int = field(
        default_factory=lambda: int(os.getenv("MULENET_RANDOM_SEED", "42"))
    )
    anomaly_contamination: float = field(
        default_factory=lambda: float(
            os.getenv("MULENET_ANOMALY_CONTAMINATION", "0.12")
        )
    )
    # Detection parameters
    max_cycle_length: int = 6
    max_cycle_hours: float = 168.0
    max_chain_hops: int = 6
    rapid_transfer_hours: float = 12.0
    passthrough_ratio_min: float = 0.75
    min_counterparties_suspicious: int = 4
    # Taint propagation parameters
    taint_seed_threshold: float = 60.0
    taint_hop_haircut: float = 0.95
    # Risk scoring weights (sum to 1.0)
    risk_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "rule_score": 0.28,
            "ml_anomaly": 0.22,
            "graph_centrality": 0.14,
            "cycle_involvement": 0.14,
            "multihop_layering": 0.10,
            "temporal_burst": 0.12,
        }
    )
    # Risk category lower bounds (0 - 100 scale)
    risk_thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            "Critical": 78.0,
            "High": 58.0,
            "Medium": 35.0,
            "Low": 0.0,
        }
    )


DEFAULT_CONFIG = AnalysisConfig()
