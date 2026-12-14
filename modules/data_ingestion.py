"""CSV ingestion, schema detection, and public dataset column mapping for MULENET5."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd


REQUIRED_COLUMNS: Tuple[str, ...] = (
    "transaction_id",
    "sender_account",
    "receiver_account",
    "transaction_amount",
    "transaction_timestamp",
)

OPTIONAL_COLUMNS: Tuple[str, ...] = (
    "transaction_type",
    "transaction_status",
    "originating_bank",
    "receiving_bank",
)

# Column aliases to support PaySim, IBM AMLSim, and custom bank exports gracefully.
COLUMN_ALIASES: Dict[str, str] = {
    "tx_id": "transaction_id",
    "id": "transaction_id",
    "sender": "sender_account",
    "from_account": "sender_account",
    "source": "sender_account",
    "nameorig": "sender_account",
    "account": "sender_account",
    "receiver": "receiver_account",
    "to_account": "receiver_account",
    "target": "receiver_account",
    "namedest": "receiver_account",
    "account.1": "receiver_account",
    "amount": "transaction_amount",
    "amount_paid": "transaction_amount",
    "amount_received": "transaction_amount",
    "timestamp": "transaction_timestamp",
    "date": "transaction_timestamp",
    "datetime": "transaction_timestamp",
    "step": "transaction_timestamp",
    "type": "transaction_type",
    "payment_format": "transaction_type",
    "status": "transaction_status",
    "bank": "originating_bank",
    "from_bank": "originating_bank",
    "sender_bank": "originating_bank",
    "to_bank": "receiving_bank",
    "receiver_bank": "receiving_bank",
}


@dataclass
class IngestionResult:
    """Structured result from reading and validating a raw transaction CSV."""

    raw_df: pd.DataFrame
    success: bool
    source_name: str
    row_count: int = 0
    column_mappings: Dict[str, str] = field(default_factory=dict)
    missing_required: List[str] = field(default_factory=list)
    missing_optional: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    capability_notes: List[str] = field(default_factory=list)


def _normalize_column_name(col: str) -> str:
    return col.strip().lower().replace(" ", "_")


def apply_schema_mapping(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Map standard and PaySim/AMLSim column aliases onto the MULENET5 schema."""
    renamed = df.copy()
    mappings: Dict[str, str] = {}
    used_targets = set()

    new_columns: List[str] = []
    for orig in renamed.columns:
        norm = _normalize_column_name(str(orig))
        if norm in REQUIRED_COLUMNS or norm in OPTIONAL_COLUMNS:
            target = norm
        elif norm in COLUMN_ALIASES:
            target = COLUMN_ALIASES[norm]
        else:
            target = norm

        # Avoid collapsing two distinct columns into the same canonical name.
        if target in used_targets:
            new_columns.append(str(orig))
        else:
            used_targets.add(target)
            if target != str(orig):
                mappings[str(orig)] = target
            new_columns.append(target)

    renamed.columns = new_columns
    return renamed, mappings


def load_transactions_csv(
    source: Union[str, Path, io.BytesIO, io.StringIO],
    source_name: Optional[str] = None,
) -> IngestionResult:
    """Load a transaction CSV from disk or an uploaded file-like buffer and validate schema."""
    name = source_name or (Path(source).name if isinstance(source, (str, Path)) else "uploaded.csv")
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                return IngestionResult(
                    raw_df=pd.DataFrame(),
                    success=False,
                    source_name=name,
                    errors=[f"File not found: {path}"],
                )
            df = pd.read_csv(path)
        else:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source)
    except UnicodeDecodeError:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding="latin-1")
        except Exception as exc:
            return IngestionResult(
                raw_df=pd.DataFrame(),
                success=False,
                source_name=name,
                errors=[f"Failed to decode CSV file: {exc}"],
            )
    except pd.errors.EmptyDataError:
        return IngestionResult(
            raw_df=pd.DataFrame(),
            success=False,
            source_name=name,
            errors=["The uploaded CSV file is empty."],
        )
    except Exception as exc:
        return IngestionResult(
            raw_df=pd.DataFrame(),
            success=False,
            source_name=name,
            errors=[f"Could not parse CSV file: {exc}"],
        )

    if df.empty:
        return IngestionResult(
            raw_df=df,
            success=False,
            source_name=name,
            errors=["Dataset contains headers but zero transaction rows."],
        )

    mapped_df, mappings = apply_schema_mapping(df)

    # PaySim integer step support: convert step hours into timestamps relative to a baseline date.
    if (
        "transaction_timestamp" in mapped_df.columns
        and pd.api.types.is_numeric_dtype(mapped_df["transaction_timestamp"])
        and "step" in [str(k).lower() for k in df.columns]
    ):
        base_dt = pd.Timestamp("2026-01-01 00:00:00")
        mapped_df["transaction_timestamp"] = base_dt + pd.to_timedelta(
            mapped_df["transaction_timestamp"].fillna(0).astype(float), unit="h"
        )

    # Synthesize transaction_id if absent (common in PaySim).
    warnings: List[str] = []
    if "transaction_id" not in mapped_df.columns and {
        "sender_account",
        "receiver_account",
        "transaction_amount",
    }.issubset(mapped_df.columns):
        mapped_df["transaction_id"] = [f"TXN_{i + 1:06d}" for i in range(len(mapped_df))]
        warnings.append(
            "Column 'transaction_id' was missing; sequential identifiers (TXN_000001...) were generated."
        )

    missing_required = [c for c in REQUIRED_COLUMNS if c not in mapped_df.columns]
    missing_optional = [c for c in OPTIONAL_COLUMNS if c not in mapped_df.columns]

    capability_notes: List[str] = []
    errors: List[str] = []

    if missing_required:
        errors.append(
            "Missing required column(s): " + ", ".join(missing_required)
        )
        if "transaction_timestamp" in missing_required:
            capability_notes.append(
                "Without 'transaction_timestamp', temporal velocity, holding time, lifecycle tracking, and timeline replay cannot be computed."
            )
        if {"sender_account", "receiver_account"} & set(missing_required):
            capability_notes.append(
                "Without both 'sender_account' and 'receiver_account', the directed transaction graph cannot be built."
            )

    if "originating_bank" in missing_optional:
        warnings.append(
            "Optional column 'originating_bank' not found. Multi-Bank Simulation will assign synthetic institution partitions."
        )
    if "transaction_type" in missing_optional:
        warnings.append(
            "Optional column 'transaction_type' not found. Defaulting transaction type to 'TRANSFER'."
        )
    if "transaction_status" in missing_optional:
        warnings.append(
            "Optional column 'transaction_status' not found. Assuming all rows represent completed transactions."
        )

    return IngestionResult(
        raw_df=mapped_df,
        success=len(errors) == 0,
        source_name=name,
        row_count=len(mapped_df),
        column_mappings=mappings,
        missing_required=missing_required,
        missing_optional=missing_optional,
        errors=errors,
        warnings=warnings,
        capability_notes=capability_notes,
    )
