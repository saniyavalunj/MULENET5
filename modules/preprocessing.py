"""Transaction data cleaning, validation, normalization, and audit reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from modules.data_ingestion import IngestionResult


@dataclass
class PreprocessingReport:
    """Detailed audit report produced during transaction preprocessing."""

    total_input_rows: int = 0
    valid_rows: int = 0
    dropped_rows: int = 0
    duplicate_id_count: int = 0
    exact_duplicate_count: int = 0
    missing_value_counts: Dict[str, int] = field(default_factory=dict)
    invalid_amount_count: int = 0
    invalid_timestamp_count: int = 0
    invalid_account_count: int = 0
    self_transfer_count: int = 0
    failed_status_count: int = 0
    unique_accounts: int = 0
    unique_senders: int = 0
    unique_receivers: int = 0
    total_volume: float = 0.0
    date_min: str = "N/A"
    date_max: str = "N/A"
    warnings: List[str] = field(default_factory=list)
    issues_df: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class PreprocessingOutput:
    """Cleaned transaction dataframe alongside its structured audit report."""

    clean_df: pd.DataFrame
    report: PreprocessingReport


def preprocess_transactions(
    ingestion: IngestionResult,
    drop_duplicates: bool = True,
    exclude_failed: bool = False,
) -> PreprocessingOutput:
    """Validate, clean, and normalize transaction records without silent data loss."""
    if not ingestion.success or ingestion.raw_df.empty:
        return PreprocessingOutput(
            clean_df=pd.DataFrame(),
            report=PreprocessingReport(
                total_input_rows=len(ingestion.raw_df),
                warnings=list(ingestion.errors) + list(ingestion.warnings),
            ),
        )

    df = ingestion.raw_df.copy()
    report = PreprocessingReport(total_input_rows=len(df))
    report.warnings.extend(ingestion.warnings)
    issue_records: List[Dict[str, Any]] = []

    # Track missing values before cleaning.
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        if null_cnt > 0:
            report.missing_value_counts[col] = null_cnt

    # Normalize optional columns with explicit defaults.
    if "transaction_type" not in df.columns:
        df["transaction_type"] = "TRANSFER"
    else:
        df["transaction_type"] = (
            df["transaction_type"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
        )

    if "transaction_status" not in df.columns:
        df["transaction_status"] = "COMPLETED"
    else:
        df["transaction_status"] = (
            df["transaction_status"].fillna("COMPLETED").astype(str).str.strip().str.upper()
        )

    if "originating_bank" not in df.columns:
        df["originating_bank"] = "UNSPECIFIED"
    else:
        df["originating_bank"] = (
            df["originating_bank"].fillna("UNSPECIFIED").astype(str).str.strip()
        )

    if "receiving_bank" not in df.columns:
        df["receiving_bank"] = "UNSPECIFIED"
    else:
        df["receiving_bank"] = (
            df["receiving_bank"].fillna("UNSPECIFIED").astype(str).str.strip()
        )

    # Clean account identifiers.
    for col in ("sender_account", "receiver_account", "transaction_id"):
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["nan", "None", "null", ""]), col] = np.nan

    invalid_acct_mask = df["sender_account"].isna() | df["receiver_account"].isna()
    report.invalid_account_count = int(invalid_acct_mask.sum())
    if report.invalid_account_count > 0:
        for idx in df[invalid_acct_mask].index[:100]:
            issue_records.append(
                {
                    "row_index": int(idx),
                    "transaction_id": df.at[idx, "transaction_id"],
                    "issue": "Missing or invalid sender/receiver account identifier",
                    "action": "Excluded from graph",
                }
            )
        report.warnings.append(
            f"{report.invalid_account_count} transaction(s) had missing or invalid account references and were excluded."
        )

    # Validate transaction amounts.
    df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
    invalid_amt_mask = df["transaction_amount"].isna() | (df["transaction_amount"] <= 0)
    report.invalid_amount_count = int(invalid_amt_mask.sum())
    if report.invalid_amount_count > 0:
        for idx in df[invalid_amt_mask].index[:100]:
            issue_records.append(
                {
                    "row_index": int(idx),
                    "transaction_id": df.at[idx, "transaction_id"],
                    "issue": f"Non-positive or unparseable amount ({df.at[idx, 'transaction_amount']})",
                    "action": "Excluded from graph",
                }
            )
        report.warnings.append(
            f"{report.invalid_amount_count} transaction(s) had missing or non-positive amounts and were excluded."
        )

    # Normalize timestamps across mixed ISO/regional formats.
    parsed_ts = pd.to_datetime(df["transaction_timestamp"], errors="coerce", format="mixed")
    invalid_ts_mask = parsed_ts.isna()
    df["transaction_timestamp"] = parsed_ts
    report.invalid_timestamp_count = int(invalid_ts_mask.sum())
    if report.invalid_timestamp_count > 0:
        for idx in df[invalid_ts_mask].index[:100]:
            issue_records.append(
                {
                    "row_index": int(idx),
                    "transaction_id": df.at[idx, "transaction_id"],
                    "issue": "Unparseable timestamp",
                    "action": "Excluded from temporal graph",
                }
            )
        report.warnings.append(
            f"{report.invalid_timestamp_count} transaction(s) had unparseable timestamps and were excluded."
        )

    # Detect duplicate IDs and exact row duplicates before filtering.
    exact_dup_mask = df.duplicated(keep="first")
    report.exact_duplicate_count = int(exact_dup_mask.sum())

    dup_id_mask = df["transaction_id"].notna() & df["transaction_id"].duplicated(keep="first")
    report.duplicate_id_count = int(dup_id_mask.sum())
    if report.duplicate_id_count > 0:
        report.warnings.append(
            f"{report.duplicate_id_count} duplicate transaction_id value(s) detected"
            + (" (removed)." if drop_duplicates else " (retained per user setting).")
        )

    # Detect self-transfers (retain with warning, as self-transfers can occur in layering/testing).
    self_mask = (
        df["sender_account"].notna()
        & df["receiver_account"].notna()
        & (df["sender_account"] == df["receiver_account"])
    )
    report.self_transfer_count = int(self_mask.sum())
    if report.self_transfer_count > 0:
        report.warnings.append(
            f"{report.self_transfer_count} self-transfer(s) (sender == receiver) detected and flagged."
        )

    failed_mask = df["transaction_status"].isin(["FAILED", "REVERSED", "CANCELLED", "DECLINED"])
    report.failed_status_count = int(failed_mask.sum())
    if report.failed_status_count > 0:
        report.warnings.append(
            f"{report.failed_status_count} non-completed transaction(s) (FAILED/REVERSED/DECLINED) detected"
            + (" and excluded." if exclude_failed else " and retained for attempt analysis.")
        )

    valid_mask = (~invalid_acct_mask) & (~invalid_amt_mask) & (~invalid_ts_mask)
    if drop_duplicates:
        valid_mask = valid_mask & (~dup_id_mask) & (~exact_dup_mask)
    if exclude_failed:
        valid_mask = valid_mask & (~failed_mask)

    clean_df = df.loc[valid_mask].copy()
    # Fill any missing transaction_id on surviving rows deterministically.
    missing_id_mask = clean_df["transaction_id"].isna()
    if missing_id_mask.any():
        clean_df.loc[missing_id_mask, "transaction_id"] = [
            f"TXN_AUTO_{i + 1:05d}" for i in range(int(missing_id_mask.sum()))
        ]

    clean_df = clean_df.sort_values("transaction_timestamp").reset_index(drop=True)
    clean_df["is_self_transfer"] = clean_df["sender_account"] == clean_df["receiver_account"]
    clean_df["is_cross_bank"] = (
        (clean_df["originating_bank"] != "UNSPECIFIED")
        & (clean_df["receiving_bank"] != "UNSPECIFIED")
        & (clean_df["originating_bank"] != clean_df["receiving_bank"])
    )

    report.valid_rows = len(clean_df)
    report.dropped_rows = report.total_input_rows - report.valid_rows

    if not clean_df.empty:
        all_accounts = pd.unique(
            pd.concat([clean_df["sender_account"], clean_df["receiver_account"]], ignore_index=True)
        )
        report.unique_accounts = int(len(all_accounts))
        report.unique_senders = int(clean_df["sender_account"].nunique())
        report.unique_receivers = int(clean_df["receiver_account"].nunique())
        report.total_volume = float(clean_df["transaction_amount"].sum())
        report.date_min = clean_df["transaction_timestamp"].min().strftime("%Y-%m-%d %H:%M")
        report.date_max = clean_df["transaction_timestamp"].max().strftime("%Y-%m-%d %H:%M")

    report.issues_df = pd.DataFrame(issue_records)
    return PreprocessingOutput(clean_df=clean_df, report=report)
