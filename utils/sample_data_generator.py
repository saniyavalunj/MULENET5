"""Deterministic realistic sample and synthetic benchmark dataset generator for MULENET5."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


BANKS = ["Bank A", "Bank B", "Bank C"]
TX_TYPES = ["IMPS", "NEFT", "UPI", "RTGS", "WIRE"]


def _make_tx(
    tx_idx: int,
    sender: str,
    receiver: str,
    amount: float,
    ts: datetime,
    tx_type: str,
    orig_bank: str,
    recv_bank: str,
    status: str = "COMPLETED",
) -> Dict[str, object]:
    return {
        "transaction_id": f"TX_{tx_idx:05d}",
        "sender_account": sender,
        "receiver_account": receiver,
        "transaction_amount": round(float(amount), 2),
        "transaction_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "transaction_type": tx_type,
        "transaction_status": status,
        "originating_bank": orig_bank,
        "receiving_bank": recv_bank,
    }


def generate_benchmark_dataset(
    seed: int = 42,
    scale: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate transaction dataset and account-level ground truth across all 10 scenarios.

    Note: Ground truth labels are for synthetic validation and ablation testing only.
    """
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 11, 1, 8, 0, 0)
    rows: List[Dict[str, object]] = []
    account_labels: Dict[str, Tuple[int, str, str]] = {}
    tx_counter = 1

    def reg(acct: str, is_mule: int, scenario: str, bank: str) -> None:
        if acct not in account_labels:
            account_labels[acct] = (is_mule, scenario, bank)

    # 1. Normal legitimate retail / peer / utility network
    normal_accounts = [f"NORM_{i:03d}" for i in range(1, 36 * scale + 1)]
    for i, acct in enumerate(normal_accounts):
        reg(acct, 0, "Normal Legitimate", BANKS[i % 3])

    num_normal_tx = 220 * scale
    for _ in range(num_normal_tx):
        s_idx, r_idx = rng.choice(len(normal_accounts), size=2, replace=False)
        s_acct = normal_accounts[s_idx]
        r_acct = normal_accounts[r_idx]
        day_offset = int(rng.integers(0, 28))
        hour_offset = int(rng.integers(8, 22))
        minute_offset = int(rng.integers(0, 60))
        ts = base_time + timedelta(days=day_offset, hours=hour_offset, minutes=minute_offset)
        amt = float(rng.uniform(450, 14500))
        rows.append(
            _make_tx(
                tx_counter,
                s_acct,
                r_acct,
                amt,
                ts,
                str(rng.choice(["UPI", "NEFT", "IMPS"])),
                account_labels[s_acct][2],
                account_labels[r_acct][2],
            )
        )
        tx_counter += 1

    # 9. Legitimate high-volume corporate payroll & merchant settlement (False-Positive Test)
    payroll_acct = "CORP_PAYROLL_01"
    merchant_acct = "MERC_RETAIL_01"
    treasury_acct = "CORP_TREASURY_01"
    reg(payroll_acct, 0, "Legitimate High-Volume", "Bank A")
    reg(merchant_acct, 0, "Legitimate High-Volume", "Bank B")
    reg(treasury_acct, 0, "Legitimate High-Volume", "Bank A")

    # Treasury funds payroll once every 14 days; payroll pays 12 employees steadily
    employees = normal_accounts[:12]
    for week in [0, 14]:
        ts_fund = base_time + timedelta(days=week, hours=9)
        rows.append(
            _make_tx(tx_counter, treasury_acct, payroll_acct, 480000.0, ts_fund, "RTGS", "Bank A", "Bank A")
        )
        tx_counter += 1
        for emp_i, emp in enumerate(employees):
            ts_pay = ts_fund + timedelta(hours=6 + (emp_i % 3), minutes=15 * emp_i)
            rows.append(
                _make_tx(
                    tx_counter,
                    payroll_acct,
                    emp,
                    38000.0 + (emp_i * 500),
                    ts_pay,
                    "NEFT",
                    "Bank A",
                    account_labels[emp][2],
                )
            )
            tx_counter += 1

    # Merchant receives small retail payments across 28 days and settles weekly (slow holding time)
    for d in range(28):
        cust = normal_accounts[12 + (d % 15)]
        ts_sale = base_time + timedelta(days=d, hours=11 + (d % 8))
        rows.append(
            _make_tx(
                tx_counter,
                cust,
                merchant_acct,
                float(rng.uniform(1200, 4800)),
                ts_sale,
                "UPI",
                account_labels[cust][2],
                "Bank B",
            )
        )
        tx_counter += 1
        if d % 7 == 6:
            ts_settle = base_time + timedelta(days=d, hours=21)
            rows.append(
                _make_tx(tx_counter, merchant_acct, treasury_acct, 18500.0, ts_settle, "NEFT", "Bank B", "Bank A")
            )
            tx_counter += 1

    # 10. False-positive edge case: legitimate 2-way refund/escrow
    escrow_a, escrow_b = "FP_ESCROW_01", "FP_REFUND_01"
    reg(escrow_a, 0, "False-Positive Edge Case", "Bank B")
    reg(escrow_b, 0, "False-Positive Edge Case", "Bank C")
    rows.append(_make_tx(tx_counter, normal_accounts[0], escrow_a, 22000.0, base_time + timedelta(days=4, hours=10), "NEFT", "Bank A", "Bank B"))
    tx_counter += 1
    rows.append(_make_tx(tx_counter, escrow_a, escrow_b, 22000.0, base_time + timedelta(days=7, hours=14), "NEFT", "Bank B", "Bank C"))
    tx_counter += 1
    rows.append(_make_tx(tx_counter, escrow_b, escrow_a, 5000.0, base_time + timedelta(days=11, hours=16), "NEFT", "Bank C", "Bank B"))
    tx_counter += 1

    # Helper to add suspicious sub-networks (replicated if scale > 1)
    for rep in range(scale):
        sfx = f"_{rep + 1}" if scale > 1 else ""

        # 2. Single money mule behaviour (smurfing in, rapid drain out)
        single_mule = f"MULE_SINGLE{sfx}_01"
        cashout_single = f"CASHOUT_S{sfx}_01"
        reg(single_mule, 1, "Single Money Mule", "Bank B")
        reg(cashout_single, 1, "Single Money Mule", "Bank C")
        victims = [f"VIC_S{sfx}_{k:02d}" for k in range(1, 7)]
        for k, v in enumerate(victims):
            reg(v, 0, "Victim Source", BANKS[k % 3])
            ts_in = base_time + timedelta(days=5 + rep * 2, hours=10, minutes=12 * k)
            rows.append(
                _make_tx(tx_counter, v, single_mule, 14500.0 + k * 500, ts_in, "IMPS", account_labels[v][2], "Bank B")
            )
            tx_counter += 1
        # Rapid drain in 2 tranches within 40 mins
        ts_drain_1 = base_time + timedelta(days=5 + rep * 2, hours=11, minutes=30)
        rows.append(_make_tx(tx_counter, single_mule, cashout_single, 48000.0, ts_drain_1, "IMPS", "Bank B", "Bank C"))
        tx_counter += 1
        rows.append(_make_tx(tx_counter, single_mule, cashout_single, 41500.0, ts_drain_1 + timedelta(minutes=22), "IMPS", "Bank B", "Bank C"))
        tx_counter += 1

        # 3 & 8. Multiple connected mule syndicate + cross-bank ring
        ring_mules = [f"MULE_RING{sfx}_{k:02d}" for k in range(1, 6)]
        ring_banks = ["Bank A", "Bank B", "Bank C", "Bank A", "Bank B"]
        for m, b in zip(ring_mules, ring_banks):
            reg(m, 1, "Connected Mule Ring", b)

        ring_start = base_time + timedelta(days=9 + rep * 2, hours=13)
        # External illicit feed into ring_mules[0] and ring_mules[1]
        for idx, ext in enumerate([f"FEED_R{sfx}_01", f"FEED_R{sfx}_02"]):
            reg(ext, 1, "Connected Mule Ring", BANKS[idx])
            rows.append(
                _make_tx(tx_counter, ext, ring_mules[idx], 75000.0, ring_start + timedelta(minutes=10 * idx), "WIRE", BANKS[idx], ring_banks[idx])
            )
            tx_counter += 1

        # Coordinated intra-ring transfers (split + cross-bank)
        hops = [
            (0, 2, 42000.0, 25),
            (0, 3, 31000.0, 40),
            (1, 2, 36000.0, 45),
            (1, 4, 35000.0, 60),
            (2, 3, 39000.0, 80),
            (2, 4, 37500.0, 95),
            (3, 4, 67000.0, 120),
            (4, 0, 52000.0, 150),  # Closes cross-bank cycle
        ]
        for u, v, amt, mins in hops:
            rows.append(
                _make_tx(
                    tx_counter,
                    ring_mules[u],
                    ring_mules[v],
                    amt,
                    ring_start + timedelta(minutes=mins),
                    "IMPS",
                    ring_banks[u],
                    ring_banks[v],
                )
            )
            tx_counter += 1

        # 4. Explicit circular transaction patterns (A -> B -> C -> D -> A)
        cyc_nodes = [f"CYC{sfx}_{c}" for c in ["A", "B", "C", "D"]]
        cyc_banks = ["Bank A", "Bank B", "Bank C", "Bank A"]
        for cn, cb in zip(cyc_nodes, cyc_banks):
            reg(cn, 1, "Circular Transaction", cb)

        for cycle_round in range(2):
            c_start = base_time + timedelta(days=12 + cycle_round * 3 + rep, hours=14)
            amt = 96000.0 - cycle_round * 6000.0
            for step_i in range(4):
                u = cyc_nodes[step_i]
                v = cyc_nodes[(step_i + 1) % 4]
                rows.append(
                    _make_tx(
                        tx_counter,
                        u,
                        v,
                        amt - step_i * 2200.0,
                        c_start + timedelta(minutes=45 * step_i),
                        "RTGS",
                        cyc_banks[step_i],
                        cyc_banks[(step_i + 1) % 4],
                    )
                )
                tx_counter += 1

        # 5 & 6. Layering through intermediaries + Rapid pass-through transfers
        layer_chain = [f"LAY_SRC{sfx}", f"LAY_M1{sfx}", f"LAY_M2{sfx}", f"LAY_M3{sfx}", f"LAY_M4{sfx}", f"LAY_SINK{sfx}"]
        layer_banks = ["Bank A", "Bank B", "Bank C", "Bank A", "Bank B", "Bank C"]
        for ln, lb in zip(layer_chain, layer_banks):
            reg(ln, 1, "Multi-Hop Layering", lb)

        l_start = base_time + timedelta(days=15 + rep * 2, hours=9)
        l_amt = 128000.0
        for i in range(len(layer_chain) - 1):
            rows.append(
                _make_tx(
                    tx_counter,
                    layer_chain[i],
                    layer_chain[i + 1],
                    l_amt - i * 3500.0,
                    l_start + timedelta(minutes=35 * i),
                    "IMPS",
                    layer_banks[i],
                    layer_banks[i + 1],
                )
            )
            tx_counter += 1
        # Rapid pass-through side branch from LAY_M2 -> LAY_ALT -> LAY_SINK
        alt_mule = f"MULE_PASS{sfx}_01"
        reg(alt_mule, 1, "Rapid Pass-Through", "Bank A")
        rows.append(_make_tx(tx_counter, layer_chain[1], alt_mule, 44000.0, l_start + timedelta(minutes=55), "UPI", "Bank B", "Bank A"))
        tx_counter += 1
        rows.append(_make_tx(tx_counter, alt_mule, layer_chain[-1], 42500.0, l_start + timedelta(minutes=75), "IMPS", "Bank A", "Bank C"))
        tx_counter += 1

        # 7. Mule activation and abandonment (Dormant Days 1-14, Burst Days 16-19, Abandoned Days 20-28)
        dorm_mule_1 = f"MULE_DORM{sfx}_01"
        dorm_mule_2 = f"MULE_DORM{sfx}_02"
        reg(dorm_mule_1, 1, "Activation & Abandonment", "Bank C")
        reg(dorm_mule_2, 1, "Activation & Abandonment", "Bank A")

        # Day 1 tiny dormant test transaction
        rows.append(_make_tx(tx_counter, normal_accounts[5], dorm_mule_1, 150.0, base_time + timedelta(days=0, hours=15), "UPI", "Bank A", "Bank C"))
        tx_counter += 1
        rows.append(_make_tx(tx_counter, normal_accounts[6], dorm_mule_2, 200.0, base_time + timedelta(days=1, hours=12), "UPI", "Bank B", "Bank A"))
        tx_counter += 1

        # Days 16-19 sudden activation & burst across 6 senders -> dorm_mule_1 -> dorm_mule_2 -> sink
        for burst_i in range(6):
            sender_v = normal_accounts[18 + (burst_i % 8)]
            ts_b = base_time + timedelta(days=16 + (burst_i // 2), hours=10 + burst_i, minutes=10)
            rows.append(
                _make_tx(tx_counter, sender_v, dorm_mule_1, 24000.0 + burst_i * 1200, ts_b, "IMPS", account_labels[sender_v][2], "Bank C")
            )
            tx_counter += 1
            rows.append(
                _make_tx(tx_counter, dorm_mule_1, dorm_mule_2, 23200.0 + burst_i * 1100, ts_b + timedelta(minutes=28), "IMPS", "Bank C", "Bank A")
            )
            tx_counter += 1
            rows.append(
                _make_tx(tx_counter, dorm_mule_2, layer_chain[-1], 22800.0 + burst_i * 1050, ts_b + timedelta(minutes=52), "NEFT", "Bank A", "Bank C")
            )
            tx_counter += 1
        # Days 20-28: no transactions for dorm_mule_1 / dorm_mule_2 (abandoned!)

        # 11. Mixed legitimate and suspicious funds (30%-85% mixed taint demonstration)
        mixed_1 = f"MULE_MIXED{sfx}_01"
        mixed_2 = f"MULE_MIXED{sfx}_02"
        mixed_3 = f"MULE_MIXED{sfx}_03"
        reg(mixed_1, 1, "Mixed Legitimate & Suspicious Funds", "Bank B")
        reg(mixed_2, 1, "Mixed Legitimate & Suspicious Funds", "Bank C")
        reg(mixed_3, 1, "Mixed Legitimate & Suspicious Funds", "Bank A")

        # Legitimate baseline inflows into mixed_1 (₹60,000), mixed_2 (₹45,000), mixed_3 (₹18,000)
        for k in range(3):
            rows.append(_make_tx(tx_counter, normal_accounts[2 + k], mixed_1, 20000.0, base_time + timedelta(days=2 + k * 3, hours=11), "NEFT", account_labels[normal_accounts[2 + k]][2], "Bank B"))
            tx_counter += 1
            rows.append(_make_tx(tx_counter, normal_accounts[8 + k], mixed_2, 15000.0, base_time + timedelta(days=3 + k * 4, hours=13), "UPI", account_labels[normal_accounts[8 + k]][2], "Bank C"))
            tx_counter += 1
        rows.append(_make_tx(tx_counter, normal_accounts[14], mixed_3, 18000.0, base_time + timedelta(days=6, hours=12), "NEFT", account_labels[normal_accounts[14]][2], "Bank A"))
        tx_counter += 1

        # Suspicious inflows commingled with legitimate balances & rapidly layered onward
        t_mix = l_start + timedelta(hours=4)
        rows.append(_make_tx(tx_counter, layer_chain[0], mixed_1, 40000.0, t_mix, "IMPS", layer_banks[0], "Bank B"))
        tx_counter += 1
        rows.append(_make_tx(tx_counter, mixed_1, mixed_2, 70000.0, t_mix + timedelta(minutes=35), "IMPS", "Bank B", "Bank C"))
        tx_counter += 1
        rows.append(_make_tx(tx_counter, layer_chain[0], mixed_3, 82000.0, t_mix + timedelta(minutes=50), "RTGS", layer_banks[0], "Bank A"))
        tx_counter += 1
        rows.append(_make_tx(tx_counter, mixed_3, layer_chain[-1], 88000.0, t_mix + timedelta(minutes=80), "IMPS", "Bank A", layer_banks[-1]))
        tx_counter += 1

        # 12. Recently ACTIVATED (still active in late window, NOT abandoned) + Micro-volume mule
        act_mule = f"MULE_ACT{sfx}_01"
        reg(act_mule, 1, "Recently Activated Mule", "Bank B")
        rows.append(_make_tx(tx_counter, normal_accounts[4], act_mule, 350.0, base_time + timedelta(days=2, hours=10), "UPI", "Bank A", "Bank B"))
        tx_counter += 1
        for a_i in range(4):
            ts_a = base_time + timedelta(days=24 + (a_i // 2), hours=11 + a_i * 2)
            src_n = normal_accounts[20 + a_i]
            rows.append(_make_tx(tx_counter, src_n, act_mule, 16500.0 + a_i * 800, ts_a, "IMPS", account_labels[src_n][2], "Bank B"))
            tx_counter += 1
            rows.append(_make_tx(tx_counter, act_mule, cashout_single, 15800.0 + a_i * 700, ts_a + timedelta(minutes=25), "IMPS", "Bank B", "Bank C"))
            tx_counter += 1

        micro_a, micro_b = f"MULE_MICRO{sfx}_01", f"MULE_MICRO{sfx}_02"
        reg(micro_a, 1, "Micro-Volume Layering", "Bank A")
        reg(micro_b, 1, "Micro-Volume Layering", "Bank C")
        for m_i in range(4):
            ts_m = base_time + timedelta(days=21 + (m_i // 2), hours=14 + m_i)
            v_n = normal_accounts[10 + m_i]
            rows.append(_make_tx(tx_counter, v_n, micro_a, 5200.0 + m_i * 400, ts_m, "UPI", account_labels[v_n][2], "Bank A"))
            tx_counter += 1
            rows.append(_make_tx(tx_counter, micro_a, micro_b, 5000.0 + m_i * 350, ts_m + timedelta(minutes=18), "UPI", "Bank A", "Bank C"))
            tx_counter += 1
            rows.append(_make_tx(tx_counter, micro_b, cashout_single, 4800.0 + m_i * 320, ts_m + timedelta(minutes=40), "IMPS", "Bank C", "Bank C"))
            tx_counter += 1

        # 13. Legitimate accounts connected to suspicious accounts (Risk Propagation False-Positive Guard)
        landlord = f"LEGIT_LANDLORD{sfx}_01"
        vendor = f"LEGIT_VENDOR{sfx}_01"
        reg(landlord, 0, "Legitimate Connected to Mule", "Bank A")
        reg(vendor, 0, "Legitimate Connected to Mule", "Bank B")
        # Normal tenants/customers + single ordinary rent/purchase from a flagged mule
        for k in range(5):
            ten = normal_accounts[k]
            rows.append(_make_tx(tx_counter, ten, landlord, 16000.0, base_time + timedelta(days=1 + k * 5, hours=10), "NEFT", account_labels[ten][2], "Bank A"))
            tx_counter += 1
            rows.append(_make_tx(tx_counter, ten, vendor, 2800.0 + k * 250, base_time + timedelta(days=2 + k * 4, hours=15), "UPI", account_labels[ten][2], "Bank B"))
            tx_counter += 1
        rows.append(_make_tx(tx_counter, ring_mules[0], landlord, 15000.0, base_time + timedelta(days=18, hours=12), "NEFT", ring_banks[0], "Bank A"))
        tx_counter += 1
        rows.append(_make_tx(tx_counter, single_mule, vendor, 3200.0, base_time + timedelta(days=19, hours=16), "UPI", "Bank B", "Bank B"))
        tx_counter += 1

    tx_df = pd.DataFrame(rows).sort_values("transaction_timestamp").reset_index(drop=True)
    # Re-assign clean sequential TX IDs in chronological order
    tx_df["transaction_id"] = [f"TX_{i + 1:05d}" for i in range(len(tx_df))]

    gt_rows = [
        {
            "account_id": acct,
            "is_mule_ground_truth": info[0],
            "scenario_type": info[1],
            "assigned_bank": info[2],
        }
        for acct, info in sorted(account_labels.items())
    ]
    gt_df = pd.DataFrame(gt_rows)
    return tx_df, gt_df


def write_default_datasets(data_dir: Path | str = "data") -> Dict[str, Path]:
    """Generate and persist sample_transactions.csv, synthetic_transactions.csv, and ground truth."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_tx, sample_gt = generate_benchmark_dataset(seed=42, scale=1)
    synth_tx, synth_gt = generate_benchmark_dataset(seed=108, scale=2)

    paths = {
        "sample_transactions": out_dir / "sample_transactions.csv",
        "sample_ground_truth": out_dir / "sample_ground_truth.csv",
        "synthetic_transactions": out_dir / "synthetic_transactions.csv",
        "synthetic_ground_truth": out_dir / "synthetic_ground_truth.csv",
    }
    sample_tx.to_csv(paths["sample_transactions"], index=False)
    sample_gt.to_csv(paths["sample_ground_truth"], index=False)
    synth_tx.to_csv(paths["synthetic_transactions"], index=False)
    synth_gt.to_csv(paths["synthetic_ground_truth"], index=False)
    return paths


if __name__ == "__main__":
    created = write_default_datasets(Path(__file__).resolve().parent.parent / "data")
    for k, p in created.items():
        print(f"{k}: {p}")
