# MULENET5 — AI-Powered Money Mule Network Detection & Investigation Platform

**Uncover the Network. Follow the Money.**

MULENET5 is an end-to-end financial crime intelligence and forensic investigation platform designed to detect coordinated money mule networks, layering chains, circular laundering flows, and suspicious account lifecycles from transactional datasets.

---

## 1. Problem Statement & Core Objective

Conventional fraud detection engines often score transactions or bank accounts in isolation. Money mule syndicates exploit this blind spot by splitting illicit proceeds across intermediary accounts, rapidly forwarding funds within minutes or hours, circulating value across banks to obscure provenance, and abandoning activated accounts after short bursts.

MULENET5 shifts detection from isolated transaction alerts to **network-level, temporal financial intelligence**:

```
CSV Ingestion -> Validation & Cleaning -> Directed Temporal MultiDiGraph
  -> Cycles / Multi-Hop Chains / Louvain Communities -> Feature Engineering
  -> Rule Engine + Isolation Forest (SHAP Attribution) -> Proportional Taint Flow
  -> 4-Stage Mule Lifecycle -> Risk Propagation -> Consolidated Cases -> Interactive Dashboard & Simulations
```

---

## 2. Key Features & Seven Innovations

1. **Taint Score & Money Flow Propagation (`modules/taint_analysis.py`)**: Chronological, proportional commingled-fund accounting with per-hop attenuation (`0.95` default) that avoids double-counting and traces suspicious-origin principal through Sankey diagrams.
2. **Freeze / Network Disruption Simulator (`modules/freeze_simulator.py`)**: Uses NetworkX max-flow / min-cut and greedy choke-point ranking to estimate how hypothetical account restrictions disrupt suspicious flow and exposes remaining bypass routes.
3. **Automatic Investigation Case Grouping (`modules/case_generation.py`)**: Consolidates dozens of individual account alerts into connected multi-account cases using direct links, shared cycles/chains, and community structure, persisted with analyst dispositions in SQLite.
4. **Explainable & Counterfactual Detection (`modules/anomaly_detection.py`, `modules/counterfactual.py`)**: Combines transparent rule triggers, SHAP `TreeExplainer` attributions on Isolation Forest, and controlled counterfactual feature perturbation probes.
5. **Time-Travel Transaction Replay (`modules/temporal_analysis.py`)**: Interactive chronological timeline slider with Play/Pause controls and strict past-only graph snapshots (`t <= cutoff`) to prevent future information leakage.
6. **Simulated Multi-Bank Intelligence (`modules/multi_bank.py`)**: Compares isolated siloed detection across `Bank A`, `Bank B`, and `Bank C` against combined cross-bank graph intelligence.
7. **Money Mule Lifecycle Tracking (`modules/lifecycle_tracking.py`)**: Window-based behavioral state machine distinguishing steady legitimate cadence from `DORMANT -> ACTIVATED -> BURST -> ABANDONED` mule trajectories.

---

## 3. Technology Stack

- **Backend & Data Processing:** Python 3.11+, Pandas, NumPy, SQLite
- **Graph Analytics:** NetworkX (`MultiDiGraph`, SCCs, chronological cycle walks, temporal DFS multi-hop chains, Louvain communities, degree/betweenness/PageRank, max-flow)
- **Machine Learning & Explainability:** Scikit-learn (`IsolationForest`, `StandardScaler`), SHAP (`TreeExplainer`), XGBoost (chronological holdout benchmark when ground-truth labels exist), controlled counterfactual perturbation
- **Frontend & Visualization:** Streamlit, Plotly (interactive click-to-inspect network graph, Sankey flows, editorial charts), custom restrained Swiss-inspired light CSS
- **Reporting & Testing:** `fpdf2` (PDF executive report), CSV/JSON exports, `pytest`

---

## 4. System Architecture

```text
MULENET5/
├── app.py                          # Streamlit entry point & sidebar navigation
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment template (no secrets committed)
├── .gitignore                      # Excludes .venv, .env, SQLite DBs, caches
├── README.md
├── data/
│   ├── sample_transactions.csv     # Built-in 334-tx dataset (10 test scenarios)
│   ├── sample_ground_truth.csv     # Synthetic ground-truth labels for ablation
│   ├── synthetic_transactions.csv  # Larger 660+ tx benchmark dataset
│   └── synthetic_ground_truth.csv
├── modules/
│   ├── data_ingestion.py           # CSV parsing & PaySim/AMLSim alias mapping
│   ├── preprocessing.py            # Validation, deduplication & audit report
│   ├── graph_builder.py            # Directed weighted temporal MultiDiGraph
│   ├── graph_analysis.py           # Centrality & rapid multi-hop layering chains
│   ├── cycle_detection.py          # SCC-pruned chronological cycle detection
│   ├── community_detection.py      # Weighted Louvain community detection
│   ├── feature_engineering.py      # Holding time, burstiness, smurfing, cross-bank
│   ├── anomaly_detection.py        # Domain rules + Isolation Forest + SHAP
│   ├── risk_scoring.py             # Multi-level scoring & asymmetric propagation
│   ├── taint_analysis.py           # Time-ordered proportional taint accounting
│   ├── lifecycle_tracking.py       # 4-stage mule lifecycle state machine
│   ├── case_generation.py          # Connected alert-to-case consolidation
│   ├── temporal_analysis.py        # Daily/weekly trends & past-only snapshots
│   ├── freeze_simulator.py         # Max-flow disruption & choke-point simulator
│   ├── counterfactual.py           # Hypothetical feature perturbation probes
│   ├── multi_bank.py               # Siloed vs combined 3-bank simulation
│   ├── evaluation.py               # Ablation metrics & chronological XGBoost test
│   ├── storage.py                  # SQLite case dispositions & run history
│   └── pipeline.py                 # Unified end-to-end pipeline orchestrator
├── dashboard/
│   ├── styles.py                   # Institutional light-mode CSS & Plotly theme
│   ├── graph_viz.py                # Interactive directional Plotly graph engine
│   ├── overview.py                 # Page 1: Financial Network Intelligence
│   ├── data_upload.py              # Page 2: Data Ingestion & Preprocessing
│   ├── network_view.py             # Page 3: Network Explorer + Node Inspector
│   ├── suspicious_accounts.py      # Page 4: Risk Register & SHAP Dossier
│   ├── network_intelligence.py     # Page 5: Communities, Cycles, Chains, Centrality
│   ├── investigations.py           # Page 6: Investigation Case Management
│   ├── taint_dashboard.py          # Page 7: Taint Flow & Sankey Diagram
│   ├── time_replay.py              # Page 8: Forensic Timeline Replay
│   ├── simulation_lab.py           # Page 9: Freeze, Counterfactual, Multi-Bank, Eval
│   └── reports.py                  # Page 10: PDF, CSV, JSON & Markdown Exports
├── utils/
│   ├── config.py                   # Palette, risk weights, thresholds
│   ├── helpers.py                  # Formatting & safe math utilities
│   └── sample_data_generator.py    # Deterministic 10-scenario generator
└── tests/
    ├── test_graph.py
    ├── test_detection.py
    └── test_taint.py
```

---

## 5. Installation & Setup

```bash
# 1. Navigate into the project directory
cd MULENET5

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure local environment variables
cp .env.example .env
```

---

## 6. How to Run the Project

```bash
streamlit run app.py
```

Run the automated test suite:

```bash
pytest -v
```

---

## 7. Dataset Format & Sample Data

MULENET5 ships with two ready-to-explore datasets (`data/sample_transactions.csv` and `data/synthetic_transactions.csv`) covering 10 scenarios: normal peer transfers, single smurfing mule, connected mule ring, chronological circular laundering, multi-hop layering, rapid pass-through, dormant activation & abandonment, cross-bank chains, legitimate high-volume corporate payroll/merchants, and false-positive escrow edge cases.

**Expected CSV Schema:**
- Required: `transaction_id`, `sender_account`, `receiver_account`, `transaction_amount`, `transaction_timestamp`
- Optional: `transaction_type`, `transaction_status`, `originating_bank`, `receiving_bank`
- Public dataset support: Automatic alias mapping for **PaySim** (`step`, `type`, `amount`, `nameOrig`, `nameDest`) and **IBM AMLSim** exports.

---

## 8. Screenshots

> Run `streamlit run app.py` and capture views of **Financial Network Intelligence**, **Network Explorer**, **Taint Analysis (Sankey)**, **Timeline Replay**, and **Simulation Lab** for your presentation deck.

---

## 9. Assumptions, Guardrails & Limitations

- **Investigative Priority, Not Legal Proof:** Risk scores, taint percentages, and anomaly flags prioritize human review; they do not establish criminal guilt.
- **Synthetic Benchmark Notice:** Built-in ablation metrics (Precision, Recall, F1, PR-AUC) are evaluated on synthetic test scenarios and must not be represented as production banking performance.
- **Simulated Multi-Bank Mode:** The 3-bank comparison partitions transactions analytically to illustrate cross-bank visibility gains; it does not implement cryptographic MPC or live federated protocols.
- **Simulation Only:** The Freeze Simulator computes hypothetical max-flow reductions and never executes real account freezes.

---

## 10. Future Scope

- Privacy-preserving federated graph learning and PSI (Private Set Intersection) for real inter-bank intelligence sharing.
- Streaming Kafka / Flink ingestion for sub-second pass-through alerting.
- Graph Neural Network (Temporal GNN) scoring alongside Isolation Forest.
- SAR (Suspicious Activity Report) regulatory XML/FINCEN template export.
