# Phase 5 — Implementation Roadmap

## Module Breakdown (Priority Order)

### P0: Data Foundation (Must Have — Day 1)

| Module | Tasks | Est. Time | Dependencies |
|--------|-------|-----------|--------------|
| **D1 — Data Loading & Cleaning** | Load CSV, type conversion, handle NULLs, filter test_demo (2 records), standardize column names | 1 hr | pandas |
| **D2 — Feature Engineering** | Temporal: hour, dayofweek, month, is_weekend, time-of-day slot. Spatial: corridor encoding, police station encoding. Target: priority → binary, requires_road_closure → binary, resolution_time → log(minutes). Event cause: 16 categories → group rare causes | 2 hr | D1 |
| **D3 — Train/Validation Split** | Stratified split by priority + cause (maintain class balance). 80/20 split. Temporal split as alternative (train: Jun-Mar, test: Apr) | 0.5 hr | D2 |

**Deliverable:** Clean DataFrame, feature matrix X, target vector(s) y

---

### P1: Core ML Pipeline (Must Have — Day 1-2)

| Module | Tasks | Est. Time | Dependencies |
|--------|-------|-----------|--------------|
| **M1 — Baseline XGBoost (Tabular Only)** | Train XGBClassifier for priority. Train XGBClassifier for closure. Train XGBRegressor for resolution_time. Hyperparameter tuning (random search, 50 iterations). 5-fold cross-validation | 3 hr | D3 |
| **M2 — Evaluation** | Metrics: Accuracy, Precision, Recall, F1, AUC-ROC for classification; MAE, RMSE, R² for regression. Confusion matrix. Feature importance (SHAP) | 1 hr | M1 |
| **M3 — Ensemble Refinement** | Calibrate probabilities (Platt scaling). Threshold optimization via Youden's J statistic. Handle class imbalance (SMOTE or class_weight) | 1.5 hr | M2 |

**Deliverable:** Trained XGBoost models, performance metrics, feature importance report

---

### P2: LLM Text Embeddings (High Impact — Day 2)

| Module | Tasks | Est. Time | Dependencies |
|--------|-------|-----------|--------------|
| **E1 — Text Preprocessing** | Extract description field. Remove [PERSON], [LOCATION], [PHONE] tokens. Lowercase. Optionally translate Kannada → English (via googletrans or skip) | 1 hr | D1 |
| **E2 — Embedding Generation** | Load LaBSE (multilingual, 512-d, ~1.8GB). Or use all-MiniLM-L6-v2 (384-d, ~80MB). Generate embeddings for all 6753 descriptions. Mean pooling | 1-2 hr | E1 |
| **E3 — Embedding + Tabular Fusion** | Concatenate embeddings with tabular features. Retrain XGBoost. Compare performance vs tabular-only. If no gain → keep tabular-only as primary | 1 hr | E2, M1 |

**Deliverable:** Embedding-enhanced XGBoost, ablation study results

---

### P3: Resource Optimization Engine (High Impact — Day 3)

| Module | Tasks | Est. Time | Dependencies |
|--------|-------|-----------|--------------|
| **O1 — Supply Model** | List police stations from dataset (54). Compute historical capacity: events handled per station. Normalize to "available officers per shift" | 1 hr | D1 |
| **O2 — Demand Model** | For each corridor: predicted severity (from XGBoost) × event frequency = demand weight. Road closure events → weight × 2. Corridors without events → demand = 0 | 1 hr | M1 |
| **O3 — Linear Program** | Decision variables: Xᵢⱼ = officers from station i to corridor j. Constraints: supply ≤ capacity, demand ≥ predicted need. Objective: minimize Σ(severity × coverage_gap). Solver: pulp/CBC | 2 hr | O1, O2 |
| **O4 — Recommendation Rules** | severity=CRITICAL → 4+ officers, 10 barricades. severity=HIGH → 2-3 officers, 5 barricades. severity=MODERATE → 1 officer, 2 barricades. closure=TRUE → add diversion flag | 1 hr | M1 |

**Deliverable:** LP optimizer, recommendation rule engine, sample output: "Mysore Road → 3 officers, 5 barricades, divert 15%"

---

### P4: Post-Event Learning Loop (Medium Impact — Day 3-4)

| Module | Tasks | Est. Time | Dependencies |
|--------|-------|-----------|--------------|
| **L1 — Prediction Logger** | JSON schema: prediction_id, event_id, timestamp, predicted_severity, actual_severity, predicted_officers, actual_officers_deployed (if available), feature_hash | 0.5 hr | M1, O4 |
| **L2 — Feedback Aggregator** | Compare predicted vs actual for closed events. Compute accuracy drift over time. Flag if rolling accuracy drops below threshold (e.g., <70%) | 1 hr | L1 |
| **L3 — Incremental Retrain** | Weekly retrain trigger: concatenate new labeled events + existing training data. Or: last-N-days sliding window. Log accuracy improvement | 1 hr | L2 |

**Deliverable:** Feedback loop with retraining trigger, accuracy drift dashboard

---

### P5: Demo Application (Critical — Day 4-5)

| Module | Tasks | Est. Time | Dependencies |
|--------|-------|-----------|--------------|
| **U1 — Streamlit/FastAPI Backend** | Load trained models, LP optimizer, rules. REST endpoints: /predict, /recommend, /feedback, /dashboard | 3 hr | M1, O4, L1 |
| **U2 — Streamlit Frontend** | Input form: event_type, cause, location, corridor, time. Output: predicted impact (severity, closure probability, resolution time). Recommendations: officers, barricades, diversion. Map visualization (folium/plotly): corridor heatmap with resource markers | 4 hr | U1 |
| **U3 — Map Visualization** | Choropleth of corridors colored by predicted severity. Police station markers with capacity info. Recommended deployment arrows. Historical hotspot overlay | 2 hr | U2 |

**Deliverable:** Working Streamlit demo app

---

### P6: Post-Event Demo & Write-Up (Critical — Day 5)

| Module | Tasks | Est. Time | Dependencies |
|--------|-------|-----------|--------------|
| **W1 — Architecture Document** | Adopt docs/ files already generated | 0.5 hr | All |
| **W2 — Demo Video Recording** | Script: Problem → Data → Model → Recommendations → Learning Loop. Record 3-5 min walkthrough | 2 hr | U3 |
| **W3 — Prediction Examples** | Run 5-10 test events through pipeline. Show before/after. Include one planned event (IPL match) | 1 hr | M1, O4 |

**Deliverable:** Submission package

---

## Dependency Graph

```
D1 (Data Loading)
 ├── D2 (Feature Engineering)
 │    └── D3 (Train/Val Split)
 │         ├── M1 (Baseline XGBoost) ──┐
 │         │    └── M2 (Evaluation)     ├── O3 (Linear Program) ──┐
 │         │         └── M3 (Refinement)│                         │
 │         └── E1 (Text Preprocessing)  │                         │
 │              └── E2 (Embeddings) ────┤                         │
 │                   └── E3 (Fusion) ───┘                         │
 │                        ├── O1 (Supply Model) ─────────────────┤ │
 │                        └── O2 (Demand Model) ─────────────────┘ │
 │                             └── O4 (Recommendation Rules) ─────┤
 │                                  └── U1 (Backend API) ─────────┤
 │                                       └── U2/U3 (Frontend/Map) │
 └── L1 (Prediction Logger) ── L2 (Feedback Aggregator) ── L3 (Retrain)
```

## Critical Path (What Must Ship)

Day 1: D1 → D2 → D3 → M1 → M2 → M3 → E1
Day 2: E2 → E3 → O1 → O2 → O3 (core pipeline working)
Day 3: O4 → L1 → L2 → U1 (backend complete)
Day 4: U2 → U3 (demo app functional)
Day 5: W1 → W2 → W3 (submission ready)

## Risk Mitigation Timeline

| Day | If Behind Schedule | Sacrifice |
|-----|-------------------|-----------|
| 2 | LLM embeddings delayed | Skip E2/E3. Tabular-only XGBoost is acceptable. |
| 3 | LP not converging | Replace with heuristic: severity × historical deployment table. |
| 4 | UI too complex | Minimal CLI demo + save outputs to static HTML. |
| 5 | Post-event loop | Drop L3. Show L1-L2 design diagram instead. |
