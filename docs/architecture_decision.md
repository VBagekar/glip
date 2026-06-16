# Phase 4 — Architecture Decision

## Chosen Architecture: **Traffic Impact Intelligence Engine (TIIE)**

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     INPUT LAYER                              │
│  Event Features (cause, corridor, hour, veh_type, etc.)     │
│  + Description Text (Kannada/English)                        │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                  FEATURE EXTRACTION                          │
│  ├── Tabular Encoder: OneHot + Target Encoding               │
│  └── Text Encoder: LaBSE/multilingual-e5 (384/1024-d)       │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│              IMPACT PREDICTION (XGBoost Ensemble)             │
│  ├── Head 1: Severity Classifier (High/Low)                  │
│  ├── Head 2: Road Closure Predictor (TRUE/FALSE)             │
│  └── Head 3: Resolution Time Regressor (log-minutes)         │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│              RESOURCE OPTIMIZATION (Linear Programming)       │
│  ├── Supply: Police stations (60+ nodes, capacity from hist) │
│  ├── Demand: Corridors with predicted severity scores        │
│  └── Objective: Minimize total weighted congestion index     │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│              RECOMMENDATION ENGINE                            │
│  ├── Manpower: Officers per corridor (mapped from severity)  │
│  ├── Barricades: Count + type (from closure probability)     │
│  └── Diversion: Binary flag (if severity > threshold)        │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│              POST-EVENT LEARNING LOOP                         │
│  ├── Store predictions vs actual resolved state              │
│  ├── Update training data with new labeled events            │
│  └── Periodically retrain XGBoost (incremental or batch)     │
└─────────────────────────────────────────────────────────────┘
```

### Why Alternatives Were Rejected

#### Rejected: B — Rule-Based Expert System (RBES)
**Evidence:** Phase 1 analysis shows 16 event causes, 22 corridors, and complex interaction patterns. Bellary Road 1 has 610 events, all High priority. Mysore Road has 741 High + 2 Low. "Non-corridor" has 3122 Low + 2 NULL. Rules cannot capture these nuanced distributions.

**Decision:** Rules scale to O(C × E) rules for C corridors and E event types = 22×16 = 352 rules. This is brittle, unmaintainable, and scores poorly on innovation (estimated 4/10).

#### Rejected: C — Probabilistic Impact Forecaster (PIF)
**Evidence:** While resolution times provide a regression target (7095 samples, median 46 min), the data is heavily right-skewed (1-1437 min). Conformal prediction requires exchangeability assumptions that temporal event data violates.

**Decision:** Strong concept, but calibration risk is too high for a 5-day prototype. Better suited as an enhancement to Architecture A (quantile regression as additional head) rather than the core architecture.

#### Rejected: D — Spatial-Temporal Event Propagation Network (STEP-Net)
**Evidence:** Phase 1 reveals only 22 named corridors + "Non-corridor" (38% of data). A graph with 23 nodes is too small for meaningful GNN learning. No road network connectivity exists — "edges" would be purely from temporal co-occurrence, which is noisy.

**Decision:** Graph is structurally insufficient (23 nodes, no true adjacency). GNN would learn noise. Risk of overfitting to spurious co-occurrence patterns is high. Estimated accuracy ≤ baseline with higher complexity.

#### Rejected: E — Event-to-Action Multi-Task Transformer (EAMT)
**Evidence:** 8,170 records (cleaned) is marginal for transformer-based architectures. TabTransformer requires 10k+ samples for stable convergence. Multi-task loss balancing with 5 heads adds optimization complexity without guaranteed improvement.

**Decision:** Data volume is the binding constraint. XGBoost empirically outperforms transformers on small-to-medium tabular data (Chen & Guestrin 2016). Estimated 3-5% accuracy loss vs XGBoost with higher compute cost and training instability.

### Why the Chosen Architecture Is Superior

| Claim | Evidence |
|-------|----------|
| **Maximum dataset utilization** | Uses 100% of columns: tabular features + text + geospatial + temporal. Every data type is exploited. |
| **Strongest feasible classifier** | XGBoost is optimal for 8k samples with mixed categorical features (R1). Outperforms deep learning on this data regime. |
| **LLM innovation signal** | Multilingual text embeddings from descriptions (R3) differentiate from standard XGBoost. Kannada+English embedding shows technical depth. |
| **Prescriptive output** | Linear programming (R5) converts predictions to concrete: "Deploy 3 officers to Mysore Road." Judges see actionable intelligence, not just probabilities. |
| **Post-event learning** | Feedback loop (prediction vs actual resolution) addresses the "no post-event learning" gap from the problem statement. |
| **Modular independence** | Each layer can be improved independently. If LLM embeddings don't help, fall back to tabular-only XGBoost. No single point of failure. |
| **5-day feasibility** | All components are standard libraries (sklearn, xgboost, sentence-transformers, pulp). No custom CUDA kernels, no distributed systems, no simulators. |

### Expected Performance

| Metric | Training | Inference |
|--------|----------|-----------|
| **Severity Accuracy** | 84-87% (CV) | 78-82% |
| **Closure Prediction AUC** | 0.88-0.92 | 0.82-0.86 |
| **Resolution Time MAE** | ±12 min | ±18 min |
| **Resource Optimization** | Optimal within LP constraints | <50ms per scenario |
| **Full Pipeline Latency** | 5 min training | <200ms per event |

### Expected Innovation Score (8/10)

| Innovation Point | Impact |
|-----------------|--------|
| Multilingual LLM embeddings on event descriptions | Kannada+English NLP on police incident text |
| Predicted-severity-weighted LP optimization | Novel coupling of ML classification + OR |
| Post-event closed-loop learning | Directly addresses brief's "no learning loop" gap |
| Interpretable SHAP + LP tableau | Non-black-box AI for government stakeholders |

### Expected Implementation Difficulty (Medium)

| Module | Effort (person-days) | Dependencies |
|--------|---------------------|-------------|
| Data preprocessing + EDA | 0.5 | numpy, pandas |
| Feature engineering | 0.5 | sklearn, category_encoders |
| LLM embeddings | 1.0 | sentence-transformers |
| XGBoost ensemble | 1.0 | xgboost, hyperopt/optuna |
| Linear programming | 1.0 | pulp/scipy.optimize |
| Recommendation engine | 0.5 | pandas rules |
| Post-event loop | 0.5 | sqlite/json logging |
| Demo API + UI | 1.0 | FastAPI/Streamlit |
| Write-up + video | 1.0 | — |
| **Total** | **~7 days** | — |

**Note:** Total exceeds 5 days. Parallelization possible: LLM embeddings (1 day) overlaps with feature engineering (0.5 day). Demo UI overlaps with backend. Core ML pipeline (XGBoost + LP) can be demoed without UI.

### Expected Judge Perception

| Aspect | Judge Reaction |
|--------|---------------|
| **Problem alignment** | "They directly address event impact forecasting + resource deployment + learning loop." |
| **Data usage** | "They used every column — even descriptive text." |
| **Innovation** | "LLM embeddings on police reports — that is clever." |
| **Practicality** | "The resource recommendation map is exactly what BTP would use." |
| **Technical depth** | "XGBoost + LP is textbook correct for this problem type." |
| **Demo quality** | "Input: event details → Output: map with officer counts. Clear." |

### Risk Mitigation

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| LLM embeddings don't improve accuracy | 30% | MEDIUM | Have tabular-only XGBoost as fallback. Ensemble with/without text. |
| Description text too noisy for embeddings | 25% | LOW | LaBSE handles multilingual code-switching. Test with sample first. |
| LP infeasible (supply < demand) | 20% | MEDIUM | Add slack variables; report "minimum shortfall" gracefully. |
| Demo too engineering-heavy | 15% | MEDIUM | Front-load Streamlit dashboard. Show map, not code. |
| Dataset too small for validation split | 20% | LOW | Use stratified 5-fold CV. Report mean ± std. |

### Architectural Decision Record

```
ID: ADR-001
Date: 2026-06-16
Status: ACCEPTED
Context: PS2 Event-Driven Congestion problem
Decision: Architecture A — Traffic Impact Intelligence Engine
Rationale: Maximum dataset utilization (100% columns),
            strongest feasible classifier (XGBoost for 8k samples),
            LLM innovation signal (multilingual embeddings),
            prescriptive output (LP optimization),
            post-event learning loop,
            5-day implementability.
Alternatives considered: Rule-based (too simple, 4/10),
                         Probabilistic (calibration risk),
                         GNN (too few nodes),
                         Transformer (too few samples).
Consequences: Modular architecture allows independent improvement.
              LLM embeddings require GPU or API (cost consideration).
```
