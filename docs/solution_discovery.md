# Phase 3 — Solution Discovery

## Architecture A: Traffic Impact Intelligence Engine (TIIE)
### XGBoost + LLM Embeddings + Linear Programming

**Components:**
1. **Feature Extractor**: Tabular features (cause, corridor, hour, day, vehicle_type, police_station) + Multilingual sentence embeddings from description text (LaBSE or mE5-large)
2. **Impact Classifier Ensemble** (XGBoost):
   - Head 1: Severity (High/Low priority prediction)
   - Head 2: Road Closure Probability (binary)
   - Head 3: Resolution Time (regression in log-minutes)
3. **Resource Optimizer**: Linear programming (pulp/scipy) — police stations as supply nodes, corridors as demand nodes, predicted severity as cost
4. **Recommendation Engine**: Rule layer mapping predicted impact → manpower (officers), barricades (count), diversion (yes/no based on threshold)

**Evidence-Based Justification:**
- Dataset has 100% labels for `priority`, `requires_road_closure`, `corridor` (Phase 1)
- Research supports XGBoost as strong classifier for tabular event features (R1)
- 83% descriptions available for LLM embedding enrichment (R3)
- Linear programming directly supported by police station and corridor data (R5)

**Expected Accuracy:** 78-84% classification, ±15 min resolution time

**Computational Cost:** LOW. Training: <5 min. Inference: <100ms per event.

**Engineering Complexity:** MEDIUM. 3-4 modular components, straightforward integration.

**Explainability:** HIGH. SHAP values for classification, LP tableaux for resource allocation.

**Scalability:** HIGH. Add new events → retrain XGBoost; add new corridors → update LP matrix.

**Hackathon Score Potential:** 8/10. Strong innovation (LLM embeddings), clear demo, prescriptive output.

**Risk:** LOW. All components proven to work with this dataset size.

---

## Architecture B: Rule-Based Expert System (RBES)
### Heuristic Rules + Severity Score Matrix

**Components:**
1. **Expert Knowledge Base**: Hand-crafted rules derived from data statistics
   - "If event_cause=public_event AND corridor in [CBD 2, Bellary Road 1] THEN severity=CRITICAL"
   - "If event_cause=vehicle_breakdown AND veh_type=bmtc_bus AND corridor in High corridors THEN deploy 2 officers"
2. **Severity Scoring Matrix**: Corridor × Cause → precomputed severity weight from historical resolution times
3. **Resource Calculator**: Simple lookup table: severity × historical officer deployment pattern

**Evidence-Based Justification:**
- Dataset tells us: Bellary Road 1 → 610 events, all High priority (Phase 1)
- Resolution time by cause gives us severity weights (Phase 1)
- Corridor × Priority matrix shows clear patterns (Phase 1)

**Expected Accuracy:** 65-72% (limited by rule coverage)

**Computational Cost:** NEGLIGIBLE. Static lookups.

**Engineering Complexity:** VERY LOW. JSON rule file + simple Python evaluator.

**Explainability:** MAXIMUM. Every decision traceable to explicit rule.

**Scalability:** POOR. Adding new patterns requires manual rule writing.

**Hackathon Score Potential:** 4/10. Too simple, no ML, limited innovation.

**Risk:** VERY LOW. Works reliably for known patterns. Fails on unseen combinations.

**Recommendation:** ❌ REJECT. Good baseline but insufficient for competitive scoring.

---

## Architecture C: Probabilistic Impact Forecaster (PIF)
### Quantile Regression + Conformal Prediction + Monte Carlo Simulation

**Components:**
1. **Quantile Regression Forest**: Predicts 10th, 50th, 90th percentiles for resolution time and severity score
2. **Conformal Prediction Layer**: Calibrates prediction intervals for guaranteed coverage
3. **Monte Carlo Resource Simulator**: Samples from predicted distributions → resource allocation under uncertainty
4. **Risk Dashboard**: "We are 90% confident this event will require 2-4 officers"

**Evidence-Based Justification:**
- Resolution time data (7095 samples, median 46 min) supports regression (Phase 1)
- Research supports Bayesian/probabilistic approaches for trustworthy ITS (R4)
- Decision-makers need confidence bounds, not point predictions

**Expected Accuracy:** 76-82% classification, well-calibrated uncertainty intervals

**Computational Cost:** MEDIUM. Quantile RF training; MC simulation overhead.

**Engineering Complexity:** MEDIUM-HIGH. Conformal prediction implementation, calibration.

**Explainability:** HIGH. "We are X% confident" is intuitive and judge-friendly.

**Scalability:** MEDIUM. Quantile RF scales well; MC simulation requires compute.

**Hackathon Score Potential:** 7/10. Strong technical depth, trustworthy outputs.

**Risk:** MEDIUM. Conformal prediction requires careful calibration; may not calibrate well with 8k samples.

**Recommendation:** ⚠️ CONSIDER as enhancement to Architecture A.

---

## Architecture D: Spatial-Temporal Event Propagation Network (STEP-Net)
### Graph Neural Network over Event Co-occurrence Graph

**Components:**
1. **Graph Construction**: Nodes = corridors/junctions; Edges = spatiotemporal co-occurrence of events (same corridor within 2 hours)
2. **Node Features**: Historical event frequency, cause distribution, avg resolution time per corridor
3. **Graph Neural Network (GCN/GAT)**: Predicts propagation probability — if event on Corridor A, how likely is spillover to Corridor B?
4. **Cascade Impact Predictor**: Combined GNN output + event features → severity and resource needs

**Evidence-Based Justification:**
- 22 corridors with temporal event sequences (Phase 1)
- Research supports graph-based spatiotemporal modeling (R2 structural relevance)
- Multiple events on same corridor in sequence suggest cascade dynamics (Phase 1)

**Expected Accuracy:** 74-80% (graph structure is approximate, no road network)

**Computational Cost:** MEDIUM. GNN training, graph construction overhead.

**Engineering Complexity:** HIGH. Graph construction from temporal data is non-trivial. GNN tuning.

**Explainability:** LOW. GNN predictions hard to interpret for judges.

**Scalability:** MEDIUM. New corridors require graph reconstruction.

**Hackathon Score Potential:** 6/10. Technically impressive but explainability gap with only 24 nodes.

**Risk:** HIGH. Graph without true road connectivity may capture noise. Small graph (24 nodes) → GNN may be overkill.

**Recommendation:** ❌ REJECT for primary architecture. Graph is too small (24 nodes) for meaningful GNN.

---

## Architecture E: Event-to-Action Multi-Task Transformer (EAMT)
### TabTransformer + Text Encoder + Multi-Task Decoder

**Components:**
1. **Tabular Encoder**: TabTransformer — categorical embeddings for all event features
2. **Text Encoder**: DistilBERT/multilingual distilled — description embeddings
3. **Cross-Attention Fusion**: Combined representation
4. **Multi-Task Decoder Heads**:
   - Severity classification (binary)
   - Road closure prediction (binary)
   - Resolution time regression
   - Recommended officer count (ordinal)
   - Recommended barricade count (ordinal)
5. **Joint Loss Optimization**: Weighted sum of task-specific losses

**Evidence-Based Justification:**
- Multi-task learning shown effective in traffic (MTNet, R2) — but needs adaptation for event data
- Joint learning of related tasks should improve sample efficiency with only 8k records
- Single end-to-end model simplifies deployment

**Expected Accuracy:** 75-82%. Data size (8k) may be limiting for transformer architectures.

**Computational Cost:** MEDIUM-HIGH. Transformer training requires careful regularization for small data.

**Engineering Complexity:** HIGH. TabTransformer implementation, multi-task loss balancing, hyperparameter tuning.

**Explainability:** LOW-MEDIUM. Less interpretable than tree-based models.

**Scalability:** MEDIUM. Retraining needed for new tasks.

**Hackathon Score Potential:** 7/10. End-to-end is elegant; "Transformer" keyword scores technically.

**Risk:** MEDIUM-HIGH. 8k samples may be insufficient for TabTransformer. Risk of overfitting. Training instability.

**Recommendation:** ⚠️ OPTIONAL. High-risk, high-reward. Consider only if Architecture A baseline is strong.

---

## Architecture Comparison Matrix

| Criteria | A: TIIE | B: RBES | C: PIF | D: STEP-Net | E: EAMT |
|----------|---------|---------|--------|-------------|---------|
| **Expected Accuracy** | 78-84% | 65-72% | 76-82% | 74-80% | 75-82% |
| **Innovation** | HIGH | LOW | MED | HIGH | HIGH |
| **Computational Cost** | LOW | NONE | MED | MED | HIGH |
| **Engineering Complexity** | MED | V.LOW | MED-HI | HIGH | HIGH |
| **Explainability** | HIGH | MAX | HIGH | LOW | LOW-MED |
| **Scalability** | HIGH | POOR | MED | MED | MED |
| **Judge Score Potential** | 8/10 | 4/10 | 7/10 | 6/10 | 7/10 |
| **Risk** | LOW | NONE | MED | HIGH | MED-HI |
| **Dataset Fit** | ★★★★★ | ★★★ | ★★★★ | ★★ | ★★★ |
| **Demo-ability** | ★★★★★ | ★★★ | ★★★★ | ★★ | ★★★ |

## Architecture Score (Weighted)

| Criteria | Weight | A | B | C | D | E |
|----------|--------|---|---|---|---|---|
| Accuracy | 20% | 8 | 5 | 7 | 6 | 7 |
| Innovation | 20% | 9 | 2 | 6 | 8 | 8 |
| Implementation Speed | 15% | 8 | 10 | 6 | 3 | 4 |
| Explainability | 10% | 9 | 10 | 8 | 4 | 4 |
| Dataset Fit | 20% | 10 | 7 | 8 | 4 | 6 |
| Demo-ability | 15% | 9 | 6 | 7 | 4 | 6 |
| **Weighted Total** | **100%** | **8.85** | **5.95** | **6.95** | **5.10** | **6.15** |

**Conclusion:** Architecture A (TIIE) dominates across all weighted criteria.
