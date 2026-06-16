# Phase 2 — Research Review

## Literature-Concept-to-Dataset Feasibility Mapping

### R1: Traditional ML for Traffic Classification (ARIMA, SVM, XGBoost)

**Research Summary:** 75–85% accuracy on routine patterns. SVMs achieve 12-18% MAPE for 15-30min highway predictions. XGBoost performs only marginally better than baseline during event-driven peaks. Heavily dependent on manual feature engineering. Fails on abrupt structural shifts.

**Practical Value:** Strong baseline for tabular classification tasks. Interpretable, fast, low resource.

**Dataset Support:** ✅ Strong. 8,170 labeled samples (after cleaning) with ~24 categorical features (event_cause, corridor, priority, veh_type, police_station, zone, hour, dayofweek). Target variables available: `priority` (High/Low), `requires_road_closure` (TRUE/FALSE), `event_cause` (multiclass).

**Implementation Complexity:** LOW. sklearn/XGBoost/LightGBM with basic pipeline.

**Expected Accuracy Gain:** 72-82% for binary classification (priority, road_closure).

**Hackathon Feasibility:** HIGH. Quick to implement, strong baseline for comparison.

**Recommendation:** ✅ INCLUDE as baseline and ensemble component.

---

### R2: Deep Learning / LSTM for Spatiotemporal Forecasting (xLSTM, MTNet, CNN-LSTM)

**Research Summary:** 85–92% accuracy. xLSTM achieves 87.3% with 41.2ms latency. MTNet jointly predicts flow and speed. Requires continuous time-series traffic metrics (speed, volume, density).

**Practical Value:** High accuracy for numerical traffic forecasting with temporal dependencies.

**Dataset Support:** ❌ INSUFFICIENT. No continuous traffic metrics (speed, volume, density). Only discrete event logs with irregular timestamps. No regular-interval sensor readings. Cannot construct meaningful time-series without synthetic data.

**Implementation Complexity:** HIGH. Requires sliding windows, careful sequence construction, vanishing gradient handling.

**Expected Accuracy Gain:** Low-to-none without actual traffic flow data.

**Hackathon Feasibility:** LOW. Would require fabricating traffic data, which undermines credibility.

**Recommendation:** ❌ REJECT. Dataset lacks fundamental prerequisite (continuous traffic metrics).

---

### R3: LLM-Augmented Contextual Modeling (LEAF Framework)

**Research Summary:** 90–95% accuracy. Uses LLMs to process unstructured text (social media, weather reports, event schedules) into embeddings, then fuses into traffic hypergraph. Handles novel events by reasoning about semantic context.

**Practical Value:** Handles cold-start events, understands "why" behind traffic anomalies.

**Dataset Support:** ✅ PARTIAL. 6,753 text descriptions available (83% of records). Descriptions contain Kannada/English natural language descriptions of event context and traffic impact. However, no social media, weather reports, or event schedule feeds. Can embed existing descriptions but cannot fully replicate LEAF's hypergraph approach without traffic flow nodes.

**Implementation Complexity:** MEDIUM. Sentence transformers (e.g., LaBSE, multilingual-e5) for embeddings, then use as features in XGBoost or simple NN.

**Expected Accuracy Gain:** +3-8% over pure tabular model. Description embeddings capture contextual nuance.

**Hackathon Feasibility:** HIGH. Strong innovation signal. Demonstrates cutting-edge approach. Multilingual embeddings (Kannada+English) show technical sophistication.

**Recommendation:** ✅ STRONG INCLUDE. Embed description text with multilingual transformer → add as features.

---

### R4: Probabilistic & Bayesian Forecasting (BDL, Deep Gaussian Processes)

**Research Summary:** Predicts ranges of possible traffic states rather than point estimates. Mitigates system uncertainties. Ensemble models increase computational overhead.

**Practical Value:** Trustworthy predictions with confidence bounds. Critical for operational decisions.

**Dataset Support:** ✅ MODERATE. Can apply Bayesian approaches to tabular classification (e.g., Monte Carlo Dropout in neural nets, or quantile regression forests). Limited to predicting what we can observe (priority, closure, resolution time).

**Implementation Complexity:** MEDIUM. Quantile regression is simple; full Bayesian requires MCMC or variational inference.

**Expected Accuracy Gain:** +0-3% accuracy, but significant trust/explainability gain.

**Hackathon Feasibility:** MEDIUM. Adds sophistication but may not be visible to judges without explanation.

**Recommendation:** ⚠️ OPTIONAL. Consider for resolution time prediction (regression) if time permits.

---

### R5: Linear Programming for Police Allocation (Vogel's Approximation, Stepping Stone)

**Research Summary:** Models police stations as supply nodes, congested junctions as demand nodes. Uses congestion indices as transport costs. Vogel's Approximation → Stepping Stone refinement.

**Practical Value:** Directly actionable — tells dispatchers exactly how many officers to send where.

**Dataset Support:** ✅ STRONG. We have:
- Supply nodes: 54 police stations with event histories
- Demand nodes: 22 corridors + named junctions with event frequencies
- Cost proxy: Event frequency, priority ratio, resolution times per corridor
- Constraint: 8.3% events requiring road closure have higher demand

**Implementation Complexity:** LOW. Implement with scipy.optimize or pulp library. Clean mathematical formulation.

**Expected Accuracy Gain:** Not an accuracy metric — operational optimization value. Judges see concrete resource recommendations.

**Hackathon Feasibility:** VERY HIGH. Demonstrable output: "Deploy X officers to Corridor Y based on predicted impact Z." Tangible, judge-friendly.

**Recommendation:** ✅ STRONG INCLUDE as the prescriptive output layer.

---

### R6: Queueing Theory for Minimum Force Requirements (M/M/C/M, M/M/S)

**Research Summary:** Calculates minimum emergency police force to maintain acceptable response times under event load. Combined with historical accident duration quantiles.

**Practical Value:** Theoretically sound lower bounds on resource needs.

**Dataset Support:** ❌ WEAK. Queueing models require arrival rates and service rates (events per unit time, resolution times). We have approximate resolution times (median 46 min) but no true arrival rate models. Dataset sparsity for non-standard events further limits applicability.

**Implementation Complexity:** MEDIUM. Requires estimating arrival distributions from sparse data.

**Expected Accuracy Gain:** Marginal — too many assumptions needed.

**Hackathon Feasibility:** LOW. Hard to validate and explain in demo.

**Recommendation:** ❌ REJECT. Too many assumptions, limited dataset support.

---

### R7: MARL for Joint Traffic & Resource Control (PPO-based Multi-Agent)

**Research Summary:** 47.4% travel time reduction, 35.7% resource improvement. Specialized agents for prediction, signal control, resource allocation with centralized coordination. Requires simulation environment for training.

**Practical Value:** State-of-the-art for integrated traffic management.

**Dataset Support:** ❌ CRITICALLY INSUFFICIENT. No simulation environment. No signal control data. No continuous traffic metrics for rewards. No multi-agent infrastructure.

**Implementation Complexity:** EXTREME. Requires SUMO/CityFlow simulator setup, agent design, reward engineering.

**Expected Accuracy Gain:** Mostly theoretical without simulation deployment.

**Hackathon Feasibility:** IMPOSSIBLE within 5 days with this dataset.

**Recommendation:** ❌ REJECT. Requires resources and infrastructure far beyond scope.

---

### R8: Traffic Diversion Thresholding (10-25% Optimal Rate)

**Research Summary:** VISSIM/CORSIM simulations show 10-25% diversion minimizes network delay. Exceeding this causes secondary corridor collapse.

**Practical Value:** Actionable guidance for diversion planning.

**Dataset Support:** ❌ INSUFFICIENT. Requires road network model, alternative route capacity data, O-D demand patterns — none available.

**Implementation Complexity:** HIGH. Would require external road network data (disallowed) or pure simulation (no validation).

**Expected Accuracy Gain:** N/A without network model.

**Hackathon Feasibility:** LOW. Cannot build meaningful diversion model without network topology.

**Recommendation:** ❌ REJECT. Disallowed external data requirement.

---

### R9: RL Closed-Loop Systems (DQN, PPO, TD3+PER)

**Research Summary:** 16-27% waiting time reduction. Prioritized Experience Replay focuses on rare, high-impact anomalies. Requires live/simulated environment for feedback.

**Practical Value:** Continuous self-improvement, learns from rare events.

**Dataset Support:** ❌ INSUFFICIENT. No environment for RL interaction. Historical data only. No mechanism to deploy actions and observe outcomes.

**Implementation Complexity:** VERY HIGH. Simulator setup, reward design, policy training.

**Expected Accuracy Gain:** Not measurable without deployment loop.

**Hackathon Feasibility:** VERY LOW. Cannot demonstrate closed-loop within prototype.

**Recommendation:** ❌ REJECT for live RL. ⚠️ CONSIDER offline RL or simple feedback logging as post-event learning mechanism.

---

### R10: Incremental Learning & Active Learning (IMGSN, Online Active)

**Research Summary:** 45.69% better during network expansion. Maintains old knowledge while integrating new spatial nodes. Sliding window prioritizes high-error samples.

**Practical Value:** Model stays relevant as city evolves. No full retraining needed.

**Dataset Support:** ✅ MODERATE. Can implement simple incremental learning: retrain on sliding window of recent data, or active learning to label uncertain predictions.

**Implementation Complexity:** MEDIUM-HIGH. Requires versioned model storage, update scheduling, drift detection.

**Expected Accuracy Gain:** +5-10% on future events after initial deployment (if system were deployed).

**Hackathon Feasibility:** MEDIUM. Can demonstrate concept via simulated online learning loop.

**Recommendation:** ⚠️ OPTIONAL if time permits. Strong innovation signal but adds complexity.

---

### R11: Federated Reinforcement Learning (HFRL/VFRL)

**Research Summary:** 47.69% faster convergence vs isolated PPO. Privacy-preserving multi-jurisdiction training.

**Practical Value:** Scales across city zones without centralizing sensitive data.

**Dataset Support:** ❌ INSUFFICIENT. Requires distributed RL agents with local environments — none present.

**Implementation Complexity:** EXTREME. Distributed systems, communication protocols, compression.

**Expected Accuracy Gain:** N/A without multi-agent RL infrastructure.

**Hackathon Feasibility:** IMPOSSIBLE.

**Recommendation:** ❌ REJECT. Entirely out of scope.

---

## Synthesis: Which Ideas Proceed?

| # | Idea | Include? | Role in Solution |
|---|------|----------|------------------|
| R1 | Traditional ML (XGBoost/LightGBM) | ✅ CORE | Classification backbone for impact prediction |
| R3 | LLM-Augmented (text embeddings) | ✅ CORE | Contextual feature enrichment from descriptions |
| R5 | Linear Programming (resource optimization) | ✅ CORE | Prescriptive output — resource recommendations |
| R4 | Bayesian/Probabilistic | ⚠️ OPTIONAL | Confidence intervals on predictions |
| R10 | Incremental Learning | ⚠️ OPTIONAL | Post-event learning loop |
| R2 | LSTM/Deep Learning Time-Series | ❌ REJECT | No continuous traffic flow data |
| R6 | Queueing Theory | ❌ REJECT | Too many assumptions, data too sparse |
| R7 | MARL | ❌ REJECT | No simulation environment |
| R8 | Diversion Thresholding | ❌ REJECT | No road network data |
| R9 | RL Closed-Loop | ❌ REJECT | No deployment environment |
| R11 | Federated RL | ❌ REJECT | Completely out of scope |

### Core Architecture Mandate
The available evidence dictates a **three-layer architecture**:
1. **Event Classification Layer** — XGBoost/LightGBM on tabular + LLM embeddings
2. **Impact Prediction Layer** — Predict severity, resolution time, road closure probability
3. **Resource Optimization Layer** — Linear programming over predicted demand

This is not a choice. This is what the dataset enables and the research supports.
