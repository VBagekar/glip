# Traffic Impact Intelligence Engine — Architecture (One Page)

**PS2 · Event-Driven Congestion** | Flipkart GRIDLOCK 2.0 Round 2

## Problem
Rallies, processions, sports events and breakdowns cause localized traffic breakdowns.
Today: impact is not forecast, manpower is gut-feel, and there is **no post-event learning**.

## What we built
A forecasting + recommendation + learning pipeline over the provided Astram event
dataset (~8,170 events, Jun 2023 – Apr 2024). For any event it predicts operational
impact and emits a constable-ready deployment order, then learns after the event.

```
                          ┌───────────────────────────── POST-EVENT LEARNING LOOP ─────────────────────────────┐
                          │  log predicted vs actual → rolling drift monitor → retrain trigger on new labels   │
                          ▼                                                                                     │
  Event (live / historic) ─▶ Feature engineering ─▶ XGBoost forecasts ─▶ Resource optimizer ─▶ Deployment order
   46-col record             temporal · spatial      • closure prob       greedy station→        • officers
                             cause · corridor         • clearance time      corridor (54→22)      • barricades
                                                       + conformal range   ───────────────────▶  • diversion 10–25%
                                                      • severity = corridor   Diversion planner      + alternate routes
                                                        rule (encoded)        (geographic adjacency)
```

## Models & honesty
| Output | Method | Temporal-holdout result (April 2024, unseen) |
|---|---|---|
| Road closure | XGBoost classifier | **AUC 0.78** — vs corridor-rate baseline 0.64 (**+0.14 lift**) |
| Clearance time | XGBoost + quantile regression | Median error **42 min**; heavy-tailed → report a range |
| Clearance range | Conformalized quantile regression | 80% interval coverage **0.74 → 0.83** after calibration |
| Severity tier | — | A deterministic corridor rule (AUC 1.0); **encoded, not forecast** |

> We validate on a **temporal holdout** (train past, test the future month), not random
> k-fold, and we explicitly do **not** claim to "predict" the corridor-derived severity label.

## Resource allocation & diversion
- **Greedy optimizer:** 54 police stations → 22 corridors, severity-weighted, capped capacity.
- **Diversion planner:** geographic adjacency (haversine NN), residual-capacity-ranked
  alternate routes, 10–25% safe diversion rate (research-backed), barricade plan.

## Post-event learning
- Logs predicted-vs-actual for every event; rolling-accuracy drift monitor with an
  alert threshold; retrain trigger folds newly-labelled events back into training.
- On the stable April window the forecast holds steady after retraining (no drift) —
  the loop is the safety/adaptation mechanism, demonstrated honestly.

## Explainability & UX
- Per-prediction **SHAP contributions** (XGBoost built-in) — "why this closure forecast".
- **Operator brief**: one printable deployment order per event.
- **Live feed**: replays April events in time order on an offline map (real-time proof).
- **Offline-safe**: no map tiles / external APIs — runs on a laptop with no internet.

## Stack
Python · XGBoost · scikit-learn · Plotly · Streamlit. Models train in <2 min on CPU.

## Run
`pip install -r requirements.txt` → `python -m src.pipeline` → `python -m src.evaluate` → `streamlit run app.py`
