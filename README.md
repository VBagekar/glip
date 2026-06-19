# Flipkart GRIDLOCK 2.0 — Round 2 Prototype · PS2: Event-Driven Congestion

> **Status:** Cleared Round 1 (ML Challenge) → Round 2 (Prototype Phase)
> **Problem statement picked:** **PS2 — Event-Driven Congestion (Planned & Unplanned)**
> **Theme:** *Solve. Traffic.* — AI for Bengaluru's traffic challenges
> **Repo:** https://github.com/amgaikwad4588/Flipkart-hackethon-R2

A forecasting + recommendation prototype that, for a traffic event, predicts its
operational impact and outputs a concrete deployment plan: **how many officers,
how many barricades, and what diversion** each corridor needs — plus a post-event
learning loop so predictions improve over time.

---

## 1. What we built

A modular pipeline (`Traffic Impact Intelligence Engine`) over the provided
**Astram event dataset (~8,170 events, Jun 2023 – Apr 2024)**:

```
Event  ──▶  Feature engineering  ──▶  XGBoost forecasts        ──▶  Resource optimizer  ──▶  Deployment + diversion plan
(real-time     (temporal, spatial,      • road-closure prob          (greedy station→            (officers, barricades,
 or historic)   cause/corridor)         • clearance-time + range      corridor allocation)        10–25% diversion, routes)
                                         • severity tier (corridor rule)
                                                    │
                                                    └──▶  Post-event feedback loop (predicted vs actual, online retrain on high-error cases)
```

**Component map**

| Module | File | Role |
|---|---|---|
| Data loading & cleaning | `src/data_loader.py` | Parse, de-dupe, derive targets & temporal features |
| Feature engineering | `src/features.py` | Temporal + spatial + cause/corridor encodings |
| Forecast models | `src/train.py` | XGBoost: closure classifier, clearance-time regressor, quantile (10/50/90) uncertainty models |
| Honest evaluation | `src/evaluate.py` | **Temporal holdout** (train past, test April 2024) → `models/metrics.json` |
| Resource optimizer | `src/optimizer.py` | Greedy police-station → corridor officer/barricade allocation |
| Diversion planner | `src/diversion.py` | Geographic adjacency, 10–25% safe diversion rate, alternate routes |
| Post-event learning | `src/feedback.py` | Logs predicted vs actual, online retrain on high-error events |
| Orchestration | `src/pipeline.py` | `EventImpactPipeline` — fit / predict / recommend / save / load |
| Demo app | `app.py` | Streamlit UI: impact prediction, deployment, diversion, analytics |

---

## 2. Honest performance (temporal holdout)

We validate the way a *forecasting* claim must be validated: **train on Jun 2023 –
Mar 2024, test on 632 unseen April 2024 events.** Random k-fold inflates scores on
this kind of data, so we don't report it as headline.

| What we forecast | Metric | Value |
|---|---|---|
| **Road closure required?** | ROC-AUC | **0.78** |
| **Clearance time** | Median abs. error | **42 min** |
| **Clearance-time range** | 80% interval coverage | **73.5%** |

> **On severity:** the `priority` (High/Low) tier is **not** something we forecast —
> it is a deterministic **corridor-classification rule** in the source system
> (corridor explains ~94% of the label; temporal AUC = 1.0). We encode it as a
> feature for resource allocation and label it as such in the UI, rather than
> claiming a near-perfect "prediction". The genuine forecasts are closure and
> clearance time, and because clearance times are heavy-tailed we report a
> **calibrated range** (which drives how many officers/barricades to stage), not a
> false-precision point estimate.

Regenerate metrics any time with `py -m src.evaluate`.

---

## 3. Run it

Requires Python 3.10+.

```bash
pip install -r requirements.txt

# 1) Train models + build optimizer/diversion artifacts (writes to models/)
python -m src.pipeline

# 2) Generate honest temporal-holdout metrics (writes models/metrics.json)
python -m src.evaluate

# 3) Launch the demo
streamlit run app.py
```

`models/` artifacts and the raw dataset stay local (git-ignored to respect the
50 MB/file limit); steps 1–2 regenerate them from the committed dataset. The demo
runs fully offline — no external APIs — so it is finale-ready on a laptop.

---

## 4. How this answers PS2

| PS2 asks for… | Our answer |
|---|---|
| Forecast event-related traffic impact | XGBoost closure + clearance-time forecasts with calibrated uncertainty |
| Recommend manpower & barricading | Greedy station→corridor optimizer → officers + barricades per corridor |
| Recommend diversion plans | Diversion planner: 10–25% safe rate, ranked alternate routes by residual capacity |
| Learn post-event | Feedback loop logs predicted vs actual and retrains on high-error events |
| Use real-time data | Same model scores a live incoming event in <100 ms (prototype simulates the feed) |

**Data honesty:** the dataset is dominated by vehicle breakdowns (~60%); true
"events" (public_event/procession/VIP/protest) are ~191 rows. We treat breakdowns
as the *unplanned* event class and surface this limitation openly rather than
overclaiming on the sparse planned-event subset.

---

## 5. Limitations — where this is honestly lacking

We'd rather state these than have a judge find them. Each is a consequence of what
the dataset does (and does not) contain.

1. **Validated value is event-level triage, not corridor pre-positioning.** The
   closure forecast is strong at the *event* level (AUC 0.78), but closures do **not**
   concentrate predictably by corridor month-to-month: ranking corridors by predicted
   closure propensity from pre-April data has **~zero rank correlation** with actual
   April closure concentration (Spearman ρ ≈ 0, p ≈ 0.98; see
   `models/metrics.json → recommendation`). So the Deployment Map reflects *current/recent
   demand allocation*, **not** a claim that next month's hotspots are corridor-predictable.

2. **The prescriptive levels are rules, not validated optima.** Officer/barricade counts
   come from a severity-band rule, and station *supply* is a proxy (≈5% of historical
   event volume), since the data has no real officer rosters or deployment ground truth.
   We can't yet prove the recommended levels are optimal — only that they scale with
   forecast demand.

3. **No traffic-state forecasting (no real impact units).** The data has no speed /
   volume / delay / sensor signals, so "impact" = closure probability + clearance
   minutes for a *reported* event. We cannot output "X km jam / Y min delay".

4. **Clearance-time point estimate is unreliable** (temporal R² ≈ 0; heavy-tailed). We
   mitigate by reporting a **conformally calibrated range** (80% interval, 83% coverage)
   rather than a misleading single number — but the point value should not be trusted.

5. **"Real-time" is replayed, not ingested.** The Live Feed streams the April holdout in
   time order to prove the model scores events as they arrive; there is no live feed
   integration or event-occurrence forecasting yet.

6. **Sparse event signal & multilingual text unused in the live path.** Only ~191 true
   event rows, and the Kannada/English `description` embeddings are implemented but off by
   default (kept lightweight/offline). Turning them on is a future ablation.

---

## 6. Round 2 context (rules & timeline)

| Item | Detail |
|---|---|
| Submission window | June 15, 2026 10:00 PM IST → June 21, 2026 11:59 PM IST |
| Round type | Virtual prototype; jury from BTP (Bengaluru Traffic Police) + Flipkart |
| Pick | Exactly **1 of 3** problem statements → **PS2** |
| Dataset rule | Must use **only** the HackerEarth-provided dataset (external data → disqualification) |
| File size limit | Each uploaded file **< 50 MB** |
| Finale | Top 10 teams → onsite demo **July 3, 2026, Flipkart HQ Bengaluru** (in person, working prototype) |
| Prize pool | ₹5,00,000 (1st ₹2,25,000 · 2nd ₹1,75,000 · 3rd ₹1,00,000) |

### The three problem statements (for reference)
- **PS1 — Parking-induced congestion:** hotspot detection + congestion-impact ranking from ~298k parking-violation records.
- **PS2 — Event-driven congestion (chosen):** forecast event impact; recommend manpower, barricading, diversion; learn post-event.
- **PS3 — Traffic-violation detection (CV):** idea/concept; helmet/seatbelt/plate-OCR pipeline on public data.

### Datasets (provided, committed)
- **PS2 — `PS2 dataset/`** (Astram event data): ~8,204 raw rows; `event_type`, lat/long, `start/end_datetime`, `event_cause`, `requires_road_closure`, `priority`, `corridor`, `zone`, `junction`, `police_station`, free-text `description` (English/Kannada).
- **PS1 — `PS1 dataset/`** (parking violations, ~298k rows): retained in repo for reference; not used by this prototype.

---

## 7. Roadmap

- [x] Data pipeline, XGBoost forecasts, quantile uncertainty
- [x] Greedy resource optimizer + geographic diversion planner
- [x] Post-event feedback / online-learning module
- [x] Streamlit demo (prediction, deployment, diversion, analytics)
- [x] Temporal-holdout evaluation with honest metrics
- [x] Conformal interval calibration + value baseline + per-prediction SHAP "why"
- [x] Live event-feed simulation (replays April holdout in time order)
- [x] Map-centric deployment view, offline-safe (no internet tiles)
- [x] One-click printable deployment order + scenario presets
- [x] Post-event learning loop surfaced (rolling drift monitor + retrain check)
- [x] Submission package — see [`docs/submission/`](docs/submission/) (architecture
      one-pager, 3-min video script, live demo runbook)

## 8. Demo app tabs
`Impact Prediction` (forecast + deployment order + SHAP) · `Deployment Map`
(officers/barricades/diversion, offline) · `Diversion Plan` · `Live Feed`
(real-time replay) · `Learning Loop` (drift monitor) · `Analytics`.
