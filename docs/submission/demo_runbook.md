# Live Demo Runbook (finale / judges)

A tight, repeatable script for driving the app live. ~5 minutes. Assumes the repo
is cloned and Python 3.10+ is available.

## 0. One-time setup (before judges arrive)
```bash
pip install -r requirements.txt
python -m src.pipeline      # trains models -> models/
python -m src.evaluate      # writes models/metrics.json + learning_curve.json
streamlit run app.py        # opens http://localhost:8501
```
Confirm: sidebar shows **Closure AUC 0.78**, **80% Interval Coverage ~83%**.
**No internet needed** — maps are offline.

## 1. Frame the problem (30s)
Forecast event impact → recommend deployment → learn post-event. Validated on a
**future month the model never saw** (not random CV).

## 2. Impact Prediction tab (90s)
- Sidebar → **Preset: "IPL match — Chinnaswamy Stadium"**.
- Read the **Deployment Order** card aloud (officers / barricades / diversion).
- Click **Download deployment order** → show the printable text file.
- Point at **Why this closure forecast** (explainability).
- Switch preset to **"Vehicle breakdown — Hosur Road"** → note the band drops to a
  lighter footprint. Shows the system scales the response to the forecast.

## 3. Deployment Map tab (45s)
- Corridors sized by officers, blue squares = stations, gold dotted = diversion routes.
- Emphasize: **"this renders with no internet"**.

## 4. Live Feed tab (45s)
- Click **Play stream** → April events arrive in time order, map lights up.
- Watch "Caught (true positive)" climb — the model flags real closures as they occur.

## 5. Learning Loop tab (45s)
- Rolling accuracy monitor + retrain-stability check.
- Honest line: stays calibrated after retraining on a stable month; the loop adapts
  when drift appears.

## 6. Closing (15s)
"Forecast, deploy, learn — honestly validated and offline-ready."

---

## If something breaks
| Symptom | Fix |
|---|---|
| App fails to load models | `python -m src.pipeline` then refresh |
| Sidebar metrics blank | `python -m src.evaluate` then refresh |
| Live Feed empty | Ensure dataset present under `PS2 dataset/` |
| Port busy | `streamlit run app.py --server.port=8600` |

## Anticipated jury questions (have answers ready)
- **"AUC 0.78 — is that good?"** It beats the corridor-average heuristic by +0.14 and
  it's on a held-out future month, not random CV.
- **"Why don't you predict severity?"** Severity is a corridor-classification rule in
  the source data (AUC 1.0). Claiming to "predict" it would be circular; we encode it.
- **"Clearance R² is low."** Clearance times are heavy-tailed; that's *why* we report a
  conformally calibrated range (83% coverage), which is what drives staffing buffers.
- **"Does the learning loop actually improve?"** On a stable month it holds steady (no
  drift). It's a monitoring + adaptation mechanism, shown honestly — not an inflated stat.
