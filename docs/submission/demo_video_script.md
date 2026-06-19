# Demo Video Script (3 minutes)

Target: 3:00. Jury = BTP + Flipkart. Tone: operational, honest, confident.
Record at 1080p, app in full-screen browser. Have models + metrics pre-generated.

---

### 0:00–0:25 · Problem (talking head or title slide)
> "Bengaluru runs on events — IPL nights, processions, marathons, VIP movements,
> and thousands of breakdowns. Today their traffic impact isn't forecast, manpower
> is deployed on gut-feel, and nothing is learned after the event. We built a system
> that forecasts the impact, hands the officer a deployment order, and learns from
> what actually happened."

### 0:25–0:45 · Data honesty (Analytics tab → Events by Cause)
> "We use only the provided Astram dataset — 8,170 events. Be honest about it: it's
> 60% breakdowns; true rallies and processions are sparse. So we treat breakdowns as
> the unplanned-event class and we validate the right way — train on the past,
> test on a future month the model never saw."

### 0:45–1:30 · Forecast + deployment order (Impact Prediction tab)
1. Pick scenario preset **"IPL match — Chinnaswamy Stadium"** in the sidebar.
> "Pick a real scenario. The system forecasts road-closure probability and clearance
> time — with a calibrated range, because clearance times are heavy-tailed and a
> single number would be false precision."
2. Point to the **Deployment Order** card.
> "This is the output BTP actually needs: severity band, officers, barricades,
> diversion percentage and alternate routes — one click to download and hand over."
3. Point to **Why this closure forecast**.
> "And it's explainable — these are the factors that drove this specific forecast."

### 1:30–2:00 · Deployment map (Deployment Map tab)
> "Across all active corridors, the optimizer assigns officers from 54 stations,
> sizes barricades, and draws diversion routes — on a map that renders fully offline,
> so it won't break on venue Wi-Fi. Closure AUC is 0.78 on unseen events — a 0.14
> lift over the corridor-average heuristic used today."

### 2:00–2:30 · Live feed (Live Feed tab)
> "Here's the real-time angle. We replay April's events in the order they occurred —
> the map lights up as incidents arrive and the system forecasts closures live.
> This is exactly how it would consume a real-time feed in operations."
- Click **Play stream**.

### 2:30–2:55 · Post-event learning (Learning Loop tab)
> "And the part the brief specifically calls out — post-event learning. Every event's
> predicted-vs-actual is logged into a rolling drift monitor. When accuracy holds, no
> action; if it drops, the retrain trigger folds the new labelled events back in. On
> this stable month the forecast stays calibrated after retraining — the loop is the
> safety mechanism that adapts the model when the city changes."

### 2:55–3:00 · Close
> "Forecast. Deploy. Learn. Honestly validated, offline-ready, and built for the
> people who actually run Bengaluru's roads."

---

## Recording checklist
- [ ] `python -m src.pipeline` and `python -m src.evaluate` run; `models/` populated.
- [ ] `streamlit run app.py` loads with no errors.
- [ ] Sidebar metrics show Closure AUC 0.78, 80% coverage ~83%.
- [ ] Each scenario preset switches cleanly.
- [ ] Live Feed "Play stream" animates.
- [ ] Browser zoom set so each tab fits without scrolling mid-shot.
