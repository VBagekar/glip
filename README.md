# Flipkart GRIDLOCK Hackathon 2.0 — Round 2 (Prototype Phase)

> **Status:** ✅ Cleared Round 1 (ML Challenge) → Shortlisted for Round 2 (Prototype Phase)
> **Theme:** *Solve. Traffic.* — AI-driven solutions for Bengaluru's traffic challenges
> **Repo:** https://github.com/amgaikwad4588/Flipkart-hackethon-R2

---

## 1. What this round is

Round 2 is the **Prototype Phase**. We pick **exactly one** of three problem statements and build a **working prototype** for it. This is a **virtual** round; jury members from **BTP (Bengaluru Traffic Police)** and **Flipkart** evaluate submissions.

### Key dates & rules

| Item | Detail |
|---|---|
| Submission window | **June 15, 2026, 10:00 PM IST → June 21, 2026, 11:59 PM IST** |
| Today | June 16, 2026 (~5 days left) |
| Themes we may pick | **Only 1 of 3** |
| File size limit | Each uploaded file **< 50 MB** |
| Dataset rule (PS1 & PS2) | **Must use ONLY the HackerEarth-provided dataset.** External datasets → **disqualification** |
| Dataset rule (PS3) | Idea/concept submission — flexible, public/pretrained data allowed |
| Device | Laptop/desktop only (no mobile) |
| Resubmission | Allowed any number of times before window closes |

### Prizes & what's next

- Prize pool **₹5,00,000** → 1st ₹2,25,000 · 2nd ₹1,75,000 · 3rd ₹1,00,000
- After the Prototype Phase, **Top 10 teams** are invited to the **onsite finale on July 3, 2026 at Flipkart HQ, Bengaluru**, to demo a **working prototype** in person.
- **Must attend in person** to be eligible for prizes.

> ⚠️ **Strategic implication:** Even though PS3 only *asks* for an idea, to win we must reach the finale and **demo a working prototype**. So whatever we pick, we should build something runnable and demoable — not just slides.

---

## 2. The three problem statements (what each actually means)

### PS1 — Poor Visibility on Parking-Induced Congestion
**Type:** Operational challenge · **Dataset provided** (mandatory)

**The real-world problem:** Illegal on-street parking and spillover parking near commercial areas, metro stations, and event venues block lanes and intersections. Enforcement today is **patrol-based and reactive** — there's no heatmap of where violations actually hurt traffic, so police can't prioritize where to send limited staff.

**What we'd build:** An *AI parking-intelligence* system that:
- Detects **illegal-parking hotspots** from the data.
- **Quantifies the congestion impact** of each hotspot (i.e., not just "cars are parked here" but "this parking is causing X delay").
- Produces a **prioritized heatmap / ranking** so enforcement can target the worst zones.

**In plain terms:** Turn raw parking data into a "where should we send the tow truck *first*" map.

---

### PS2 — Event-Driven Congestion (Planned & Unplanned)
**Type:** Operational challenge · **Dataset provided** (mandatory)

**The real-world problem:** Rallies, festivals, sports events, construction, and sudden gatherings cause localized traffic breakdowns. Impact isn't forecast in advance, manpower deployment is "gut-feel," and there's no learning loop after the event.

**What we'd build:** A **forecasting + recommendation** system that:
- Uses historical + real-time data to **predict event-related traffic impact** before/while it happens.
- **Recommends optimal manpower, barricading, and diversion plans.**
- Ideally **learns post-event** (was the prediction right? improve next time).

**In plain terms:** "An event is happening here Saturday — expect this congestion, deploy these many officers, divert traffic this way."

---

### PS3 — Automated Traffic-Violation Detection & Classification (Computer Vision)
**Type:** Idea / concept submission · **No mandated dataset** (public/pretrained allowed)

**The real-world problem:** Surveillance cameras generate huge image volumes. Manually reviewing them for violations is slow, costly, and inconsistent. A CV system can auto-analyze photographic evidence.

**What it must do (task list from the brief):**
1. **Image preprocessing** — enhance quality; handle low light, rain, shadows, motion blur.
2. **Detection** — vehicles, riders, drivers, pedestrians; classify vehicle types.
3. **Violation detection** — helmet non-compliance, seatbelt non-compliance, triple riding, wrong-side driving, stop-line violation, red-light violation, illegal parking.
4. **Violation classification** — assign class + confidence score.
5. **License plate recognition** — detect plate + **OCR** the registration number.
6. **Evidence generation** — annotated images + violation metadata/timestamps.
7. **Analytics & reporting** — stats, trends, searchable records, summaries.
8. **Evaluation** — Accuracy, Precision, Recall, F1, **mAP**, plus efficiency/scalability.

**In plain terms:** Feed a traffic photo → system boxes the offenders, says *what* they did wrong, reads the number plate, and files an evidence report.

---

## 3. Recommendation — which one gives us the best shot at the finale

> **The crowding problem:** PS3 is the easiest, most demoable, no-dataset-lock option — which means **most teams (and every AI) will recommend and pick it.** A field full of near-identical YOLO helmet/plate demos raises the bar to stand out and risks judge fatigue. Picking the obvious option is competing in the most crowded lane.

**Top pick: PS1 (Parking-induced congestion).**

**Why PS1:**
- **Less crowded** than PS3, **more tractable** than PS2 — the strategic sweet spot for reaching top 10.
- **Solves the judges' actual pain.** It's framed as an *operational challenge* with BTP's own words ("enforcement is patrol-based and reactive," "difficult to prioritize zones"). BTP/Flipkart jurors feel this problem.
- **Clear differentiator most teams will skip:** don't just detect parked cars — **quantify their congestion impact** ("this spot causes X delay") and output a **prioritized enforcement heatmap**. That "where to send the tow truck first" map is the winning artifact.
- Provided dataset removes data-sourcing/legitimacy risk.

**High risk / high reward: PS2 (Event forecasting).** Lowest competition, highest real-world value, but forecasting quality is fully bounded by the provided dataset and it's the hardest to demo *live*. Pick only if its dataset is rich (event labels + time-series).

**Safe but commoditized: PS3 (CV violations).** Easiest to build and most visually impressive, *but* the same traits make it the crowded default. Only choose it if we go **beyond stock CV** — a full automated-challan pipeline, Indian-context robustness (low light/rain/triple-riding), and evidence + analytics — so we're not "demo #21."

> **Decision driver:** To stand out with BTP/Flipkart judges, lean **PS1**. The real tiebreaker between PS1 and PS2 is **which provided dataset is richer** — paste the dataset link and I'll inspect both before we lock it in.

---

## 4. Reference prototype plan — PS3 (kept for comparison)

> Decision pending: if we go with **PS1/PS2** (current recommendation: PS1), a tailored plan will be added here once the provided dataset is inspected. The PS3 plan below stays as a fallback reference.


**Stack:** Python · Ultralytics **YOLOv8/v11** (detection) · **EasyOCR/PaddleOCR** (plate OCR) · **OpenCV** (preprocessing/annotation) · **Streamlit/FastAPI** (demo UI) · SQLite (evidence store).

**Pipeline:**
```
Image → Preprocess (denoise/CLAHE/deblur) → Vehicle & person detection
      → Violation logic (helmet/seatbelt/triple-ride/wrong-side/stop-line/red-light/parking)
      → License-plate detect + OCR → Annotated evidence + metadata (SQLite)
      → Analytics dashboard (counts, trends, search)
```

**5-day cut:**
- **Day 1:** Repo scaffold, env, gather public datasets, baseline YOLO detection.
- **Day 2:** Helmet + triple-riding + plate detection working on samples.
- **Day 3:** OCR + annotated evidence generation + metadata store.
- **Day 4:** Streamlit demo UI + analytics/reporting + metrics (P/R/F1/mAP).
- **Day 5:** Polish, edge-case handling (low light/rain), write-up, record demo video, submit.

**Deliverables to submit:** working code repo, demo video, concept note/architecture doc, sample annotated outputs, metrics table. (Keep each upload **< 50 MB** — host model weights/large videos externally and link.)

---

## 5. Dataset

- **PS1 / PS2:** Use **only** the HackerEarth-provided dataset (external data → disqualification). _Link is on the challenge page — paste the real URL and it'll be added here + committed._
- **PS3:** Public datasets / pretrained weights are fine. Candidates: Roboflow helmet-detection sets, ANPR/Indian license-plate datasets, COCO-pretrained YOLO.

> **TODO:** Add the actual dataset link/files once provided.

---

## 6. Open questions for the team
1. Which problem statement are we committing to? (Recommendation: **PS3**.)
2. Do we have the actual **dataset URL** from the HackerEarth challenge page?
3. Who owns model, UI, and the write-up/demo video?
</content>
</invoke>
