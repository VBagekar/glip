# Phase 1 — Dataset Investigation

## PS2 Dataset: Astram Event Data

### 1. Available Data

| Data Type | Present? | Details |
|-----------|----------|---------|
| GPS Coordinates | ✅ 100% | `latitude`, `longitude` (and optionally `endlatitude`, `endlongitude`) |
| Event Type | ✅ 100% | `planned` (467) vs `unplanned` (7706) — 94.3% unplanned |
| Event Cause | ✅ 100% | 16 categories incl. `vehicle_breakdown` (4896), `construction` (480), `water_logging` (458), `accident` (365), `tree_fall` (284), `public_event` (84), `procession` (72), `vip_movement` (20), `protest` (15) |
| Timestamp | ✅ 100% | `created_date`, `start_datetime`, `modified_datetime` |
| Corridor | ✅ 99.8% | 22 named corridors + `Non-corridor` label |
| Priority | ✅ ~100% | `High` (5029) or `Low` (3141) — domain expert label |
| Police Station | ✅ ~100% | 54 police station names |
| Zone | ✅ 42% | Corporation zone labels (Central, West, North, South, East zones) |
| Junction | ✅ 31% | Specific junction names when available |
| Description | ✅ 83% | Free-text Kannada/English description of event context |
| Vehicle Type | ✅ 60% | `bmtc_bus`, `heavy_vehicle`, `lcv`, `private_bus`, `private_car`, `truck`, `ksrtc_bus`, `taxi`, `auto` |
| Vehicle Number | ✅ 60% | Anonymized vehicle registration numbers |
| Road Closure Flag | ✅ 100% | `requires_road_closure`: TRUE (676) or FALSE (7497) |
| Status | ✅ 100% | `closed` (7095), `active` (1007), `resolved` (71) |
| Resolution Data | ✅ 38% | `closed_datetime`, `closed_by_id` for resolved events |
| Address | ✅ 100% | Text address string |

### 2. Missing Data (Critical Gaps)

| Data Type | Missing % | Impact |
|-----------|-----------|--------|
| **Traffic Speed** | **100%** | No speed data whatsoever. Cannot compute delay, travel time, or level of service. |
| **Traffic Volume** | **100%** | No vehicle counts. Cannot quantify road capacity utilization. |
| **Traffic Density** | **100%** | No density/occupancy data. |
| **Travel Time** | **100%** | No origin-destination or link travel times. |
| **Road Network Graph** | **100%** | No road segment IDs, connectivity, lanes, or capacity data. |
| **Signal Timing** | **100%** | No traffic signal phase/cycle data. |
| **Weather** | **100%** | No rainfall, visibility, or temperature data (except implied in descriptions). |
| **GPS Trajectories** | **100%** | No probe vehicle or floating car data. |
| **Sensor Data** | **100%** | No loop detector, radar, or camera data. |
| **Social Media** | **100%** | No Twitter/FB/feed integration. |
| **Event Schedule Feed** | **100%** | No structured event calendar. |
| **End Datetime** | **94.0%** | Only 490 events have known end time. |
| **Direction** | **99.5%** | Traffic direction virtually unknown. |
| **Junction Name** | **69.3%** | 5663 records missing junction identifiers. |
| **Zone** | **57.9%** | Missing zone labels. |
| **Vehicle Type** | **40.2%** | Unknown for breakdowns. |

### 3. Data Quality Assessment

#### Missing Values
- Core fields (lat/lng, event_type, cause, corridor, priority, status): **near 100% complete**
- Descriptions present for 83% of records but contain noise: Kannada/English mix, anonymized tokens ([PERSON], [LOCATION], [PHONE])
- End timestamp only for 6% — severely limits duration analysis
- Vehicle info: 40% missing even for breakdown events where it matters most

#### Outliers
- Event causes include 2 `test_demo` entries (should be filtered)
- Some coordinates at invalid locations (e.g., `0,0` in endlatitude/endlongitude)
- `priority` field has 1 NULL value
- Resolution times range from 1 min to 1437 min — possible data entry errors at extremes
- ~200 events with `latitude=0` or `longitude=0` in end coordinates

#### Biases
1. **Reporting bias**: Events are police-reported, not sensor-detected. Low-impact events may go unreported during busy periods.
2. **Temporal bias**: Reporting peaks at 4-7 AM and 8-10 PM — shifts in police patrol patterns, not actual event occurrence.
3. **Spatial bias**: "Non-corridor" (3124 events, 38%) is the largest corridor — events on minor roads not mapped to corridor.
4. **Type bias**: 59.9% are vehicle breakdowns — the dataset is disproportionately mechanical failures, not the "rallies, festivals, sports events" the problem statement emphasizes.
5. **Priority bias**: High-priority events (62%) dominate though many are non-corridor low-impact — suggests over-labeling.

#### Temporal Coverage
- **Span**: 284 days (June 29, 2023 — April 8, 2024)
- **Active density**: Most records from Nov 2023 (1768) to Apr 2024 (630)
- **Hourly pattern**: Bimodal — large morning peak (4-7 AM) and evening peak (8-10 PM)
- **Weekly pattern**: Tuesday-Saturday dominate; Sunday lowest
- **Inconsistent coverage**: 2 records in June, 1 in September — not year-round

#### Spatial Coverage
- Coordinates span Greater Bengaluru (lat: ~12.85-13.27, lng: ~77.43-77.75)
- 22 named corridors plus "Non-corridor"
- Corridor distribution: Mysore Rd (743), Bellary Rd 1 (610), Tumkur Rd (458), Bellary Rd 2 (379), Hosur Rd (298), ORR segments (total ~941 across all ORR corridors)
- 54 police stations, 8+ zones

### 4. Traffic Signals Present? NO
No signal data, timing, phase, or controller information exists.

### 5. Hidden Opportunities

| Signal | Source | How to Exploit |
|--------|--------|----------------|
| **Resolution Time as Severity Proxy** | `start_datetime` → `closed_datetime` | Longer resolution ≈ higher congestion impact. 2458 closed events with valid resolution data. Median: 46 min. |
| **Description Text as Semantic Feature** | `description` (83% populated) | Contains traffic state indicators: "traffic slow moving", "one side movement", "traffic no problem". Can extract congestion labels via NLP. |
| **Corridor + Priority as Expert Labels** | `corridor` × `priority` | Domain experts already labeled High/Low. Treat as weak supervision for impact severity. |
| **Vehicle Type Breakdown** | `veh_type` in breakdown events | BMTC buses (1466) disproportionately cause disruptions. Corridor-type-vehicle distributions reveal failure patterns. |
| **Spatial Event Density** | `latitude`, `longitude` | Kernel density estimation of event clusters reveals hidden hotspots. |
| **Recurrence at Same Junction** | `junction` (31% populated) | Some junctions appear multiple times (UrvashiJunction, QueensStatueCircle, HebbalFlyoverJunc). Chronic hotspots. |
| **Planned vs Actual Duration** | `start_datetime` + missing `end_datetime` | For planned events with end time, actual duration vs planned reveals planning quality. |
| **Road Closure Requirement** | `requires_road_closure` | 676 events requiring closure. Strong indicator of severe congestion. |
| **Time-of-Day Patterns** | `created_date` (100%) | Event onset patterns by hour reveal corridor-specific congestion windows. |
| **Multi-Event Cascades** | Timestamps + corridors | Sequential events on same corridor within short windows suggest cascading failures. |

### 6. Research Feasibility Assessment

#### Possible with This Dataset

| Idea | Method | Dataset Support | Confidence |
|------|--------|----------------|------------|
| **Event Impact Severity Classification** | XGBoost / Random Forest → predict High/Low priority | 100% labels, 83% description text, 60% vehicle type | HIGH |
| **Hotspot Detection** | DBSCAN / HDBSCAN clustering on event coordinates | 100% GPS, 284 days temporal span | HIGH |
| **Congestion Pattern Discovery** | Temporal clustering by corridor-hour | 100% timestamps + 99.8% corridor | HIGH |
| **Description-Based Impact NLP** | TF-IDF → XGBoost or LLM embedding → classifier | 6753 text descriptions | HIGH |
| **Resolution Time Prediction** | Regression on event features | 2458 samples with valid resolution data | MEDIUM |
| **Resource Recommendation** | Rule engine + optimization over predicted impact | Impact score → manpower at corridor level | HIGH |
| **Corridor Risk Profiling** | Historical frequency + severity matrix | Corridor × priority × cause | HIGH |
| **Post-Event Learning** | Store predictions vs actuals, update model | Dataset can serve as training + eval | HIGH |

#### Impossible with This Dataset

| Idea | Why Impossible |
|------|---------------|
| **Real-time traffic speed/flow forecasting** | No speed/volume/density data at all |
| **LSTM/GRU time-series forecasting** | No continuous traffic metrics over time |
| **Graph Neural Network on road network** | No road network graph, no adjacency |
| **Signal optimization / ATCS** | No signal timing or phase data |
| **Route diversion simulation** | No road network, no O-D demand |
| **Travel time prediction** | No travel time data |
| **Vehicle trajectory analysis** | No GPS probe data |
| **Weather-impact correlation** | No weather data (except in text) |
| **MARL traffic control** | No signal infrastructure data |
| **Microscopic simulation (SUMO/VISSIM)** | No road network geometry |

#### Key Constraint
The dataset is an **event log**, not a traffic sensor feed. All ground truth is event existence, not traffic state. The solution must predict event characteristics and recommend responses, not forecast traffic flow.

### 7. Dataset Statistics Summary

| Metric | Value |
|--------|-------|
| Total Records (cleaned) | 8,170 |
| Planned Events | 467 (5.7%) |
| Unplanned Events | 7,706 (94.3%) |
| Public Events (target) | 84 (1.0%) |
| Construction (planned) | 311 (3.8%) |
| Vehicle Breakdowns | 4,896 (59.9%) |
| Temporal Span | 284 days |
| Named Corridors | 22 |
| Police Stations | 54 |
| Events with Valid Resolution Time | 2,458 (30%) |
| Median Resolution Time | 46 min |
| High Priority | 5,029 (61.6%) |
| Requires Road Closure | 676 (8.3%) |
| Records with Descriptions | 6,753 (82.6%) |
