"""Shared demo helpers: event construction, scenario presets, and the
human-readable "deployment order" brief used across the Streamlit tabs.

Centralising event-row construction means the manual form, the scenario presets,
and the live-feed simulation all build identical 46-column records, so the model
sees consistent input everywhere.
"""

# Full default record matching the Astram dataset schema. Override only the
# fields a caller cares about; the rest stay blank/neutral.
_DEFAULT_EVENT = {
    'id': 'EVENT_000',
    'event_type': 'unplanned',
    'event_cause': 'vehicle_breakdown',
    'corridor': 'Non-corridor',
    'latitude': 12.9716,
    'longitude': 77.5946,
    'endlatitude': 0,
    'endlongitude': 0,
    'address': '',
    'end_address': '',
    'police_station': 'Unknown',
    'zone': 'Unknown',
    'junction': 'Unknown',
    'veh_type': 'unknown',
    'veh_no': 'unknown',
    'description': 'No description',
    'created_date': '2024-04-01 14:00:00+00:00',
    'start_datetime': '2024-04-01 14:00:00+00:00',
    'end_datetime': '',
    'modified_datetime': '2024-04-01 14:00:00+00:00',
    'requires_road_closure': 'FALSE',
    'priority': 'High',
    'status': 'active',
    'authenticated': 'yes',
    'cargo_material': '',
    'reason_breakdown': '',
    'age_of_truck': '',
    'route_path': '',
    'client_id': '1',
    'created_by_id': 'USR001',
    'last_modified_by_id': 'USR001',
    'assigned_to_police_id': '',
    'citizen_accident_id': '',
    'comment': '',
    'meta_data': '',
    'kgid': '',
    'resolved_at_address': '',
    'resolved_at_latitude': '',
    'resolved_at_longitude': '',
    'closed_by_id': '',
    'closed_datetime': '',
    'resolved_by_id': '',
    'resolved_datetime': '',
    'gba_identifier': '',
    'map_file': '',
}


def build_event_row(**overrides):
    """Return a full event dict with sensible defaults, overridden by kwargs."""
    row = dict(_DEFAULT_EVENT)
    row.update({k: v for k, v in overrides.items() if v is not None})
    return row


# Preset scenarios for a fumble-free live demo. Coordinates are real Bengaluru
# venues so the map lands in the right place.
SCENARIOS = {
    'IPL match — Chinnaswamy Stadium': dict(
        id='SCN_IPL', event_type='planned', event_cause='public_event', corridor='CBD 2',
        latitude=12.9788, longitude=77.5996, police_station='Cubbon Park',
        zone='Central Zone 2', veh_type='others',
        requires_road_closure='TRUE', hour=18,
        description='IPL match at M Chinnaswamy Stadium, heavy crowd egress expected post-match',
    ),
    'Ganesh procession — Mysore Road': dict(
        id='SCN_PROC', event_type='planned', event_cause='procession', corridor='Mysore Road',
        latitude=12.9456, longitude=77.5226, police_station='Jnanabharathi',
        zone='West Zone 2', veh_type='others', requires_road_closure='TRUE', hour=17,
        description='Ganesh visarjan procession moving along Mysore Road, lane blockage and crowd',
    ),
    'Marathon — ORR East': dict(
        id='SCN_RUN', event_type='planned', event_cause='public_event', corridor='ORR East 2',
        latitude=12.9352, longitude=77.6245, police_station='Madiwala',
        zone='East Zone 1', veh_type='others', requires_road_closure='TRUE', hour=6,
        description='Sunday morning marathon route on Outer Ring Road East, rolling closures',
    ),
    'VIP movement — Airport corridor': dict(
        id='SCN_VIP', event_type='planned', event_cause='vip_movement', corridor='Airport New South Road',
        latitude=13.1986, longitude=77.7066, police_station='Devanahalli Airport',
        zone='North Zone 2', veh_type='others', requires_road_closure='FALSE', hour=10,
        description='VIP convoy movement on the airport corridor, intermittent hold-ups',
    ),
    'Vehicle breakdown — Hosur Road': dict(
        id='SCN_BD', event_type='unplanned', event_cause='vehicle_breakdown', corridor='Hosur Road',
        latitude=12.9082, longitude=77.6476, police_station='Madiwala',
        zone='South Zone 2', veh_type='truck', requires_road_closure='FALSE', hour=9,
        description='Heavy truck broken down blocking a lane on Hosur Road during morning peak',
    ),
}


def _hour_to_timestamp(hour):
    h = int(hour) if hour is not None else 14
    return f'2024-04-01 {h:02d}:00:00+00:00'


def scenario_to_event(name):
    """Materialise a named scenario into a full event row."""
    spec = dict(SCENARIOS[name])
    hour = spec.pop('hour', 14)
    ts = _hour_to_timestamp(hour)
    spec.setdefault('created_date', ts)
    spec['start_datetime'] = ts
    spec['modified_datetime'] = ts
    return build_event_row(**spec)


def _severity_band(closure, closure_prob, clearance_upper):
    """Operational band from the *genuine* forecasts — road closure and clearance
    time — not from the corridor-deterministic priority label. Returns
    (band, officers, barricades).
    """
    cu = clearance_upper or 0
    if closure or closure_prob >= 0.5:
        return 'CRITICAL', 4, 8
    if closure_prob >= 0.3 or cu >= 90:
        return 'HIGH', 3, 5
    if closure_prob >= 0.15 or cu >= 45:
        return 'MODERATE', 2, 3
    return 'LOW', 1, 1


def operator_brief(pred, corridor, diversion_plan=None):
    """Translate a model prediction into a constable-ready deployment order.

    Returns a dict with structured fields plus a plain-text rendering suitable
    for printing / download.
    """
    closure = bool(pred.get('road_closure_predicted'))
    closure_prob = pred.get('road_closure_probability', 0.0)

    res = pred.get('predicted_resolution_minutes')
    lo = pred.get('resolution_min_lower')
    hi = pred.get('resolution_min_upper')
    band, officers, barricades = _severity_band(closure, closure_prob, hi)
    if res and lo and hi:
        clearance = f'~{res:.0f} min (likely {lo:.0f}-{hi:.0f} min)'
    elif res:
        clearance = f'~{res:.0f} min'
    else:
        clearance = 'n/a'

    routes = []
    divert_rate = 0
    if diversion_plan and diversion_plan.get('diversion_recommended'):
        divert_rate = diversion_plan.get('diversion_rate', 0)
        for alt in diversion_plan.get('alternate_routes', [])[:3]:
            routes.append({
                'route': alt['route'],
                'pct': alt['recommended_diversion_pct'],
            })
    elif band in ('CRITICAL', 'HIGH'):
        divert_rate = 20 if band == 'CRITICAL' else 15

    brief = {
        'corridor': corridor,
        'severity_band': band,
        'closure': closure,
        'closure_prob': closure_prob,
        'clearance': clearance,
        'officers': officers,
        'barricades': barricades,
        'diversion_rate': divert_rate,
        'routes': routes,
    }
    brief['text'] = render_brief_text(brief)
    return brief


def render_brief_text(b):
    lines = [
        'BENGALURU TRAFFIC POLICE — EVENT DEPLOYMENT ORDER',
        '=' * 52,
        f"Corridor        : {b['corridor']}",
        f"Severity tier   : {b['severity_band']}",
        f"Road closure    : {'YES' if b['closure'] else 'NO'} "
        f"({b['closure_prob']*100:.0f}% forecast)",
        f"Est. clearance  : {b['clearance']}",
        '-' * 52,
        'DEPLOY:',
        f"  Officers      : {b['officers']}",
        f"  Barricades    : {b['barricades']}",
    ]
    if b['diversion_rate']:
        lines.append(f"  Divert traffic: {b['diversion_rate']:.0f}% of volume")
        for r in b['routes']:
            lines.append(f"      via {r['route']} ({r['pct']:.0f}%)")
    else:
        lines.append('  Divert traffic: not required')
    lines.append('=' * 52)
    return '\n'.join(lines)
