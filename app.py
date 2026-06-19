import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, sys, json, time

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import EventImpactPipeline
from src.data_loader import load_data, clean_data
from src.features import engineer_features
from src.demo_assets import SCENARIOS, build_event_row, operator_brief
from src import mapping

st.set_page_config(
    page_title='Traffic Impact Intelligence Engine',
    page_icon=None,
    layout='wide'
)

FONT_SERIF = 'Georgia, Times New Roman, Times, serif'
FONT_MONO = 'Courier New, Courier, monospace'

st.markdown(f"""
<style>
html, body, [class*="css"] {{
    font-family: {FONT_SERIF};
    color: #1a1a1a;
}}
h1, h2, h3, h4 {{
    font-family: {FONT_SERIF};
    font-weight: 700;
    color: #000;
    letter-spacing: -0.01em;
}}
.stApp {{
    background: #f8f6f0;
}}
.stTabs [data-baseweb="tab"] {{
    font-family: {FONT_MONO};
    font-size: 0.75rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #666 !important;
}}
.stTabs [aria-selected="true"] {{
    color: #000 !important;
    border-bottom-color: #d4a017 !important;
}}
div[data-testid="stMetricValue"] {{
    font-family: {FONT_MONO};
    font-weight: 600;
    color: #000;
}}
div[data-testid="stMetricLabel"] {{
    font-family: {FONT_MONO};
    font-size: 0.65rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #666;
}}
.stButton > button {{
    font-family: {FONT_MONO};
    background: #1a1a1a;
    color: #f8f6f0;
    border: none;
    border-radius: 0;
    padding: 0.5rem 1.5rem;
    letter-spacing: 0.05em;
}}
.stButton > button:hover {{
    background: #d4a017;
    color: #000;
}}
.stExpander {{
    border: 1px solid #ddd !important;
    border-radius: 0 !important;
    background: #fff;
}}
.streamlit-expanderHeader {{
    font-family: {FONT_MONO};
    font-size: 0.8rem;
    letter-spacing: 0.02em;
    color: #1a1a1a;
}}
.section-divider {{
    border: none;
    border-top: 2px solid #1a1a1a;
    margin: 1.5rem 0;
}}
.severity-high {{
    background: #1a1a1a;
    color: #f8f6f0;
    padding: 0.15rem 0.6rem;
    font-family: {FONT_MONO};
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    display: inline-block;
}}
.severity-low {{
    border: 1px solid #aaa;
    color: #666;
    padding: 0.15rem 0.6rem;
    font-family: {FONT_MONO};
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    display: inline-block;
}}
.plan-card {{
    background: #fff;
    border: 1px solid #ddd;
    padding: 1rem;
    margin-bottom: 0.5rem;
}}
.plan-card h4 {{
    margin: 0 0 0.3rem 0;
    font-size: 0.95rem;
}}
.plan-card .meta {{
    font-family: {FONT_MONO};
    font-size: 0.72rem;
    color: #666;
}}
.brief {{
    background: #1a1a1a;
    color: #f4efe2;
    padding: 1rem 1.2rem;
    font-family: {FONT_MONO};
    font-size: 0.78rem;
    line-height: 1.5;
    border-left: 4px solid #d4a017;
}}
.brief .band {{ color: #d4a017; font-weight: 700; }}
.mono {{
    font-family: {FONT_MONO};
}}
</style>
""", unsafe_allow_html=True)

PRETTY = {
    'police_station': 'Police station', 'veh_type': 'Vehicle type',
    'event_type': 'Planned vs unplanned', 'hour_sin': 'Time of day',
    'hour_cos': 'Time of day', 'corridor': 'Corridor', 'dayofweek': 'Day of week',
    'event_cause': 'Event cause', 'cause_group': 'Cause category',
    'corridor_group': 'Corridor class', 'cause_corridor': 'Cause x corridor',
    'zone': 'Zone', 'junction': 'Junction', 'month': 'Month',
    'is_weekend': 'Weekend', 'is_night': 'Night-time', 'hour': 'Hour',
}
APRIL = pd.Timestamp('2024-04-01', tz='UTC')


@st.cache_resource
def load_pipeline():
    pipe = EventImpactPipeline(use_embeddings=False)
    pipe.load('models/')
    return pipe


@st.cache_data
def load_dataset():
    return clean_data(load_data())


@st.cache_data
def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def corridor_coords():
    g = df[df['corridor'] != 'Non-corridor'].groupby('corridor').agg(
        lat=('latitude', 'mean'), lng=('longitude', 'mean'),
        events=('id', 'count'),
        closure_rate=('target_road_closure', 'mean'),
        priority=('target_high_priority', 'mean')).reset_index()
    return g


@st.cache_data
def april_predictions():
    """Score every April-2024 holdout event once for the live feed."""
    sub = df[df['created_date'] >= APRIL].sort_values('created_date').copy()
    fe = engineer_features(sub, fit_encoders=False, encoders=pipe.encoders)
    X = fe['X']
    for col in pipe.predictor.feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[pipe.predictor.feature_names]
    preds = pipe.predictor.predict(X)
    sub = sub.reset_index(drop=True)
    sub['closure_prob'] = preds['closure_prob']
    sub['closure_pred'] = preds['closure_class']
    sub['actual_closure'] = sub['target_road_closure'].values
    return sub[['id', 'created_date', 'corridor', 'event_cause', 'latitude', 'longitude',
                'closure_prob', 'closure_pred', 'actual_closure']]


pipe = load_pipeline()
df = load_dataset()
metrics = load_json(os.path.join('models', 'metrics.json'))
learning = load_json(os.path.join('models', 'learning_curve.json'))

st.title('Event-Driven Traffic Impact')
st.markdown(
    '<p style="font-family: Georgia, serif; font-size: 1.05rem; color: #444; '
    'margin-top: -0.5rem;">Forecast congestion impact, deploy resources, learn after the event</p>',
    unsafe_allow_html=True
)
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# ---------------- Sidebar ----------------
sb = st.sidebar
sb.markdown(
    '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
    'letter-spacing: 0.1em; color: #666; margin-bottom: 0.5rem;">SCENARIO</p>',
    unsafe_allow_html=True
)
preset_name = sb.selectbox('Preset', ['Custom'] + list(SCENARIOS.keys()))
sp = SCENARIOS.get(preset_name, {})

cause_opts = df['event_cause'].value_counts().index.tolist()
corridor_opts = sorted([c for c in df['corridor'].unique() if c != 'Non-corridor']) + ['Non-corridor']
veh_opts = ['unknown'] + [v for v in df['veh_type'].unique() if v != 'unknown']
type_opts = ['unplanned', 'planned']


def _idx(opts, val, default=0):
    return opts.index(val) if val in opts else default


sb.markdown('<hr class="section-divider">', unsafe_allow_html=True)
sb.markdown(
    '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
    'letter-spacing: 0.1em; color: #666; margin-bottom: 0.5rem;">EVENT CONFIGURATION</p>',
    unsafe_allow_html=True
)
event_type = sb.selectbox('Event Type', type_opts, index=_idx(type_opts, sp.get('event_type')))
event_cause = sb.selectbox('Event Cause', cause_opts, index=_idx(cause_opts, sp.get('event_cause')))
corridor = sb.selectbox('Corridor', corridor_opts, index=_idx(corridor_opts, sp.get('corridor')))
vehicle_type = sb.selectbox('Vehicle Type', veh_opts, index=_idx(veh_opts, sp.get('veh_type')))
hour = sb.slider('Hour of Day', 0, 23, int(sp.get('hour', 14)))
description = sb.text_area('Description', sp.get('description', 'Describe the event and expected impact'))
closure_input = sp.get('requires_road_closure', 'FALSE')
lat = float(sp.get('latitude', 12.97))
lng = float(sp.get('longitude', 77.59))

sb.markdown('<hr class="section-divider">', unsafe_allow_html=True)
sb.markdown(
    '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
    'letter-spacing: 0.1em; color: #666; margin-bottom: 0.5rem;">FORECAST PERFORMANCE</p>',
    unsafe_allow_html=True
)
if metrics:
    cl, rs = metrics['closure'], metrics['resolution']
    sb.metric('Closure AUC', f"{cl['auc']:.2f}",
              delta=f"+{cl.get('auc_lift_vs_baseline', 0):.2f} vs baseline",
              help='Road-closure forecast on held-out April events. Delta = lift over '
                   'the corridor-historical-rate heuristic BTP uses today.')
    sb.metric('Resolution Median Err', f"{rs['median_ae_min']:.0f} min",
              help='Median absolute error of clearance-time estimate')
    sb.metric('80% Interval Coverage', f"{rs.get('conformal_coverage_80', rs['interval_coverage_80'])*100:.0f}%",
              help='Conformally calibrated 10-90% interval coverage on unseen events')
    sb.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.6rem; color: #999; '
        'margin-top: 0.4rem;">'
        f"Temporal holdout: trained {metrics['train_period']}, validated on "
        f"{metrics['n_test']} unseen {metrics['test_period']} events. "
        'Severity tier is a corridor rule (encoded, not forecast).</p>',
        unsafe_allow_html=True
    )

# build current event + prediction (shared by tabs)
event = build_event_row(
    id='REALTIME_001', event_type=event_type, event_cause=event_cause, corridor=corridor,
    veh_type=vehicle_type, description=description or 'No description',
    requires_road_closure=closure_input, latitude=lat, longitude=lng,
    police_station=sp.get('police_station', 'Unknown'), zone=sp.get('zone', 'Unknown'),
    created_date=f'2024-04-01 {hour:02d}:00:00+00:00',
    start_datetime=f'2024-04-01 {hour:02d}:00:00+00:00',
    modified_datetime=f'2024-04-01 {hour:02d}:00:00+00:00',
)
pred = pipe.predict_event(event)

tabs = st.tabs(['Impact Prediction', 'Deployment Map', 'Diversion Plan',
                'Live Feed', 'Learning Loop', 'Analytics'])

# --------------- TAB 1: Impact Prediction ---------------
with tabs[0]:
    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        severity_label = 'HIGH' if pred['predicted_severity'] == 'HIGH' else 'LOW'
        badge_class = 'severity-high' if severity_label == 'HIGH' else 'severity-low'
        st.markdown(
            '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
            'letter-spacing: 0.08em; color: #666; margin-bottom: 0.3rem;">PREDICTED IMPACT</p>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<span class="{badge_class}">{severity_label}</span> '
            f'<span class="mono" style="color: #666; font-size: 0.8rem;">'
            f'Probability: {pred["severity_probability"]*100:.1f}%</span>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<p style="font-family: Courier New, Courier, monospace; font-size: 0.62rem; '
            'color: #999; margin-top: 0.2rem;">Severity tier follows BTP corridor '
            'classification; closure and clearance time are the forecast outputs.</p>',
            unsafe_allow_html=True
        )
        closure_label = 'YES' if pred['road_closure_predicted'] else 'NO'
        st.markdown(
            f'<p style="margin-top: 1rem; font-family: Courier New, Courier, monospace; '
            f'font-size: 0.72rem; color: #444;">Road closure required: <strong>{closure_label}</strong> '
            f'({pred["road_closure_probability"]*100:.1f}% probability)</p>',
            unsafe_allow_html=True
        )
        res_min = pred['predicted_resolution_minutes']
        lo = pred.get('resolution_min_lower')
        hi = pred.get('resolution_min_upper')
        rng = f' (range: {lo:.0f} - {hi:.0f} min)' if lo and hi else ''
        st.markdown(
            f'<p style="font-family: Courier New, Courier, monospace; font-size: 0.72rem; color: #444;">'
            f'Clearance time: <strong>{res_min:.0f} min</strong>{rng}</p>',
            unsafe_allow_html=True
        )

        # ---- Operator brief (deployment order) ----
        dp = pipe.diversion.plan_diversion(
            corridor, pred['severity_probability'], pred['road_closure_probability'], 50)
        brief = operator_brief(pred, corridor, dp)
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        routes_html = ''
        if brief['diversion_rate']:
            routes_html = f"Divert {brief['diversion_rate']:.0f}% of volume"
            if brief['routes']:
                routes_html += ' via ' + ', '.join(
                    f"{r['route']} ({r['pct']:.0f}%)" for r in brief['routes'])
        else:
            routes_html = 'Diversion not required'
        st.markdown(
            f'<div class="brief">'
            f'<div class="band">DEPLOYMENT ORDER — {brief["severity_band"]}</div>'
            f'{corridor}<br>'
            f'Officers: <b>{brief["officers"]}</b> &nbsp; Barricades: <b>{brief["barricades"]}</b><br>'
            f'Road closure: <b>{closure_label}</b> ({pred["road_closure_probability"]*100:.0f}%)<br>'
            f'Est. clearance: <b>{brief["clearance"]}</b><br>'
            f'{routes_html}'
            f'</div>',
            unsafe_allow_html=True
        )
        st.download_button('Download deployment order', brief['text'],
                           file_name=f'deployment_order_{corridor.replace(" ", "_")}.txt',
                           mime='text/plain')

    with col_right:
        severity_color = '#1a1a1a' if pred['predicted_severity'] == 'HIGH' else '#888888'
        closure_color = '#1a1a1a' if pred['road_closure_predicted'] else '#888888'
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Severity tier', 'Road closure', 'Clearance time', 'Clearance range'),
            specs=[[{'type': 'indicator'}, {'type': 'indicator'}],
                   [{'type': 'indicator'}, {'type': 'indicator'}]]
        )
        fig.add_trace(go.Indicator(
            mode='number+gauge', value=pred['severity_probability'] * 100,
            number={'suffix': '%', 'font': {'color': severity_color, 'family': FONT_MONO}},
            gauge={'axis': {'range': [0, 100], 'tickfont': {'family': FONT_MONO}},
                   'bar': {'color': severity_color}, 'bgcolor': '#eee',
                   'threshold': {'line': {'color': '#d4a017', 'width': 3}, 'thickness': 0.75, 'value': 50}},
            title={'text': f"<b>{pred['predicted_severity']}</b>", 'font': {'family': FONT_SERIF}}
        ), row=1, col=1)
        fig.add_trace(go.Indicator(
            mode='number+gauge', value=pred['road_closure_probability'] * 100,
            number={'suffix': '%', 'font': {'color': closure_color, 'family': FONT_MONO}},
            gauge={'axis': {'range': [0, 100], 'tickfont': {'family': FONT_MONO}},
                   'bar': {'color': closure_color}, 'bgcolor': '#eee',
                   'threshold': {'line': {'color': '#d4a017', 'width': 3}, 'thickness': 0.75, 'value': 50}},
            title={'text': f"<b>{'YES' if pred['road_closure_predicted'] else 'NO'}</b>", 'font': {'family': FONT_SERIF}}
        ), row=1, col=2)
        fig.add_trace(go.Indicator(
            mode='number', value=pred['predicted_resolution_minutes'] or 0,
            number={'suffix': ' min', 'font': {'color': '#d4a017', 'family': FONT_MONO}},
            title={'text': 'Estimated', 'font': {'family': FONT_SERIF}}
        ), row=2, col=1)
        if lo and hi:
            fig.add_trace(go.Indicator(
                mode='number+delta', value=float(hi),
                number={'suffix': ' min', 'font': {'color': '#444', 'family': FONT_MONO}},
                delta={'reference': float(lo), 'relative': False, 'valueformat': '.0f',
                       'font': {'family': FONT_MONO}},
                title={'text': '10th-90th pct', 'font': {'family': FONT_SERIF, 'size': 11}}
            ), row=2, col=2)
        fig.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=10),
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          font={'family': FONT_SERIF, 'color': '#1a1a1a'})
        st.plotly_chart(fig, use_container_width=True)

        # ---- Why this closure forecast (XGBoost SHAP contributions) ----
        st.markdown(
            '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
            'letter-spacing: 0.08em; color: #666; margin: 0.5rem 0 0.2rem;">'
            'WHY THIS CLOSURE FORECAST</p>', unsafe_allow_html=True)
        contribs = pipe.explain_event(event, task='closure', top_k=6)
        if contribs:
            names = [PRETTY.get(n, n) for n, _ in contribs][::-1]
            vals = [v for _, v in contribs][::-1]
            colors = ['#1a1a1a' if v > 0 else '#b8a98a' for v in vals]
            fig_w = go.Figure(go.Bar(x=vals, y=names, orientation='h',
                                     marker_color=colors))
            fig_w.update_layout(
                height=230, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                xaxis={'title': {'text': 'push toward closure  ->', 'font': {'family': FONT_MONO, 'size': 9}},
                       'tickfont': {'family': FONT_MONO, 'size': 9}, 'zeroline': True, 'zerolinecolor': '#999'},
                yaxis={'tickfont': {'family': FONT_MONO, 'size': 9}})
            st.plotly_chart(fig_w, use_container_width=True)

# --------------- TAB 2: Deployment Map ---------------
with tabs[1]:
    st.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
        'letter-spacing: 0.08em; color: #666; margin-bottom: 0.5rem;">'
        'OFFICER, BARRICADE AND DIVERSION DEPLOYMENT (OFFLINE MAP)</p>',
        unsafe_allow_html=True
    )
    with st.spinner('Computing optimal deployment...'):
        rec_result = pipe.recommend_resources()
    recs = [r for r in rec_result['recommendations'] if r['corridor'] != 'Non-corridor']
    coords = corridor_coords().set_index('corridor')

    rows = []
    for r in recs:
        if r['corridor'] in coords.index:
            c = coords.loc[r['corridor']]
            rows.append({'corridor': r['corridor'], 'lat': c['lat'], 'lng': c['lng'],
                         'officers': r['officers_deployed'], 'barricades': r['barricades'],
                         'severity': float(c['closure_rate'])})
    corr_map = pd.DataFrame(rows)

    # station deployment from the solver allocations
    alloc = rec_result['solution'].get('allocations', {})
    station_deploy = {}
    for corr, a in alloc.items():
        for ps, n in a.items():
            station_deploy[ps] = station_deploy.get(ps, 0) + n
    st_coords = df.groupby('police_station').agg(lat=('latitude', 'mean'),
                                                 lng=('longitude', 'mean')).reset_index()
    st_coords = st_coords[st_coords['police_station'].isin(station_deploy.keys())].copy()
    st_coords['deployed'] = st_coords['police_station'].map(station_deploy)

    # diversion arrows: corridor -> alternate route centroid
    arrows = []
    for plan in rec_result.get('diversion_plans', []):
        if plan['corridor'] not in coords.index:
            continue
        src = coords.loc[plan['corridor']]
        for alt in plan['alternate_routes'][:2]:
            if alt['route'] in coords.index:
                dst = coords.loc[alt['route']]
                arrows.append((src['lat'], src['lng'], dst['lat'], dst['lng'],
                               alt['recommended_diversion_pct']))

    if len(corr_map):
        fig_map = mapping.deployment_map_fig(corr_map, st_coords, arrows,
                                             title='Recommended Deployment — Bengaluru Corridors')
        st.plotly_chart(fig_map, use_container_width=True)

    tot_off = sum(r['officers_deployed'] for r in recs)
    st.markdown(
        f'<p class="mono" style="font-size: 0.72rem; color: #666;">'
        f'{tot_off} officers across {len(recs)} corridors from {len(st_coords)} stations '
        f'(blue squares). Gold dotted lines = recommended diversion routes. '
        f'Unmet corridors: {len(rec_result["solution"]["unmet_demand"])}</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<p class="mono" style="font-size: 0.62rem; color: #999;">'
        'Allocation reflects current/recent demand (event volume x forecast severity x '
        'closure rate). The validated forecast is event-level (closure AUC 0.78); closures '
        'do not concentrate predictably by corridor month-to-month, so this is demand-based '
        'staging, not a corridor hotspot prediction.</p>',
        unsafe_allow_html=True
    )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    rec_data = pd.DataFrame([{'Corridor': r['corridor'], 'Officers': r['officers_deployed'],
                              'Coverage': r['coverage_pct'], 'Barricades': r['barricades']}
                             for r in recs])
    fig_rec = px.bar(rec_data.sort_values('Officers'), x='Officers', y='Corridor',
                     color='Coverage', color_continuous_scale=['#ddd', '#666', '#1a1a1a'],
                     orientation='h', height=480)
    fig_rec.update_layout(
        title={'text': 'Officers Deployed per Corridor', 'font': {'family': FONT_SERIF}},
        xaxis={'title': None, 'tickfont': {'family': FONT_MONO}},
        yaxis={'title': None, 'categoryorder': 'total ascending', 'tickfont': {'family': FONT_MONO}},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'family': FONT_SERIF, 'color': '#1a1a1a'}, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_rec, use_container_width=True)

# --------------- TAB 3: Diversion Plan ---------------
with tabs[2]:
    st.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
        'letter-spacing: 0.08em; color: #666; margin-bottom: 0.5rem;">'
        'TRAFFIC DIVERSION AND ALTERNATE ROUTING</p>', unsafe_allow_html=True)
    diversion_plans = rec_result.get('diversion_plans', [])
    if not diversion_plans:
        st.markdown('<p style="font-family: Georgia, serif; color: #888; font-style: italic;">'
                    'No diversion plans recommended.</p>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<p style="font-family: Courier New, Courier, monospace; font-size: 0.72rem; color: #444;">'
            f'{len(diversion_plans)} diversion plans active. '
            f'Safe diversion rate 10-25% of traffic volume per research guidelines.</p>',
            unsafe_allow_html=True)
        for plan in diversion_plans[:8]:
            st.markdown(
                f'<div class="plan-card"><h4>{plan["corridor"]}</h4>'
                f'<p class="meta">Diversion: <strong>{plan["diversion_rate"]}%</strong> | '
                f'Severity: {plan["severity"]:.2f} | '
                f'Barricades: {plan["barricade_plan"]["total_barricades"]}</p>',
                unsafe_allow_html=True)
            for alt in plan['alternate_routes'][:4]:
                st.markdown(
                    f'<p class="meta" style="margin-left: 1rem; margin-bottom: 0.15rem;">'
                    f'{alt["route"]} -- divert {alt["recommended_diversion_pct"]}% '
                    f'(residual capacity: {alt["residual_capacity"]:.0%})</p>',
                    unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

# --------------- TAB 4: Live Feed ---------------
with tabs[3]:
    st.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
        'letter-spacing: 0.08em; color: #666; margin-bottom: 0.5rem;">'
        'REAL-TIME EVENT STREAM — APRIL 2024 (replayed in time order)</p>',
        unsafe_allow_html=True)
    stream = april_predictions()
    N = len(stream)
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        play = st.button('Play stream')
    with c2:
        reset = st.button('Reset')
    if 'feed_pos' not in st.session_state or reset:
        st.session_state.feed_pos = min(100, N)
    pos = c3.slider('Events streamed', 0, N, st.session_state.feed_pos, step=10)
    st.session_state.feed_pos = pos

    metric_ph = st.empty()
    map_ph = st.empty()
    ticker_ph = st.empty()

    def render(k):
        cur = stream.iloc[:k]
        closures = int(cur['closure_pred'].sum())
        actual = int(cur['actual_closure'].sum())
        hit = int(((cur['closure_pred'] == 1) & (cur['actual_closure'] == 1)).sum())
        with metric_ph.container():
            m = st.columns(4)
            m[0].metric('Events processed', f'{k}')
            m[1].metric('Closures forecast', f'{closures}')
            m[2].metric('Actual closures', f'{actual}')
            m[3].metric('Caught (true positive)', f'{hit}')
        if k > 0:
            fig_f = go.Figure(go.Scatter(
                x=cur['longitude'], y=cur['latitude'], mode='markers',
                marker=dict(size=9, color=cur['closure_pred'],
                            colorscale=[[0, '#b8a98a'], [1, '#1a1a1a']],
                            line=dict(width=0.5, color='#fff'), opacity=0.8),
                text=cur['corridor'],
                hovertemplate='%{text}<br>closure forecast: %{marker.color}<extra></extra>'))
            fig_f.update_layout(
                height=420, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#f3efe6',
                margin=dict(l=10, r=10, t=30, b=10),
                title={'text': 'Live incident map (dark = closure forecast)', 'font': {'family': FONT_SERIF}})
            fig_f.update_xaxes(visible=False)
            fig_f.update_yaxes(visible=False, scaleanchor='x', scaleratio=1.0)
            map_ph.plotly_chart(fig_f, use_container_width=True)
            last = cur.iloc[-1]
            ticker_ph.markdown(
                f'<p class="mono" style="font-size:0.72rem;color:#444;">Latest: '
                f'<b>{last["event_cause"]}</b> on {last["corridor"]} — closure forecast '
                f'<b>{"YES" if last["closure_pred"] else "NO"}</b> '
                f'({last["closure_prob"]*100:.0f}%)</p>', unsafe_allow_html=True)

    if play:
        for k in range(max(pos, 10), N + 1, 20):
            render(k)
            time.sleep(0.25)
        st.session_state.feed_pos = N
    else:
        render(pos)

# --------------- TAB 5: Learning Loop ---------------
with tabs[4]:
    st.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
        'letter-spacing: 0.08em; color: #666; margin-bottom: 0.5rem;">'
        'POST-EVENT LEARNING — CLOSED-LOOP MONITORING</p>', unsafe_allow_html=True)
    if not learning:
        st.info('Run  py -m src.evaluate  to generate the learning-loop artifact.')
    else:
        m = st.columns(3)
        m[0].metric('Cumulative closure accuracy', f"{learning['cumulative_accuracy']*100:.0f}%",
                    help='Predicted-vs-actual closure accuracy over the April stream')
        m[1].metric('Forecast before / after retrain',
                    f"{learning['static_auc']:.2f} -> {learning['retrained_auc']:.2f}",
                    help='AUC on the still-unseen second half after folding resolved events back in')
        m[2].metric('Drift status', 'STABLE' if learning['stable'] else 'SHIFT DETECTED')

        roll = learning['rolling']
        fig_l = go.Figure(go.Scatter(
            x=roll['x'], y=roll['accuracy'], mode='lines',
            line=dict(color='#1a1a1a', width=2), name='Rolling accuracy'))
        fig_l.add_hline(y=0.7, line_dash='dot', line_color='#d4a017',
                        annotation_text='retrain alert threshold',
                        annotation_font={'family': FONT_MONO, 'size': 9})
        fig_l.update_layout(
            height=360, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            title={'text': f"Rolling closure-forecast accuracy ({learning['rolling_window']}-event window)",
                   'font': {'family': FONT_SERIF}},
            xaxis={'title': {'text': 'events processed', 'font': {'family': FONT_MONO, 'size': 10}},
                   'tickfont': {'family': FONT_MONO}},
            yaxis={'range': [0, 1], 'tickfont': {'family': FONT_MONO}},
            font={'family': FONT_SERIF, 'color': '#1a1a1a'}, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_l, use_container_width=True)
        st.markdown(
            '<p class="mono" style="font-size:0.7rem;color:#666;">'
            'Every resolved event is logged (predicted vs actual) and feeds a rolling drift monitor. '
            'When accuracy holds, no action is needed; if it falls below threshold, the retrain trigger '
            'folds the new labelled events back into training. On this stable April window the forecast '
            'stays calibrated after retraining (no degradation) — the loop is the safety mechanism that '
            'adapts the model when drift does appear.</p>', unsafe_allow_html=True)

# --------------- TAB 6: Analytics ---------------
with tabs[5]:
    anal_tabs = st.tabs(['Events by Cause', 'Hourly Distribution', 'Corridor Risk', 'Corridor Map'])
    with anal_tabs[0]:
        cc = df['event_cause'].value_counts().reset_index()
        cc.columns = ['Cause', 'Count']
        fig3 = px.bar(cc, x='Cause', y='Count', color='Count',
                      color_continuous_scale=['#ddd', '#888', '#1a1a1a'])
        fig3.update_layout(title={'text': 'Historical Events by Cause', 'font': {'family': FONT_SERIF}},
                           xaxis_tickangle=-45, xaxis={'tickfont': {'family': FONT_MONO, 'size': 10}},
                           yaxis={'tickfont': {'family': FONT_MONO}}, paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', font={'color': '#1a1a1a'}, height=400)
        st.plotly_chart(fig3, use_container_width=True)
    with anal_tabs[1]:
        hourly = df.groupby('hour').size().reset_index(name='count')
        fig4 = px.bar(hourly, x='hour', y='count', color='count',
                      color_continuous_scale=['#ddd', '#888', '#1a1a1a'])
        fig4.update_layout(title={'text': 'Events by Hour of Day', 'font': {'family': FONT_SERIF}},
                           xaxis=dict(tickmode='linear', tick0=0, dtick=2, tickfont={'family': FONT_MONO}),
                           yaxis={'tickfont': {'family': FONT_MONO}}, paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', font={'color': '#1a1a1a'}, height=400)
        st.plotly_chart(fig4, use_container_width=True)
    with anal_tabs[2]:
        cr = df.groupby('corridor').agg(events=('id', 'count'),
                                        high_priority=('target_high_priority', 'mean'),
                                        closure_rate=('target_road_closure', 'mean')).reset_index()
        cr['risk_score'] = (cr['high_priority'] * 0.5 + cr['closure_rate'] * 0.3 +
                            cr['events'] / cr['events'].max() * 0.2)
        cr = cr.sort_values('risk_score', ascending=False).head(15)
        fig5 = px.bar(cr, x='risk_score', y='corridor', color='events',
                      color_continuous_scale=['#eee', '#888', '#1a1a1a'], orientation='h',
                      title='Corridor Risk Score (Composite)')
        fig5.update_layout(yaxis={'categoryorder': 'total ascending', 'tickfont': {'family': FONT_MONO}},
                           xaxis={'tickfont': {'family': FONT_MONO}}, paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', font={'color': '#1a1a1a', 'family': FONT_SERIF},
                           height=500)
        st.plotly_chart(fig5, use_container_width=True)
    with anal_tabs[3]:
        g = corridor_coords()
        fig6 = mapping.corridor_points_fig(g, color_col='priority', size_col='events',
                                           title='Corridor Geographic Distribution (offline map)',
                                           color_label='High-priority rate')
        st.plotly_chart(fig6, use_container_width=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
st.markdown(
    '<p style="font-family: Courier New, Courier, monospace; font-size: 0.65rem; '
    'letter-spacing: 0.05em; color: #999; text-align: center;">'
    'Flipkart GRIDLOCK 2.0 - PS2: Event-Driven Congestion | '
    'XGBoost forecasts + Conformal intervals + Greedy allocation + Geographic diversion + Post-event learning</p>',
    unsafe_allow_html=True
)
