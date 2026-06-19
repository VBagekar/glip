import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import EventImpactPipeline
from src.data_loader import load_data, clean_data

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
.mono {{
    font-family: {FONT_MONO};
}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    pipe = EventImpactPipeline(use_embeddings=False)
    pipe.load('models/')
    return pipe

@st.cache_data
def load_dataset():
    df = load_data()
    df = clean_data(df)
    return df

@st.cache_data
def load_metrics():
    import json
    path = os.path.join('models', 'metrics.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

pipe = load_pipeline()
df = load_dataset()
metrics = load_metrics()

st.title('Event-Driven Traffic Impact')
st.markdown(
    '<p style="font-family: Georgia, serif; font-size: 1.05rem; color: #444; '
    'margin-top: -0.5rem;">Predict congestion impact and deploy resources</p>',
    unsafe_allow_html=True
)
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

sidebar_col = st.sidebar
sidebar_col.markdown(
    '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
    'letter-spacing: 0.1em; color: #666; margin-bottom: 1rem;">CONFIGURATION</p>',
    unsafe_allow_html=True
)
event_type = sidebar_col.selectbox('Event Type', ['unplanned', 'planned'])
event_cause = sidebar_col.selectbox('Event Cause',
    df['event_cause'].value_counts().index.tolist())
corridor = sidebar_col.selectbox('Corridor',
    sorted([c for c in df['corridor'].unique() if c != 'Non-corridor']) + ['Non-corridor'])
vehicle_type = sidebar_col.selectbox('Vehicle Type',
    ['unknown'] + [v for v in df['veh_type'].unique() if v != 'unknown'])
hour = sidebar_col.slider('Hour of Day', 0, 23, 14)
description = sidebar_col.text_area('Description',
    'Describe the event and expected traffic impact')

sidebar_col.markdown('<hr class="section-divider">', unsafe_allow_html=True)
sidebar_col.markdown(
    '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
    'letter-spacing: 0.1em; color: #666; margin-bottom: 0.5rem;">FORECAST PERFORMANCE</p>',
    unsafe_allow_html=True
)
if metrics:
    cl = metrics['closure']
    rs = metrics['resolution']
    sidebar_col.metric('Closure AUC', f"{cl['auc']:.2f}",
                       help='Road-closure forecast, ROC-AUC on held-out future events')
    sidebar_col.metric('Resolution Median Err', f"{rs['median_ae_min']:.0f} min",
                       help='Median absolute error of clearance-time estimate')
    sidebar_col.metric('80% Interval Coverage', f"{rs['interval_coverage_80']*100:.0f}%",
                       help='Share of actual clearance times that fell inside the predicted 10-90% range')
    sidebar_col.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.62rem; color: #999; '
        'margin-top: 0.4rem;">'
        f"Temporal holdout: trained on {metrics['train_period']}, validated on "
        f"{metrics['n_test']} unseen {metrics['test_period']} events. "
        'Severity tier is a corridor-classification rule (encoded, not forecast).</p>',
        unsafe_allow_html=True
    )
else:
    sidebar_col.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.65rem; color: #999;">'
        'Run <span class="mono">py -m src.evaluate</span> to generate temporal metrics.</p>',
        unsafe_allow_html=True
    )

tabs = st.tabs(['Impact Prediction', 'Resource Deployment', 'Diversion Plan', 'Analytics'])

# --------------- TAB 1: Impact Prediction ---------------
with tabs[0]:
    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        event_data = pd.DataFrame([{
            'id': 'REALTIME_001',
            'event_type': event_type,
            'event_cause': event_cause,
            'corridor': corridor,
            'latitude': 12.97,
            'longitude': 77.59,
            'endlatitude': 0,
            'endlongitude': 0,
            'address': '',
            'end_address': '',
            'police_station': 'Unknown',
            'zone': 'Unknown',
            'junction': 'Unknown',
            'veh_type': vehicle_type,
            'veh_no': 'unknown',
            'description': description or 'No description',
            'created_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S+00:00'),
            'start_datetime': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S+00:00'),
            'end_datetime': '',
            'modified_datetime': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S+00:00'),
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
            'map_file': ''
        }])

        event_clean = clean_data(event_data)
        pred = pipe.predict_event(event_clean)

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
            'classification; closure and clearance time below are the forecast outputs.</p>',
            unsafe_allow_html=True
        )

        closure_label = 'YES' if pred['road_closure_predicted'] else 'NO'
        st.markdown(
            f'<p style="margin-top: 1rem; font-family: Courier New, Courier, monospace; '
            f'font-size: 0.72rem; color: #444;">'
            f'Road closure required: <strong>{closure_label}</strong> '
            f'({pred["road_closure_probability"]*100:.1f}% probability)</p>',
            unsafe_allow_html=True
        )

        res_min = pred['predicted_resolution_minutes']
        lo = pred.get('resolution_min_lower', None)
        hi = pred.get('resolution_min_upper', None)
        if lo and hi:
            st.markdown(
                f'<p style="font-family: Courier New, Courier, monospace; font-size: 0.72rem; color: #444;">'
                f'Resolution time: <strong>{res_min:.0f} min</strong> '
                f'(range: {lo:.0f} - {hi:.0f} min)</p>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<p style="font-family: Courier New, Courier, monospace; font-size: 0.72rem; color: #444;">'
                f'Resolution time: <strong>{res_min:.0f} min</strong></p>',
                unsafe_allow_html=True
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown(
            '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
            'letter-spacing: 0.08em; color: #666; margin-bottom: 0.3rem;">EVENT DETAILS</p>',
            unsafe_allow_html=True
        )
        dc = st.columns(3)
        with dc[0]:
            st.markdown(f'<p class="mono" style="font-size:0.8rem;"><strong>Type</strong><br>{event_type}</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="mono" style="font-size:0.8rem;"><strong>Cause</strong><br>{event_cause}</p>', unsafe_allow_html=True)
        with dc[1]:
            st.markdown(f'<p class="mono" style="font-size:0.8rem;"><strong>Corridor</strong><br>{corridor}</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="mono" style="font-size:0.8rem;"><strong>Time</strong><br>{hour}:00</p>', unsafe_allow_html=True)
        with dc[2]:
            vt = vehicle_type.replace('_', '-') if vehicle_type != 'unknown' else 'N/A'
            st.markdown(f'<p class="mono" style="font-size:0.8rem;"><strong>Vehicle</strong><br>{vt}</p>', unsafe_allow_html=True)

    with col_right:
        severity_color = '#1a1a1a' if pred['predicted_severity'] == 'HIGH' else '#888888'
        closure_color = '#1a1a1a' if pred['road_closure_predicted'] else '#888888'

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Severity', 'Road Closure', 'Resolution Time', 'Uncertainty Range'),
            specs=[[{'type': 'indicator'}, {'type': 'indicator'}],
                   [{'type': 'indicator'}, {'type': 'indicator'}]]
        )

        fig.add_trace(go.Indicator(
            mode='number+gauge',
            value=pred['severity_probability'] * 100,
            number={'suffix': '%', 'font': {'color': severity_color, 'family': FONT_MONO}},
            gauge={
                'axis': {'range': [0, 100], 'tickfont': {'family': FONT_MONO}},
                'bar': {'color': severity_color},
                'bgcolor': '#eee',
                'threshold': {
                    'line': {'color': '#d4a017', 'width': 3},
                    'thickness': 0.75,
                    'value': 50
                }
            },
            title={'text': f"<b>{pred['predicted_severity']}</b>",
                   'font': {'family': FONT_SERIF}}
        ), row=1, col=1)

        fig.add_trace(go.Indicator(
            mode='number+gauge',
            value=pred['road_closure_probability'] * 100,
            number={'suffix': '%', 'font': {'color': closure_color, 'family': FONT_MONO}},
            gauge={
                'axis': {'range': [0, 100], 'tickfont': {'family': FONT_MONO}},
                'bar': {'color': closure_color},
                'bgcolor': '#eee',
                'threshold': {
                    'line': {'color': '#d4a017', 'width': 3},
                    'thickness': 0.75,
                    'value': 50
                }
            },
            title={'text': f"<b>{'YES' if pred['road_closure_predicted'] else 'NO'}</b>",
                   'font': {'family': FONT_SERIF}}
        ), row=1, col=2)

        if pred['predicted_resolution_minutes']:
            fig.add_trace(go.Indicator(
                mode='number',
                value=pred['predicted_resolution_minutes'],
                number={'suffix': ' min', 'font': {'color': '#d4a017', 'family': FONT_MONO}},
                title={'text': 'Estimated Time',
                       'font': {'family': FONT_SERIF}}
            ), row=2, col=1)
        else:
            fig.add_trace(go.Indicator(
                mode='number', value=0,
                number={'font': {'color': '#ccc'}},
                title={'text': 'No Data'}
            ), row=2, col=1)

        lo_val = pred.get('resolution_min_lower', None)
        hi_val = pred.get('resolution_min_upper', None)
        if lo_val and hi_val:
            lo_v = float(lo_val) if not isinstance(lo_val, (int, float)) else lo_val
            hi_v = float(hi_val) if not isinstance(hi_val, (int, float)) else hi_val
            fig.add_trace(go.Indicator(
                mode='number+delta',
                value=hi_v,
                number={'suffix': ' min', 'font': {'color': '#444', 'family': FONT_MONO}},
                delta={'reference': lo_v, 'relative': False,
                       'valueformat': '.0f',
                       'font': {'family': FONT_MONO}},
                title={'text': '10th - 90th Percentile',
                       'font': {'family': FONT_SERIF, 'size': 11}}
            ), row=2, col=2)

        fig.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'family': FONT_SERIF, 'color': '#1a1a1a'}
        )
        st.plotly_chart(fig, use_container_width=True)

# --------------- TAB 2: Resource Deployment ---------------
with tabs[1]:
    st.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
        'letter-spacing: 0.08em; color: #666; margin-bottom: 0.5rem;">'
        'OFFICER AND BARRICADE DEPLOYMENT BY CORRIDOR</p>',
        unsafe_allow_html=True
    )

    with st.spinner('Computing optimal deployment...'):
        rec_result = pipe.recommend_resources()

    recs = rec_result['recommendations']
    top_recs = [r for r in recs if r['corridor'] != 'Non-corridor']

    col_left, col_right = st.columns([1.5, 1])

    with col_left:
        rec_data = pd.DataFrame([{
            'Corridor': r['corridor'],
            'Officers': r['officers_deployed'],
            'Requested': r['officers_requested'],
            'Coverage': r['coverage_pct'],
            'Barricades': r['barricades'],
            'Diversion': r['diversion_recommended'],
            'Priority': r['priority']
        } for r in top_recs])

        fig_rec = px.bar(
            rec_data.sort_values('Officers', ascending=True),
            x='Officers',
            y='Corridor',
            color='Coverage',
            color_continuous_scale=['#ddd', '#666', '#1a1a1a'],
            orientation='h',
            height=550,
        )
        fig_rec.update_layout(
            title={'text': 'Officers Deployed per Corridor', 'font': {'family': FONT_SERIF}},
            xaxis={'title': None, 'tickfont': {'family': FONT_MONO}},
            yaxis={'title': None, 'categoryorder': 'total ascending', 'tickfont': {'family': FONT_MONO}},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'family': FONT_SERIF, 'color': '#1a1a1a'},
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_rec, use_container_width=True)

    with col_right:
        st.markdown(
            '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
            'letter-spacing: 0.08em; color: #666; margin-bottom: 0.5rem;">'
            'DEPLOYMENT ORDER</p>',
            unsafe_allow_html=True
        )
        prioritised = sorted(top_recs, key=lambda r: r['coverage_pct'])
        for r in prioritised[:7]:
            label = r['priority']
            st.markdown(
                f'<div class="plan-card">'
                f'<h4>{r["corridor"]}</h4>'
                f'<p class="meta">'
                f'Officers: {r["officers_deployed"]}/{r["officers_requested"]} '
                f'({r["coverage_pct"]}%) | '
                f'Barricades: {r["barricades"]} | '
                f'Priority: {label}'
                f'</p>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    tot_off = sum(r['officers_deployed'] for r in top_recs)
    n_corr = len(top_recs)
    n_unmet = len(rec_result['solution']['unmet_demand'])
    st.markdown(
        f'<p class="mono" style="font-size: 0.72rem; color: #666;">'
        f'Total officers allocated: {tot_off} across {n_corr} corridors. '
        f'Unmet corridors: {n_unmet}</p>',
        unsafe_allow_html=True
    )

# --------------- TAB 3: Diversion Plan ---------------
with tabs[2]:
    st.markdown(
        '<p style="font-family: Courier New, Courier, monospace; font-size: 0.7rem; '
        'letter-spacing: 0.08em; color: #666; margin-bottom: 0.5rem;">'
        'TRAFFIC DIVERSION AND ALTERNATE ROUTING</p>',
        unsafe_allow_html=True
    )
    diversion_plans = rec_result.get('diversion_plans', [])

    if not diversion_plans:
        st.markdown(
            '<p style="font-family: Georgia, serif; color: #888; font-style: italic;">'
            'No diversion plans recommended. All corridors at low severity levels.</p>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<p style="font-family: Courier New, Courier, monospace; font-size: 0.72rem; color: #444;">'
            f'{len(diversion_plans)} diversion plans active. '
            f'Safe diversion rate: 10-25% of traffic volume per research guidelines.</p>',
            unsafe_allow_html=True
        )

        for plan in diversion_plans[:8]:
            st.markdown(
                f'<div class="plan-card">'
                f'<h4>{plan["corridor"]}</h4>'
                f'<p class="meta">'
                f'Diversion: <strong>{plan["diversion_rate"]}%</strong> of traffic | '
                f'Severity: {plan["severity"]:.2f} | '
                f'Barricades: {plan["barricade_plan"]["total_barricades"]}'
                f'</p>',
                unsafe_allow_html=True
            )
            if plan['alternate_routes']:
                st.markdown(
                    '<p class="meta" style="margin-top: 0.3rem;"><strong>Alternate Routes:</strong></p>',
                    unsafe_allow_html=True
                )
                for alt in plan['alternate_routes'][:4]:
                    st.markdown(
                        f'<p class="meta" style="margin-left: 1rem; margin-bottom: 0.15rem;">'
                        f'{alt["route"]} -- divert {alt["recommended_diversion_pct"]}% '
                        f'(residual capacity: {alt["residual_capacity"]:.0%})</p>',
                        unsafe_allow_html=True
                    )
            st.markdown('</div>', unsafe_allow_html=True)

    if diversion_plans:
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        plan_data = pd.DataFrame([{
            'Corridor': p['corridor'],
            'Severity': p['severity'],
            'Diversion Rate': p['diversion_rate'],
            'Alternate Routes': len(p['alternate_routes']),
            'Barricades': p['barricade_plan']['total_barricades']
        } for p in diversion_plans])

        fig_div = px.scatter(
            plan_data, x='Severity', y='Diversion Rate',
            size='Barricades', color='Alternate Routes',
            color_continuous_scale=['#ccc', '#666', '#1a1a1a'],
            hover_data=['Corridor'],
            height=350,
        )
        fig_div.update_layout(
            title={'text': 'Diversion Rate vs Corridor Severity', 'font': {'family': FONT_SERIF}},
            xaxis={'tickfont': {'family': FONT_MONO}, 'title': None},
            yaxis={'tickfont': {'family': FONT_MONO}, 'title': None},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'family': FONT_SERIF, 'color': '#1a1a1a'},
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_div, use_container_width=True)

# --------------- TAB 4: Analytics ---------------
with tabs[3]:
    anal_tabs = st.tabs(['Events by Cause', 'Hourly Distribution', 'Corridor Risk', 'Corridor Map'])

    with anal_tabs[0]:
        cause_counts = df['event_cause'].value_counts().reset_index()
        cause_counts.columns = ['Cause', 'Count']
        fig3 = px.bar(cause_counts, x='Cause', y='Count',
                      color='Count', color_continuous_scale=['#ddd', '#888', '#1a1a1a'])
        fig3.update_layout(
            title={'text': 'Historical Events by Cause', 'font': {'family': FONT_SERIF}},
            xaxis_tickangle=-45,
            xaxis={'tickfont': {'family': FONT_MONO, 'size': 10}},
            yaxis={'tickfont': {'family': FONT_MONO}},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#1a1a1a'},
            height=400
        )
        st.plotly_chart(fig3, use_container_width=True)

    with anal_tabs[1]:
        hourly = df.groupby('hour').size().reset_index(name='count')
        fig4 = px.bar(hourly, x='hour', y='count',
                      color='count', color_continuous_scale=['#ddd', '#888', '#1a1a1a'])
        fig4.update_layout(
            title={'text': 'Events by Hour of Day', 'font': {'family': FONT_SERIF}},
            xaxis=dict(tickmode='linear', tick0=0, dtick=2,
                       tickfont={'family': FONT_MONO}),
            yaxis={'tickfont': {'family': FONT_MONO}},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#1a1a1a'},
            height=400
        )
        st.plotly_chart(fig4, use_container_width=True)

    with anal_tabs[2]:
        corridor_risk = df.groupby('corridor').agg(
            events=('id', 'count'),
            high_priority=('target_high_priority', 'mean'),
            closure_rate=('target_road_closure', 'mean')
        ).reset_index()
        corridor_risk['risk_score'] = (
            corridor_risk['high_priority'] * 0.5 +
            corridor_risk['closure_rate'] * 0.3 +
            corridor_risk['events'] / corridor_risk['events'].max() * 0.2
        )
        corridor_risk = corridor_risk.sort_values('risk_score', ascending=False).head(15)

        fig5 = px.bar(corridor_risk, x='risk_score', y='corridor',
                      color='events', color_continuous_scale=['#eee', '#888', '#1a1a1a'],
                      orientation='h',
                      title='Corridor Risk Score (Composite)')
        fig5.update_layout(
            yaxis={'categoryorder': 'total ascending',
                   'tickfont': {'family': FONT_MONO}},
            xaxis={'tickfont': {'family': FONT_MONO}},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#1a1a1a', 'family': FONT_SERIF},
            height=500
        )
        st.plotly_chart(fig5, use_container_width=True)

    with anal_tabs[3]:
        corridor_gps = df[df['corridor'] != 'Non-corridor'].groupby('corridor').agg(
            lat=('latitude', 'mean'),
            lng=('longitude', 'mean'),
            events=('id', 'count'),
            priority=('target_high_priority', 'mean')
        ).reset_index()

        fig6 = px.scatter_mapbox(
            corridor_gps, lat='lat', lon='lng',
            size='events', color='priority',
            color_continuous_scale=['#ddd', '#888', '#1a1a1a'],
            hover_name='corridor',
            zoom=10, height=500,
            mapbox_style='carto-positron'
        )
        fig6.update_layout(
            title={'text': 'Corridor Geographic Distribution', 'font': {'family': FONT_SERIF}},
            margin=dict(l=0, r=0, t=30, b=0),
            font={'color': '#1a1a1a'}
        )
        st.plotly_chart(fig6, use_container_width=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
st.markdown(
    '<p style="font-family: Courier New, Courier, monospace; font-size: 0.65rem; '
    'letter-spacing: 0.05em; color: #999; text-align: center;">'
    'Flipkart GRIDLOCK 2.0 - PS2: Event-Driven Congestion | '
    'XGBoost + Quantile Regression + Greedy Allocation + Geographic Diversion</p>',
    unsafe_allow_html=True
)
