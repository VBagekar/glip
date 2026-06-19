"""Offline-safe map rendering.

Plotly's `scatter_mapbox` / `carto-positron` styles fetch raster tiles over the
network — a silent demo-killer if finale Wi-Fi is flaky. These builders use plain
cartesian scatter (lon=x, lat=y) with an equal-ish aspect ratio, so the map renders
identically with no internet. Good enough to place Bengaluru corridors, police
stations, and diversion arrows in their real relative positions.
"""
import numpy as np
import plotly.graph_objects as go

FONT_SERIF = 'Georgia, Times New Roman, Times, serif'
FONT_MONO = 'Courier New, Courier, monospace'
_GREYS = ['#e3ddcf', '#b8a98a', '#6b6354', '#1a1a1a']


def _base_layout(fig, title, height=520):
    fig.update_layout(
        title={'text': title, 'font': {'family': FONT_SERIF}},
        height=height,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='#f3efe6',
        font={'family': FONT_SERIF, 'color': '#1a1a1a'},
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=True,
        legend=dict(font={'family': FONT_MONO, 'size': 10}, bgcolor='rgba(255,255,255,0.6)'),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, visible=False)
    # Equal aspect so the city isn't distorted (1 deg lat ~ 1 deg lon at this scale).
    fig.update_yaxes(showgrid=False, zeroline=False, visible=False,
                     scaleanchor='x', scaleratio=1.0)
    return fig


def corridor_points_fig(points, color_col, size_col, title, color_label):
    """Scatter of corridor centroids coloured by a metric, sized by activity.

    `points` columns: corridor, lat, lng, <color_col>, <size_col>.
    """
    sizes = points[size_col].astype(float)
    size_px = 12 + 30 * (sizes - sizes.min()) / (sizes.max() - sizes.min() + 1e-9)
    fig = go.Figure(go.Scatter(
        x=points['lng'], y=points['lat'],
        mode='markers+text',
        marker=dict(
            size=size_px, color=points[color_col],
            colorscale=_GREYS, showscale=True,
            colorbar=dict(title=dict(text=color_label, font={'family': FONT_MONO, 'size': 10}),
                          tickfont={'family': FONT_MONO, 'size': 9}),
            line=dict(width=1, color='#fff'), opacity=0.9,
        ),
        text=points['corridor'], textposition='top center',
        textfont={'family': FONT_MONO, 'size': 8, 'color': '#444'},
        hovertemplate='<b>%{text}</b><br>' + color_label + ': %{marker.color:.2f}<extra></extra>',
        showlegend=False,
    ))
    return _base_layout(fig, title)


def deployment_map_fig(corridors, stations, arrows, title='Deployment Map'):
    """Officer/barricade deployment overlay.

    corridors: df[corridor, lat, lng, officers, barricades, severity]
    stations:  df[police_station, lat, lng, deployed]   (deployed officers)
    arrows:    list of (from_lat, from_lng, to_lat, to_lng, pct) diversion routes
    """
    fig = go.Figure()

    # Diversion arrows (drawn first, underneath markers)
    for (la, lo, lb, ob, pct) in arrows:
        fig.add_trace(go.Scatter(
            x=[lo, ob], y=[la, lb], mode='lines',
            line=dict(color='#d4a017', width=1.5, dash='dot'),
            hoverinfo='skip', showlegend=False,
        ))
    if arrows:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='lines',
            line=dict(color='#d4a017', width=1.5, dash='dot'),
            name='Diversion route',
        ))

    # Police stations
    if stations is not None and len(stations):
        fig.add_trace(go.Scatter(
            x=stations['lng'], y=stations['lat'], mode='markers',
            marker=dict(size=10, color='#3a6ea5', symbol='square',
                        line=dict(width=1, color='#fff')),
            text=stations['police_station'],
            customdata=stations['deployed'],
            hovertemplate='<b>%{text}</b><br>Officers sent: %{customdata}<extra></extra>',
            name='Police station',
        ))

    # Corridors sized by officers, coloured by severity
    off = corridors['officers'].astype(float)
    size_px = 14 + 26 * (off - off.min()) / (off.max() - off.min() + 1e-9)
    fig.add_trace(go.Scatter(
        x=corridors['lng'], y=corridors['lat'], mode='markers+text',
        marker=dict(size=size_px, color=corridors['severity'], colorscale=_GREYS,
                    showscale=True,
                    colorbar=dict(title=dict(text='Severity', font={'family': FONT_MONO, 'size': 10}),
                                  tickfont={'family': FONT_MONO, 'size': 9}, x=1.02),
                    line=dict(width=1.5, color='#fff'), opacity=0.92),
        text=corridors['corridor'], textposition='top center',
        textfont={'family': FONT_MONO, 'size': 8, 'color': '#333'},
        customdata=np.stack([corridors['officers'], corridors['barricades']], axis=-1),
        hovertemplate='<b>%{text}</b><br>Officers: %{customdata[0]}<br>'
                      'Barricades: %{customdata[1]}<extra></extra>',
        name='Corridor (sized by officers)',
    ))
    return _base_layout(fig, title)
