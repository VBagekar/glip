import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

class DiversionPlanner:
    def __init__(self):
        self.corridor_centroids = {}
        self.corridor_severity = {}
        self.corridor_adjacency = {}
        self.neighbor_model = None
        self.corridor_list = []
        self.fitted = False

    def build_adjacency(self, df):
        corridor_gps = df[df['corridor'] != 'Non-corridor'].copy()
        centroids = corridor_gps.groupby('corridor').agg({
            'latitude': 'mean', 'longitude': 'mean',
            'target_high_priority': 'mean',
            'target_road_closure': 'mean'
        }).reset_index()
        centroids.columns = ['corridor', 'lat', 'lng', 'avg_priority', 'avg_closure']

        # Count events per corridor as proxy for base load
        event_counts = df[df['corridor'] != 'Non-corridor']['corridor'].value_counts()
        centroids['event_count'] = centroids['corridor'].map(event_counts).fillna(1)

        self.corridor_list = centroids['corridor'].tolist()
        coords = centroids[['lat', 'lng']].values

        # Build nearest-neighbor graph for adjacency
        n_neighbors = min(5, len(self.corridor_list))
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric='haversine', radius=0.1)
        nn.fit(np.radians(coords))
        self.neighbor_model = nn

        distances, indices = nn.kneighbors(np.radians(coords))

        self.corridor_adjacency = {}
        for i, corr in enumerate(self.corridor_list):
            neighbors = []
            for j, dist in zip(indices[i], distances[i]):
                if i != j and dist < 0.05:
                    neighbor_corr = self.corridor_list[j]
                    load = centroids.loc[j, 'event_count'] / event_counts.max()
                    base_avail = max(0.15, 1 - load * 0.6)
                    priority_penalty = centroids.loc[j, 'avg_priority'] * 0.4
                    residual = max(0.1, base_avail - priority_penalty)
                    neighbors.append({
                        'corridor': neighbor_corr,
                        'distance_km': dist * 6371,
                        'residual_capacity': round(residual, 3),
                        'base_load': round(load, 3)
                    })
            neighbors.sort(key=lambda x: -x['residual_capacity'])
            self.corridor_adjacency[corr] = neighbors

        # Store centroids for later lookup
        self.corridor_centroids = centroids.set_index('corridor').to_dict('index')
        self.fitted = True
        return self

    def plan_diversion(self, corridor, severity, closure_prob, event_count, feedback_loop=None):
        if not self.fitted or corridor not in self.corridor_adjacency:
            return None

        # Research: safe diversion rate is 10-25% of traffic
        if severity < 0.5:
            diversion_rate = 0
            recommended = False
        elif severity < 0.7:
            diversion_rate = 0.10
            recommended = True
        elif severity < 0.85:
            diversion_rate = 0.18
            recommended = True
        else:
            diversion_rate = 0.25
            recommended = True

        if closure_prob > 0.5:
            diversion_rate = min(diversion_rate * 1.3, 0.25)

        alt_routes = []
        for nb in self.corridor_adjacency.get(corridor, []):
            if nb['residual_capacity'] > 0.05:
                # Compute safe diversion volume for this alternate
                max_diversion = nb['residual_capacity']
                allocated_rate = min(diversion_rate, max_diversion)
                alt_routes.append({
                    'route': nb['corridor'],
                    'distance_km': nb['distance_km'],
                    'residual_capacity': nb['residual_capacity'],
                    'recommended_diversion_pct': round(allocated_rate * 100, 1),
                    'estimated_volume': round(allocated_rate * event_count)
                })

        alt_routes.sort(key=lambda x: -x['residual_capacity'])

        # Barricade requirements
        if not recommended:
            barricade_plan = {'total_barricades': 0, 'locations': []}
        else:
            n_barricades = max(1, int(diversion_rate * event_count * 0.15))
            barricade_plan = {
                'total_barricades': n_barricades,
                'locations': [
                    f"{corridor} Entry Point {i+1}" for i in range(min(n_barricades, 3))
                ]
            }

        plan = {
            'corridor': corridor,
            'severity': severity,
            'diversion_recommended': recommended,
            'diversion_rate': round(diversion_rate * 100, 1),
            'alternate_routes': alt_routes,
            'barricade_plan': barricade_plan
        }

        if feedback_loop:
            feedback_loop.log_diversion_plan(plan)

        return plan

    def format_diversion_summary(self, plans):
        lines = ['='*80, 'DIVERSION PLANS', '='*80]
        for plan in plans:
            if plan is None:
                continue
            lines.append(f"\nCorridor: {plan['corridor']}")
            lines.append(f"  Diversion: {'YES' if plan['diversion_recommended'] else 'NO'}")
            if plan['diversion_recommended']:
                lines.append(f"  Rate: {plan['diversion_rate']}% of traffic")
                lines.append(f"  Alternate Routes:")
                for alt in plan['alternate_routes'][:3]:
                    lines.append(f"    - {alt['route']}: divert {alt['recommended_diversion_pct']}%")
                lines.append(f"  Barricades: {plan['barricade_plan']['total_barricades']}")
            else:
                lines.append(f"  Reason: Low severity ({plan['severity']:.2f}) — no diversion needed")
        return '\n'.join(lines)
