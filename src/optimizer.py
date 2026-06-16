import numpy as np
import pandas as pd
import heapq

class ResourceOptimizer:
    def __init__(self):
        self.police_stations = []
        self.corridors = []
        self.station_capacity = {}
        self.corridor_demand = {}
        self.corridor_severity = {}
    
    def build_supply_model(self, df):
        police_counts = df['police_station'].value_counts()
        self.police_stations = police_counts.index.tolist()
        for ps in self.police_stations:
            station_events = df[df['police_station'] == ps]
            high_priority_ratio = station_events['target_high_priority'].mean()
            base = max(1, int(len(station_events) * 0.05))
            bonus = int(base * high_priority_ratio)
            self.station_capacity[ps] = min(base + bonus, 15)
        return self
    
    def build_demand_model(self, df, severity_scores=None):
        self.corridors = df['corridor'].unique().tolist()
        self.corridor_severity = severity_scores or {}
        
        for corr in self.corridors:
            corr_events = df[df['corridor'] == corr]
            event_count = len(corr_events)
            closure_ratio = corr_events['target_road_closure'].mean()
            severity = severity_scores.get(corr, 0.5) if severity_scores else 0.5
            
            # Demand scales with event count, severity, and closure requirement
            base = max(1, int(event_count / 80))
            demand = int(base * severity * (1 + closure_ratio * 2))
            demand = min(max(demand, 1), 20)
            self.corridor_demand[corr] = demand
        
        return self
    
    def greedy_allocate(self):
        if not self.police_stations or not self.corridors:
            return {'status': 'No data', 'allocations': {}, 'unmet_demand': {}}
        
        available = {ps: self.station_capacity.get(ps, 0) for ps in self.police_stations}
        required = {corr: self.corridor_demand.get(corr, 0) for corr in self.corridors}
        
        allocations = {corr: {} for corr in self.corridors}
        
        # Priority queue: corridors with highest severity first
        corridor_queue = []
        for corr in self.corridors:
            priority = -self.corridor_severity.get(corr, 0.5)
            heapq.heappush(corridor_queue, (priority, corr))
        
        while corridor_queue:
            priority, corr = heapq.heappop(corridor_queue)
            need = required[corr]
            if need <= 0:
                continue
            
            # Find nearest stations with capacity
            stations_with_capacity = [(ps, cap) for ps, cap in available.items() if cap > 0]
            if not stations_with_capacity:
                break
            
            for ps, _ in sorted(stations_with_capacity, key=lambda x: -x[1]):
                if need <= 0:
                    break
                take = min(need, available[ps], 4)
                if take > 0:
                    allocations[corr][ps] = allocations[corr].get(ps, 0) + take
                    available[ps] -= take
                    need -= take
            
            required[corr] = need
        
        # Clean up empty allocations
        final_allocations = {corr: alloc for corr, alloc in allocations.items() if alloc}
        
        # Compute unmet demand
        unmet = {corr: required[corr] for corr in self.corridors if required[corr] > 0}
        
        total_cost = 0
        for corr in self.corridors:
            need = self.corridor_demand.get(corr, 0)
            severity = self.corridor_severity.get(corr, 0)
            allocated = sum(allocations.get(corr, {}).values())
            total_cost += severity * (need - allocated)
        
        return {
            'status': 'Optimal (greedy)',
            'total_cost': total_cost,
            'allocations': final_allocations,
            'unmet_demand': unmet,
            'corridor_demand': self.corridor_demand,
            'station_utilization': {
                ps: self.station_capacity.get(ps, 0) - available.get(ps, 0)
                for ps in self.police_stations
            }
        }
    
    solve = greedy_allocate  # Use greedy as default solver
    
    def get_recommendations(self, solution):
        recs = []
        for corr, alloc in solution['allocations'].items():
            total_officers = sum(alloc.values())
            stations = list(alloc.keys())
            demand = solution['corridor_demand'].get(corr, 0)
            met_pct = min(100, total_officers / max(demand, 1) * 100)
            barricades = max(1, int(total_officers * 1.5))
            severity = self.corridor_severity.get(corr, 0.5)
            diversion = 'YES' if (severity > 0.7 and demand >= 4) else 'NO'
            
            recs.append({
                'corridor': corr,
                'officers_deployed': total_officers,
                'officers_requested': demand,
                'coverage_pct': round(met_pct, 1),
                'stations_deployed': stations,
                'barricades': barricades,
                'diversion_recommended': diversion,
                'priority': 'HIGH' if met_pct < 80 else 'MEDIUM' if met_pct < 100 else 'LOW'
            })
        
        recs.sort(key=lambda r: r['coverage_pct'])
        return recs
    
    def format_summary(self, recommendations):
        lines = ['='*80, 'RESOURCE DEPLOYMENT RECOMMENDATIONS', '='*80]
        for r in recommendations:
            lines.append(f"\nCorridor: {r['corridor']} [{r['priority']}]")
            lines.append(f"  Officers: {r['officers_deployed']} / {r['officers_requested']} needed ({r['coverage_pct']}% covered)")
            stations_str = ', '.join(r['stations_deployed'][:4])
            n_extra = len(r['stations_deployed']) - 4
            if n_extra > 0:
                stations_str += f' ... and {n_extra} more'
            lines.append(f"  Stations: {stations_str}")
            lines.append(f"  Barricades: {r['barricades']}")
            lines.append(f"  Divert Traffic: {r['diversion_recommended']}")
        return '\n'.join(lines)

if __name__ == '__main__':
    from src.data_loader import load_data, clean_data
    df = load_data()
    df = clean_data(df)
    
    opt = ResourceOptimizer()
    opt.build_supply_model(df)
    opt.build_demand_model(df)
    solution = opt.solve()
    
    recs = opt.get_recommendations(solution)
    print(opt.format_summary(recs))
    print(f"\nTotal officers allocated: {sum(r['officers_deployed'] for r in recs)}")
    print(f"Unmet corridors: {len(solution['unmet_demand'])}")
