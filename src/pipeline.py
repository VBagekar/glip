import numpy as np
import pandas as pd
import os, sys, json, joblib
from datetime import datetime

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.data_loader import load_data, clean_data
from src.features import engineer_features
from src.embeddings import TextEmbedder
from src.train import ImpactPredictor
from src.optimizer import ResourceOptimizer
from src.diversion import DiversionPlanner

class EventImpactPipeline:
    def __init__(self, use_embeddings=False):
        self.use_embeddings = use_embeddings
        self.predictor = ImpactPredictor()
        self.optimizer = ResourceOptimizer()
        self.diversion = DiversionPlanner()
        self.embedder = TextEmbedder() if use_embeddings else None
        self.encoders = None
        self.feature_info = None
        self.fitted = False
        
    def fit(self, df=None):
        if df is None:
            df = load_data()
        df = clean_data(df)
        print(f'Data ready: {df.shape}')
        
        fe = engineer_features(df, fit_encoders=True)
        self.encoders = fe['encoders']
        self.feature_info = fe['feature_names']
        self.predictor.feature_names = fe['feature_names']
        
        X = fe['X']
        y = fe['y']
        has_res = fe['has_resolution']
        
        if self.use_embeddings and self.embedder:
            print('\n--- Generating Text Embeddings ---')
            self.embedder.load_model()
            emb = self.embedder.add_embeddings_to_features(df)
            X = pd.concat([X, emb], axis=1)
            self.predictor.feature_names = list(X.columns)
        
        # Cross-validation evaluation
        X_dict = {
            'priority': X,
            'closure': X,
            'resolution': X.loc[has_res]
        }
        y_dict = {
            'priority': y['high_priority'],
            'closure': y['road_closure'],
            'resolution': y['log_resolution'].loc[has_res]
        }
        
        print('\n=== Cross-Validation Evaluation ===')
        results = self.predictor.evaluate_cv(X_dict, y_dict)
        
        # Train final models on full data
        print('\n=== Training Final Models ===')
        self.predictor.train_priority_classifier(X, y['high_priority'])
        self.predictor.train_closure_classifier(X, y['road_closure'])
        self.predictor.train_resolution_regressor(X.loc[has_res], y['log_resolution'].loc[has_res])
        
        # Uncertainty estimation via quantile regression
        self.predictor.train_uncertainty_models(X.loc[has_res], y['log_resolution'].loc[has_res])
        
        # Build diversion planner adjacency
        print('\n--- Building Diversion Planner ---')
        self.diversion.build_adjacency(df)
        
        # Build resource optimizer
        print('\n--- Building Resource Optimizer ---')
        self.optimizer.build_supply_model(df)
        
        preds = self.predictor.predict(X)
        df_with_preds = df.copy()
        for col, values in preds.items():
            df_with_preds[col] = values
        severity_by_corridor = df_with_preds.groupby('corridor')['priority_prob'].mean().to_dict()
        self.optimizer.build_demand_model(df, severity_scores=severity_by_corridor)
        
        self.fitted = True
        print('\n=== Pipeline Fit Complete ===')
        return results
    
    def _features_for(self, event_data):
        """Build the model-ready feature matrix for one or more events."""
        if isinstance(event_data, dict):
            event_data = pd.DataFrame([event_data])
        event_data = clean_data(event_data)
        fe = engineer_features(event_data, fit_encoders=False, encoders=self.encoders)
        X = fe['X']
        if self.use_embeddings and self.embedder and self.embedder.model:
            emb = self.embedder.add_embeddings_to_features(event_data)
            X = pd.concat([X, emb], axis=1)
        for col in self.predictor.feature_names:
            if col not in X.columns:
                X[col] = 0
        return X[self.predictor.feature_names]

    def explain_event(self, event_data, task='closure', top_k=6):
        """Top signed feature attributions for a single event's forecast."""
        if not self.fitted:
            raise ValueError('Not fitted yet')
        return self.predictor.contributions(self._features_for(event_data), task=task, top_k=top_k)

    def predict_event(self, event_data):
        if not self.fitted:
            raise ValueError('Not fitted yet')

        if isinstance(event_data, dict):
            event_data = pd.DataFrame([event_data])

        X = self._features_for(event_data)
        preds = self.predictor.predict(X)
        
        result = {
            'event_id': str(event_data.get('id', ['UNKNOWN']).iloc[0]),
            'corridor': str(event_data.get('corridor', ['Unknown']).iloc[0]),
            'event_cause': str(event_data.get('event_cause', ['Unknown']).iloc[0]),
            'predicted_severity': 'HIGH' if preds.get('priority_class', [0])[0] == 1 else 'LOW',
            'severity_probability': float(preds.get('priority_prob', [0.5])[0]),
            'road_closure_probability': float(preds.get('closure_prob', [0])[0]),
            'road_closure_predicted': bool(preds.get('closure_class', [0])[0] == 1),
            'predicted_resolution_minutes': round(float(preds.get('resolution_minutes', [0])[0]), 1) if 'resolution_minutes' in preds else None
        }
        # Add uncertainty intervals if available
        if 'resolution_min_lower' in preds:
            result['resolution_min_lower'] = round(float(preds['resolution_min_lower'][0]), 1)
            result['resolution_min_upper'] = round(float(preds['resolution_min_upper'][0]), 1)
        return result
    
    def recommend_resources(self, df=None):
        if not self.fitted:
            raise ValueError('Not fitted yet')
        
        if df is None:
            df = load_data()
            df = clean_data(df)
        
        fe = engineer_features(df, fit_encoders=False, encoders=self.encoders)
        X = fe['X']
        
        if self.use_embeddings and self.embedder and self.embedder.model:
            emb = self.embedder.add_embeddings_to_features(df)
            X = pd.concat([X, emb], axis=1)
        
        for col in self.predictor.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.predictor.feature_names]
        
        preds = self.predictor.predict(X)
        df_with_preds = df.copy()
        for col, values in preds.items():
            df_with_preds[col] = values
        
        severity = df_with_preds.groupby('corridor')['priority_prob'].mean().to_dict()
        self.optimizer.build_supply_model(df_with_preds)
        self.optimizer.build_demand_model(df_with_preds, severity_scores=severity)
        solution = self.optimizer.solve()
        recommendations = self.optimizer.get_recommendations(solution)
        
        # Generate diversion plans for high-severity corridors
        diversion_plans = []
        for corr, sev in sorted(severity.items(), key=lambda x: -x[1]):
            corr_data = df_with_preds[df_with_preds['corridor'] == corr]
            closure_prob = corr_data['closure_prob'].mean() if 'closure_prob' in corr_data else 0
            event_count = len(corr_data)
            plan = self.diversion.plan_diversion(
                corridor=corr,
                severity=sev,
                closure_prob=float(closure_prob),
                event_count=event_count
            )
            if plan and plan['diversion_recommended']:
                diversion_plans.append(plan)
        
        return {
            'solution': solution,
            'recommendations': recommendations,
            'summary': self.optimizer.format_summary(recommendations),
            'diversion_plans': diversion_plans,
            'diversion_summary': self.diversion.format_diversion_summary(diversion_plans)
        }
    
    def save(self, path='models/'):
        os.makedirs(path, exist_ok=True)
        self.predictor.save(path)
        joblib.dump(self.encoders, os.path.join(path, 'encoders.pkl'))
        with open(os.path.join(path, 'feature_info.json'), 'w') as f:
            json.dump(self.feature_info, f)
        if self.embedder:
            self.embedder.save(os.path.join(path, 'text_embedder.pkl'))
        if hasattr(self, 'diversion') and self.diversion.fitted:
            adj_path = os.path.join(path, 'diversion_adjacency.json')
            adj_data = {
                'corridor_adjacency': {
                    k: v for k, v in self.diversion.corridor_adjacency.items()
                },
                'corridor_centroids': self.diversion.corridor_centroids,
                'corridor_list': self.diversion.corridor_list,
            }
            with open(adj_path, 'w') as f:
                json.dump(adj_data, f, indent=2)
        print(f'Pipeline saved to {path}')
    
    def load(self, path='models/'):
        self.predictor.load(path)
        enc_path = os.path.join(path, 'encoders.pkl')
        if os.path.exists(enc_path):
            self.encoders = joblib.load(enc_path)
        feat_path = os.path.join(path, 'feature_info.json')
        if os.path.exists(feat_path):
            with open(feat_path) as f:
                self.feature_info = json.load(f)
            self.predictor.feature_names = self.feature_info
        if self.embedder:
            self.embedder.load(os.path.join(path, 'text_embedder.pkl'))
        adj_path = os.path.join(path, 'diversion_adjacency.json')
        if os.path.exists(adj_path):
            with open(adj_path) as f:
                adj_data = json.load(f)
            self.diversion.corridor_adjacency = adj_data.get('corridor_adjacency', {})
            self.diversion.corridor_centroids = adj_data.get('corridor_centroids', {})
            self.diversion.corridor_list = adj_data.get('corridor_list', [])
            self.diversion.fitted = True
        self.fitted = True
        print(f'Pipeline loaded from {path}')
        return self

if __name__ == '__main__':
    pipe = EventImpactPipeline(use_embeddings=False)
    results = pipe.fit()
    
    print('\n' + '='*60)
    print('RESOURCE RECOMMENDATIONS')
    print('='*60)
    rec_result = pipe.recommend_resources()
    print(rec_result['summary'])
    
    if rec_result['diversion_plans']:
        print('\n' + rec_result['diversion_summary'])
    
    pipe.save()
    
    # Test single prediction
    print('\n' + '='*60)
    print('SAMPLE PREDICTION: IPL Match Event')
    print('='*60)
    sample = pd.DataFrame([{
        'id': 'IPL_MATCH_001',
        'event_type': 'planned',
        'event_cause': 'public_event',
        'corridor': 'CBD 2',
        'latitude': 12.9788,
        'longitude': 77.5995,
        'endlatitude': 0,
        'endlongitude': 0,
        'address': 'M Chinnaswamy Stadium',
        'end_address': '',
        'police_station': 'Cubbon Park',
        'zone': 'Central Zone 2',
        'junction': 'QueensStatueCircle',
        'veh_type': 'others',
        'veh_no': '',
        'description': 'IPL Match at M Chinnaswamy Stadium, heavy crowd expected',
        'created_date': '2024-06-16 14:00:00+00',
        'start_datetime': '2024-06-16 14:00:00+00',
        'end_datetime': '',
        'modified_datetime': '2024-06-16 14:00:00+00',
        'requires_road_closure': 'TRUE',
        'priority': 'High',
        'status': 'active',
        'authenticated': 'yes',
        'corridor': 'CBD 2',
        'event_cause': 'public_event',
        'cargo_material': '',
        'reason_breakdown': '',
        'age_of_truck': '',
        'route_path': '',
        'client_id': '1',
        'created_by_id': 'FKUSR00000',
        'last_modified_by_id': 'FKUSR00001',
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
    sample_clean = clean_data(sample)
    pred = pipe.predict_event(sample_clean)
    for k, v in pred.items():
        print(f'  {k}: {v}')
