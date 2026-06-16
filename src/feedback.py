import json, os, time
from datetime import datetime
import numpy as np

class FeedbackLogger:
    def __init__(self, log_path='models/feedback_log.json'):
        self.log_path = log_path
        self.history = []
        self.diversion_history = []
        if os.path.exists(log_path):
            try:
                with open(log_path) as f:
                    self.history = json.load(f)
            except:
                self.history = []
    
    def log_prediction(self, event_id, features_hash, predictions):
        entry = {
            'event_id': event_id,
            'timestamp': datetime.now().isoformat(),
            'feature_hash': features_hash,
            'predicted_priority': float(predictions.get('priority_prob', 0)),
            'predicted_closure': float(predictions.get('closure_prob', 0)),
            'predicted_resolution_min': float(predictions.get('resolution_minutes', 0)),
            'actual_priority': None,
            'actual_closure': None,
            'actual_resolution_min': None,
            'resolved': False
        }
        self.history.append(entry)
        return entry
    
    def record_feedback(self, event_id, actual_priority=None, actual_closure=None, actual_resolution=None):
        for entry in reversed(self.history):
            if entry['event_id'] == event_id and not entry['resolved']:
                if actual_priority is not None:
                    entry['actual_priority'] = int(actual_priority)
                if actual_closure is not None:
                    entry['actual_closure'] = int(actual_closure)
                if actual_resolution is not None:
                    entry['actual_resolution_min'] = float(actual_resolution)
                entry['resolved'] = True
                entry['resolved_at'] = datetime.now().isoformat()
                self._save()
                return entry
        return None
    
    def log_diversion_plan(self, plan):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'corridor': plan['corridor'],
            'diversion_recommended': plan['diversion_recommended'],
            'diversion_rate': plan['diversion_rate'],
            'alternate_routes': [a['route'] for a in plan.get('alternate_routes', [])],
            'barricades': plan.get('barricade_plan', {}).get('total_barricades', 0)
        }
        self.diversion_history.append(entry)
        return entry

    def get_high_error_samples(self, task='priority', threshold=0.3, max_samples=500):
        """Return misclassified/high-error resolved samples for online retraining."""
        resolved = [e for e in self.history if e['resolved']]
        errors = []
        for e in resolved:
            if task == 'priority' and e['actual_priority'] is not None:
                error = abs(e['predicted_priority'] - e['actual_priority'])
                if error > threshold:
                    errors.append(e)
            elif task == 'closure' and e['actual_closure'] is not None:
                error = abs(e['predicted_closure'] - e['actual_closure'])
                if error > threshold:
                    errors.append(e)
        errors.sort(key=lambda x: -abs(
            x.get('predicted_priority', 0) - x.get('actual_priority', 0)
            if task == 'priority' else
            x.get('predicted_closure', 0) - x.get('actual_closure', 0)
        ))
        return errors[:max_samples]

    def compute_accuracy_metrics(self, task='priority'):
        resolved = [e for e in self.history if e['resolved']]
        if not resolved:
            return {}
        
        if task == 'priority':
            preds = [e['predicted_priority'] for e in resolved if e['actual_priority'] is not None]
            actuals = [e['actual_priority'] for e in resolved if e['actual_priority'] is not None]
        elif task == 'closure':
            preds = [e['predicted_closure'] for e in resolved if e['actual_closure'] is not None]
            actuals = [e['actual_closure'] for e in resolved if e['actual_closure'] is not None]
        else:
            return {}
        
        if not preds:
            return {}
        
        pred_binary = [1 if p >= 0.5 else 0 for p in preds]
        accuracy = sum(1 for p, a in zip(pred_binary, actuals) if p == a) / len(actuals)
        return {
            'n_samples': len(preds),
            'accuracy': accuracy,
            'mean_predicted': np.mean(preds),
            'mean_actual': np.mean(actuals)
        }
    
    def _save(self):
        with open(self.log_path, 'w') as f:
            json.dump(self.history[-1000:], f, indent=2)
    
    def get_retraining_data(self, feature_store):
        """Prepare high-error samples for model update."""
        priority_errors = self.get_high_error_samples('priority', threshold=0.3)
        closure_errors = self.get_high_error_samples('closure', threshold=0.3)
        return {
            'priority': priority_errors,
            'closure': closure_errors,
            'total_errors': len(priority_errors) + len(closure_errors)
        }

class IncrementalLearner:
    def __init__(self, pipeline, feedback_logger, retrain_interval=500):
        self.pipeline = pipeline
        self.logger = feedback_logger
        self.retrain_interval = retrain_interval
        self.predictions_since_last_update = 0
        self.update_history = []

    def should_retrain(self):
        return self.predictions_since_last_update >= self.retrain_interval

    def update_priority_model(self, X_train, y_train):
        if 'priority' not in self.pipeline.predictor.models:
            return False
        old_model = self.pipeline.predictor.models['priority']
        errors = self.logger.get_high_error_samples('priority', threshold=0.3, max_samples=500)
        if len(errors) < 10:
            return False
        # Extract feature hashes for error samples
        error_hashes = set(e['feature_hash'] for e in errors)
        if len(error_hashes) < 5:
            return False
        print(f'  Retraining priority model on {len(errors)} high-error samples')
        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        params = old_model.get_params()
        params['scale_pos_weight'] = scale_pos_weight
        from xgboost import XGBClassifier
        new_model = XGBClassifier(**params)
        new_model.fit(X_train, y_train, xgb_model=old_model)
        self.pipeline.predictor.models['priority'] = new_model
        self.update_history.append({
            'timestamp': datetime.now().isoformat(),
            'model': 'priority',
            'error_samples': len(errors)
        })
        return True

    def update_closure_model(self, X_train, y_train):
        if 'closure' not in self.pipeline.predictor.models:
            return False
        old_model = self.pipeline.predictor.models['closure']
        errors = self.logger.get_high_error_samples('closure', threshold=0.3, max_samples=500)
        if len(errors) < 10:
            return False
        error_hashes = set(e['feature_hash'] for e in errors)
        if len(error_hashes) < 5:
            return False
        print(f'  Retraining closure model on {len(errors)} high-error samples')
        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        params = old_model.get_params()
        params['scale_pos_weight'] = scale_pos_weight
        from xgboost import XGBClassifier
        new_model = XGBClassifier(**params)
        new_model.fit(X_train, y_train, xgb_model=old_model)
        self.pipeline.predictor.models['closure'] = new_model
        self.update_history.append({
            'timestamp': datetime.now().isoformat(),
            'model': 'closure',
            'error_samples': len(errors)
        })
        return True

    def record_prediction(self):
        self.predictions_since_last_update += 1

class SimulatedOnlineEvaluator:
    def __init__(self, pipeline, df):
        self.pipeline = pipeline
        self.df = df
        self.logger = FeedbackLogger()
        self.learner = IncrementalLearner(pipeline, self.logger, retrain_interval=500)
    
    def simulate_deployment(self, n_days_split=0.7, enable_online_learning=True):
        n = len(self.df)
        split_idx = int(n * n_days_split)
        
        print(f'Simulating deployment: {split_idx} train, {n - split_idx} test')
        
        train_df = self.df.iloc[:split_idx].copy()
        test_df = self.df.iloc[split_idx:].copy()
        
        self.pipeline.fit(train_df)
        
        if enable_online_learning:
            fe_train = __import__('src.features', fromlist=['']).engineer_features(
                train_df, fit_encoders=False, encoders=self.pipeline.encoders
            )
            X_train = fe_train['X']
            y_train = fe_train['y']
            for col in self.pipeline.predictor.feature_names:
                if col not in X_train.columns:
                    X_train[col] = 0
            X_train = X_train[self.pipeline.predictor.feature_names]
        
        results = []
        for idx, row in test_df.iterrows():
            pred = self.pipeline.predict_event(row.to_dict())
            
            actual_priority = row['target_high_priority']
            actual_closure = row['target_road_closure']
            
            self.logger.log_prediction(
                event_id=row['id'],
                features_hash=str(hash(str(row[['event_cause', 'corridor', 'hour']].values))),
                predictions=pred
            )
            self.logger.record_feedback(
                event_id=row['id'],
                actual_priority=actual_priority,
                actual_closure=actual_closure,
                actual_resolution=row.get('resolution_minutes', None)
            )
            
            if enable_online_learning:
                self.learner.record_prediction()
                if self.learner.should_retrain():
                    print(f'\n--- Online Update at event {idx} ---')
                    self.learner.update_priority_model(X_train, y_train['high_priority'])
                    self.learner.update_closure_model(X_train, y_train['road_closure'])
                    self.learner.predictions_since_last_update = 0
                    print(f'  Total updates: {len(self.learner.update_history)}')
            
            results.append({
                'priority_correct': (pred['predicted_severity'] == 'HIGH') == bool(actual_priority),
                'closure_correct': pred['road_closure_predicted'] == bool(actual_closure),
            })
        
        priority_acc = sum(r['priority_correct'] for r in results) / len(results)
        closure_acc = sum(r['closure_correct'] for r in results) / len(results)
        
        print(f'\n=== Simulated Deployment Results ===')
        print(f'Events processed: {len(results)}')
        print(f'Priority accuracy: {priority_acc:.4f}')
        print(f'Closure accuracy: {closure_acc:.4f}')
        print(f'Online model updates: {len(self.learner.update_history)}')
        print(f'Log entries: {len(self.logger.history)}')
        
        return {
            'priority_accuracy': priority_acc,
            'closure_accuracy': closure_acc,
            'online_updates': len(self.learner.update_history),
            'metrics': self.logger.compute_accuracy_metrics()
        }

if __name__ == '__main__':
    from src.data_loader import load_data, clean_data
    from src.pipeline import EventImpactPipeline
    
    print('=== Post-Event Learning Simulation ===')
    df = load_data()
    df = clean_data(df)
    df = df.sort_values('created_date')
    
    pipe = EventImpactPipeline(use_embeddings=False)
    pipe.load('models/')
    
    eval = SimulatedOnlineEvaluator(pipe, df)
    metrics = eval.simulate_deployment(n_days_split=0.7)
    print(f'Final metrics: {metrics}')
