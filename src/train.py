import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, mean_absolute_error, r2_score, confusion_matrix,
                             classification_report)
from sklearn.calibration import CalibratedClassifierCV
import os, json, joblib

class ImpactPredictor:
    def __init__(self):
        self.models = {}
        self.feature_names = None
        
    def train_priority_classifier(self, X, y):
        print('=== Priority Classifier ===')
        scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
        print(f'  Class balance: 0={y.sum()}, 1={len(y)-y.sum()}, scale_pos_weight={scale_pos_weight:.2f}')
        params = {
            'max_depth': 4, 'learning_rate': 0.1, 'n_estimators': 300,
            'subsample': 0.8, 'colsample_bytree': 0.8,
            'min_child_weight': 3, 'gamma': 0.1,
            'eval_metric': 'logloss', 'random_state': 42, 'verbosity': 0,
            'scale_pos_weight': scale_pos_weight
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X, y)
        self.models['priority'] = model
        print(f'  Train AUC: {roc_auc_score(y, model.predict_proba(X)[:,1]):.4f}')
        return self
    
    def train_closure_classifier(self, X, y):
        print('=== Road Closure Classifier ===')
        scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
        print(f'  Class balance: 0={y.sum()}, 1={len(y)-y.sum()}, scale_pos_weight={scale_pos_weight:.2f}')
        params = {
            'max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 400,
            'subsample': 0.7, 'colsample_bytree': 0.7,
            'min_child_weight': 2, 'gamma': 0.2,
            'reg_alpha': 0.5, 'reg_lambda': 1.5,
            'eval_metric': 'auc', 'random_state': 42, 'verbosity': 0,
            'scale_pos_weight': scale_pos_weight
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X, y)
        self.models['closure'] = model
        print(f'  Train AUC: {roc_auc_score(y, model.predict_proba(X)[:,1]):.4f}')
        return self
    
    def train_resolution_regressor(self, X, y):
        print('=== Resolution Time Regressor ===')
        print(f'  N={len(y)}, mean={y.mean():.2f} log-min, std={y.std():.2f}')
        params = {
            'max_depth': 5, 'learning_rate': 0.08, 'n_estimators': 400,
            'subsample': 0.8, 'colsample_bytree': 0.7,
            'min_child_weight': 3, 'gamma': 0.1,
            'reg_alpha': 0.1, 'reg_lambda': 1.0,
            'eval_metric': 'mae', 'random_state': 42, 'verbosity': 0
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X, y)
        self.models['resolution'] = model
        return self

    def train_uncertainty_models(self, X, y_resolution):
        """Train quantile regression models for prediction intervals."""
        print('\n=== Uncertainty Estimation (Quantile Regression) ===')
        print(f'  N={len(y_resolution)}, mean={y_resolution.mean():.2f}')
        self.uncertainty_models = {}
        for q, label in [(0.1, 'lower'), (0.5, 'median'), (0.9, 'upper')]:
            params = {
                'max_depth': 4, 'learning_rate': 0.08, 'n_estimators': 300,
                'subsample': 0.8, 'colsample_bytree': 0.7,
                'min_child_weight': 3, 'gamma': 0.1,
                'reg_alpha': 0.1, 'reg_lambda': 1.0,
                'objective': 'reg:quantileerror', 'quantile_alpha': q,
                'eval_metric': 'mae', 'random_state': 42, 'verbosity': 0
            }
            model = xgb.XGBRegressor(**params)
            model.fit(X, y_resolution)
            self.models[f'resolution_q{q}'] = model
            self.uncertainty_models[label] = model
            print(f'  q={q} ({label}) trained')
        self.models['resolution_median'] = self.uncertainty_models['median']
        return self
    
    def evaluate_cv(self, X_dict, y_dict, n_folds=5):
        results = {}
        
        for task_name, X in X_dict.items():
            y = y_dict[task_name]
            print(f'\n=== {task_name} CV ({n_folds}-fold) ===')
            
            if task_name == 'resolution':
                skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
                # Create bins for stratification
                y_bins = pd.qcut(y, q=5, labels=False, duplicates='drop')
                scores = []
                for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_bins)):
                    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    model = xgb.XGBRegressor(
                        max_depth=5, learning_rate=0.08, n_estimators=400,
                        subsample=0.8, colsample_bytree=0.7,
                        min_child_weight=3, gamma=0.1,
                        reg_alpha=0.1, reg_lambda=1.0,
                        eval_metric='mae', random_state=42+fold, verbosity=0
                    )
                    model.fit(X_tr, y_tr)
                    y_pred = model.predict(X_val)
                    mae = mean_absolute_error(y_val, y_pred)
                    r2 = r2_score(y_val, y_pred)
                    scores.append({'mae': mae, 'r2': r2})
                
                results[task_name] = {
                    'mae': np.mean([s['mae'] for s in scores]),
                    'mae_std': np.std([s['mae'] for s in scores]),
                    'r2': np.mean([s['r2'] for s in scores]),
                    'r2_std': np.std([s['r2'] for s in scores]),
                    'fold_scores': scores
                }
                print(f"  MAE: {results[task_name]['mae']:.4f} ± {results[task_name]['mae_std']:.4f}")
                print(f"  R²:  {results[task_name]['r2']:.4f} ± {results[task_name]['r2_std']:.4f}")
            else:
                scoring = 'roc_auc'
                skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
                fold_scores = []
                fold_reports = []
                
                for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    pos = y_tr.sum()
                    neg = len(y_tr) - pos
                    scale = neg / max(pos, 1)
                    
                    params = {
                        'max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 400,
                        'subsample': 0.8, 'colsample_bytree': 0.7,
                        'min_child_weight': 2, 'gamma': 0.2,
                        'reg_alpha': 0.5, 'reg_lambda': 1.5,
                        'eval_metric': 'auc', 'random_state': 42+fold, 'verbosity': 0,
                        'scale_pos_weight': scale
                    }
                    
                    if task_name == 'priority':
                        params['max_depth'] = 4
                        params['n_estimators'] = 300
                    
                    model = xgb.XGBClassifier(**params)
                    model.fit(X_tr, y_tr)
                    
                    y_pred = model.predict(X_val)
                    y_prob = model.predict_proba(X_val)[:, 1]
                    
                    fold_scores.append({
                        'auc': roc_auc_score(y_val, y_prob),
                        'accuracy': accuracy_score(y_val, y_pred),
                        'precision': precision_score(y_val, y_pred, zero_division=0),
                        'recall': recall_score(y_val, y_pred, zero_division=0),
                        'f1': f1_score(y_val, y_pred, zero_division=0)
                    })
                
                results[task_name] = {
                    'auc': np.mean([s['auc'] for s in fold_scores]),
                    'auc_std': np.std([s['auc'] for s in fold_scores]),
                    'accuracy': np.mean([s['accuracy'] for s in fold_scores]),
                    'precision': np.mean([s['precision'] for s in fold_scores]),
                    'recall': np.mean([s['recall'] for s in fold_scores]),
                    'f1': np.mean([s['f1'] for s in fold_scores]),
                    'fold_scores': fold_scores
                }
                
                print(f"  AUC:      {results[task_name]['auc']:.4f} ± {results[task_name]['auc_std']:.4f}")
                print(f"  Accuracy: {results[task_name]['accuracy']:.4f}")
                print(f"  F1:       {results[task_name]['f1']:.4f}")
        
        self.results = results
        return results
    
    def predict(self, X):
        preds = {}
        for task in ['priority', 'closure']:
            if task in self.models:
                preds[f'{task}_prob'] = self.models[task].predict_proba(X)[:, 1]
                preds[f'{task}_class'] = self.models[task].predict(X)
        if 'resolution' in self.models:
            preds['log_resolution'] = self.models['resolution'].predict(X)
            preds['resolution_minutes'] = np.expm1(preds['log_resolution'])
        # Uncertainty intervals via quantile models
        if 'resolution_q0.1' in self.models:
            preds['log_resolution_lower'] = self.models['resolution_q0.1'].predict(X)
            preds['log_resolution_upper'] = self.models['resolution_q0.9'].predict(X)
            preds['resolution_min_lower'] = np.expm1(preds['log_resolution_lower'])
            preds['resolution_min_upper'] = np.expm1(preds['log_resolution_upper'])
            preds['uncertainty_width'] = preds['resolution_min_upper'] - preds['resolution_min_lower']
        return preds
    
    def contributions(self, X, task='closure', top_k=6):
        """Per-prediction feature attributions via XGBoost's built-in SHAP
        contributions (pred_contribs) — no external shap dependency. Returns the
        top_k features pushing this single prediction up or down, signed."""
        if task not in self.models:
            return []
        import xgboost as _xgb
        booster = self.models[task].get_booster()
        dm = _xgb.DMatrix(X, feature_names=list(X.columns))
        contribs = booster.predict(dm, pred_contribs=True)[0]  # last entry = bias
        names = list(X.columns)
        pairs = [(names[i], float(contribs[i])) for i in range(len(names))]
        pairs.sort(key=lambda p: -abs(p[1]))
        return pairs[:top_k]

    def explain(self, X, task='priority'):
        if task not in self.models:
            print(f'Model for {task} not found')
            return None
        import shap
        explainer = shap.TreeExplainer(self.models[task])
        shap_values = explainer.shap_values(X)
        return shap_values, explainer
    
    def feature_importance(self, task='priority'):
        if task not in self.models:
            return None
        importance = self.models[task].feature_importances_
        if self.feature_names:
            return sorted(zip(self.feature_names, importance), key=lambda x: -x[1])
        return importance
    
    def save(self, path='models/'):
        os.makedirs(path, exist_ok=True)
        for name, model in self.models.items():
            joblib.dump(model, os.path.join(path, f'{name}_model.pkl'))
        if self.feature_names:
            with open(os.path.join(path, 'feature_names.json'), 'w') as f:
                json.dump(self.feature_names, f)
        print(f'Models saved to {path}')
    
    def load(self, path='models/'):
        for task in ['priority', 'closure', 'resolution']:
            model_path = os.path.join(path, f'{task}_model.pkl')
            if os.path.exists(model_path):
                self.models[task] = joblib.load(model_path)
        # Load uncertainty quantile models
        for q in ['0.1', '0.5', '0.9']:
            model_path = os.path.join(path, f'resolution_q{q}_model.pkl')
            if os.path.exists(model_path):
                self.models[f'resolution_q{q}'] = joblib.load(model_path)
        feat_path = os.path.join(path, 'feature_names.json')
        if os.path.exists(feat_path):
            with open(feat_path) as f:
                self.feature_names = json.load(f)
        print(f'Models loaded from {path}')
        return self

if __name__ == '__main__':
    from data_loader import load_data, clean_data
    from features import engineer_features
    df = load_data()
    df = clean_data(df)
    fe = engineer_features(df, fit_encoders=True)
    
    X = fe['X']
    y = fe['y']
    has_res = fe['has_resolution']
    
    predictor = ImpactPredictor()
    predictor.feature_names = fe['feature_names']
    
    # Use CV for evaluation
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
    
    results = predictor.evaluate_cv(X_dict, y_dict)
    
    # Train final models on full data
    print('\n=== Training Final Models ===')
    predictor.train_priority_classifier(X, y['high_priority'])
    predictor.train_closure_classifier(X, y['road_closure'])
    predictor.train_resolution_regressor(X.loc[has_res], y['log_resolution'].loc[has_res])
    
    # Feature importance
    for task in ['priority', 'closure']:
        print(f'\nTop 10 features for {task}:')
        for name, imp in predictor.feature_importance(task)[:10]:
            print(f'  {name}: {imp:.4f}')
    
    predictor.save()
