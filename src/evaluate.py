"""Temporal-holdout evaluation — honest forecasting metrics.

Random k-fold CV inflates scores for an event-forecasting task because the model
can see "neighbouring" events from the same period. The defensible test for a
"forecast the future" claim is a *temporal* split: train on the past, score on a
held-out future window. This module trains on Jun 2023 - Mar 2024 and evaluates
on April 2024 events the model never saw.

It also records why `priority` is NOT reported as a forecast: in this dataset the
priority/severity tier is a deterministic corridor-classification rule (corridor
explains ~94% of the label, temporal AUC = 1.0), so it is encoded as a feature,
not presented as a prediction.
"""
import os, json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)

from src.data_loader import load_data, clean_data
from src.features import engineer_features

TEMPORAL_CUTOFF = pd.Timestamp('2024-04-01', tz='UTC')


def temporal_evaluation(save_path='models/metrics.json'):
    df = clean_data(load_data()).sort_values('created_date')
    fe = engineer_features(df, fit_encoders=True)
    X, y = fe['X'], fe['y']

    train_mask = (df['created_date'] < TEMPORAL_CUTOFF).values
    test_mask = ~train_mask
    n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
    print(f'Temporal split — train: {n_train}, test (Apr 2024): {n_test}')

    metrics = {
        'evaluation': 'temporal_holdout',
        'train_period': '2023-06 to 2024-03',
        'test_period': '2024-04',
        'n_train': n_train,
        'n_test': n_test,
    }

    # --- Road closure (a genuine forecast: target is not corridor-deterministic) ---
    yc = y['road_closure'].values
    ytr, yte = yc[train_mask], yc[test_mask]
    Xtr, Xte = X[train_mask], X[test_mask]
    pos = ytr.sum(); spw = (len(ytr) - pos) / max(pos, 1)
    clf = xgb.XGBClassifier(
        max_depth=5, learning_rate=0.1, n_estimators=400,
        subsample=0.7, colsample_bytree=0.7, min_child_weight=2, gamma=0.2,
        reg_alpha=0.5, reg_lambda=1.5, eval_metric='auc',
        scale_pos_weight=spw, random_state=42, verbosity=0)
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)
    metrics['closure'] = {
        'auc': round(float(roc_auc_score(yte, prob)), 4),
        'precision': round(float(precision_score(yte, pred, zero_division=0)), 4),
        'recall': round(float(recall_score(yte, pred, zero_division=0)), 4),
        'f1': round(float(f1_score(yte, pred, zero_division=0)), 4),
        'test_pos_rate': round(float(yte.mean()), 4),
    }
    print(f"  Closure  AUC={metrics['closure']['auc']}  F1={metrics['closure']['f1']}")

    # --- Resolution time (continuous congestion-impact proxy), reported in MINUTES ---
    yr = y['log_resolution']
    has_res = yr.notna().values
    tr = train_mask & has_res
    te = test_mask & has_res
    reg = xgb.XGBRegressor(
        max_depth=5, learning_rate=0.08, n_estimators=400,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=3, gamma=0.1,
        reg_alpha=0.1, reg_lambda=1.0, eval_metric='mae',
        random_state=42, verbosity=0)
    reg.fit(X[tr], yr[tr])
    log_pred = reg.predict(X[te])
    pred_min = np.expm1(log_pred)
    true_min = np.expm1(yr[te].values)
    # Quantile models (q0.1 / q0.9) -> empirical coverage of the 80% interval.
    # Heavy-tailed clearance times make point estimates unreliable (R2 ~ 0), which
    # is the whole point of reporting a calibrated range instead of a single number.
    q_lo = xgb.XGBRegressor(
        max_depth=4, learning_rate=0.08, n_estimators=300, subsample=0.8,
        colsample_bytree=0.7, min_child_weight=3, gamma=0.1, reg_alpha=0.1,
        reg_lambda=1.0, objective='reg:quantileerror', quantile_alpha=0.1,
        random_state=42, verbosity=0).fit(X[tr], yr[tr])
    q_hi = xgb.XGBRegressor(
        max_depth=4, learning_rate=0.08, n_estimators=300, subsample=0.8,
        colsample_bytree=0.7, min_child_weight=3, gamma=0.1, reg_alpha=0.1,
        reg_lambda=1.0, objective='reg:quantileerror', quantile_alpha=0.9,
        random_state=42, verbosity=0).fit(X[tr], yr[tr])
    lo_min = np.expm1(q_lo.predict(X[te]))
    hi_min = np.expm1(q_hi.predict(X[te]))
    covered = (true_min >= lo_min) & (true_min <= hi_min)

    metrics['resolution'] = {
        'mae_min': round(float(mean_absolute_error(true_min, pred_min)), 1),
        'median_ae_min': round(float(np.median(np.abs(true_min - pred_min))), 1),
        'rmse_min': round(float(np.sqrt(mean_squared_error(true_min, pred_min))), 1),
        'r2': round(float(r2_score(yr[te].values, log_pred)), 3),
        'interval_coverage_80': round(float(covered.mean()), 3),
        'median_interval_width_min': round(float(np.median(hi_min - lo_min)), 1),
        'n_test': int(te.sum()),
    }
    print(f"  Resolution median AE={metrics['resolution']['median_ae_min']} min  "
          f"R2(log)={metrics['resolution']['r2']}  "
          f"80%-interval coverage={metrics['resolution']['interval_coverage_80']}")

    metrics['severity_note'] = (
        'Severity tier (priority) is a deterministic corridor-classification rule in '
        'the source system: corridor explains ~94% of the label and temporal AUC = 1.0. '
        'It is encoded as a feature for resource allocation, not reported as a forecast.'
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'Saved temporal metrics to {save_path}')
    return metrics


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    temporal_evaluation()
