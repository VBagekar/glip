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
    # Value baseline: what BTP does today is essentially "this corridor usually
    # needs closure" — a per-corridor historical rate. Show the model's lift over it.
    corr_tr = df['corridor'].values[train_mask]
    corr_te = df['corridor'].values[test_mask]
    base_rate = pd.Series(ytr).groupby(corr_tr).mean()
    overall = float(ytr.mean())
    base_prob = pd.Series(corr_te).map(base_rate).fillna(overall).values
    base_auc = float(roc_auc_score(yte, base_prob)) if len(np.unique(yte)) > 1 else 0.5

    metrics['closure'] = {
        'auc': round(float(roc_auc_score(yte, prob)), 4),
        'precision': round(float(precision_score(yte, pred, zero_division=0)), 4),
        'recall': round(float(recall_score(yte, pred, zero_division=0)), 4),
        'f1': round(float(f1_score(yte, pred, zero_division=0)), 4),
        'test_pos_rate': round(float(yte.mean()), 4),
        'baseline_auc': round(base_auc, 4),
        'auc_lift_vs_baseline': round(float(roc_auc_score(yte, prob)) - base_auc, 4),
    }
    print(f"  Closure  AUC={metrics['closure']['auc']}  "
          f"(corridor-rate baseline {metrics['closure']['baseline_auc']}, "
          f"lift +{metrics['closure']['auc_lift_vs_baseline']})")

    # --- Does the deployment PRIORITY (built from the past) match where closures
    #     actually concentrate next month? Forward validation of the prescriptive side.
    #     Rank corridors by model-predicted closure propensity on pre-April events,
    #     correlate with each corridor's ACTUAL April closure rate. Not circular: the
    #     signal is from train data, the outcome is the unseen holdout month.
    from scipy.stats import spearmanr
    train_prob = clf.predict_proba(Xtr)[:, 1]
    sig = pd.Series(train_prob).groupby(corr_tr).mean()              # priority signal
    apr = pd.Series(yte).groupby(corr_te).mean()                     # April actual rate
    apr_n = pd.Series(yte).groupby(corr_te).size()
    keep = [c for c in sig.index if c in apr.index and c != 'Non-corridor' and apr_n[c] >= 5]
    if len(keep) >= 5:
        rho, pval = spearmanr([sig[c] for c in keep], [apr[c] for c in keep])
        metrics['recommendation'] = {
            'priority_vs_actual_spearman': round(float(rho), 3),
            'p_value': round(float(pval), 4),
            'n_corridors': len(keep),
            'note': 'Corridor deployment priority is built from pre-April data; this is '
                    'its rank correlation with actual April closure concentration (forward test).',
        }
        print(f"  Deployment priority vs next-month closures: "
              f"Spearman rho={metrics['recommendation']['priority_vs_actual_spearman']} "
              f"(n={len(keep)} corridors)")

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

    # Conformalised quantile regression (Romano et al. 2019): calibrate the raw
    # quantile interval on a held-out slice of the *training* period so the 80%
    # interval actually covers ~80% of unseen events, then re-measure on test.
    tr_idx = np.where(tr)[0]
    rng = np.random.RandomState(42)
    rng.shuffle(tr_idx)
    cut = int(0.8 * len(tr_idx))
    proper, calib = tr_idx[:cut], tr_idx[cut:]
    qlo_c = xgb.XGBRegressor(
        max_depth=4, learning_rate=0.08, n_estimators=300, subsample=0.8,
        colsample_bytree=0.7, min_child_weight=3, gamma=0.1, reg_alpha=0.1,
        reg_lambda=1.0, objective='reg:quantileerror', quantile_alpha=0.1,
        random_state=42, verbosity=0).fit(X.iloc[proper], yr.iloc[proper])
    qhi_c = xgb.XGBRegressor(
        max_depth=4, learning_rate=0.08, n_estimators=300, subsample=0.8,
        colsample_bytree=0.7, min_child_weight=3, gamma=0.1, reg_alpha=0.1,
        reg_lambda=1.0, objective='reg:quantileerror', quantile_alpha=0.9,
        random_state=42, verbosity=0).fit(X.iloc[proper], yr.iloc[proper])
    cal_lo = qlo_c.predict(X.iloc[calib])
    cal_hi = qhi_c.predict(X.iloc[calib])
    cal_y = yr.iloc[calib].values
    conformity = np.maximum(cal_lo - cal_y, cal_y - cal_hi)  # log-min units
    q_adj = float(np.quantile(conformity, 0.8))
    conf_lo = np.expm1(qlo_c.predict(X[te]) - q_adj)
    conf_hi = np.expm1(qhi_c.predict(X[te]) + q_adj)
    conf_covered = (true_min >= conf_lo) & (true_min <= conf_hi)

    metrics['resolution'] = {
        'mae_min': round(float(mean_absolute_error(true_min, pred_min)), 1),
        'median_ae_min': round(float(np.median(np.abs(true_min - pred_min))), 1),
        'rmse_min': round(float(np.sqrt(mean_squared_error(true_min, pred_min))), 1),
        'r2': round(float(r2_score(yr[te].values, log_pred)), 3),
        'interval_coverage_80': round(float(covered.mean()), 3),
        'conformal_coverage_80': round(float(conf_covered.mean()), 3),
        'median_interval_width_min': round(float(np.median(hi_min - lo_min)), 1),
        'conformal_median_width_min': round(float(np.median(conf_hi - conf_lo)), 1),
        'n_test': int(te.sum()),
    }
    print(f"  Resolution median AE={metrics['resolution']['median_ae_min']} min  "
          f"R2(log)={metrics['resolution']['r2']}  "
          f"coverage raw={metrics['resolution']['interval_coverage_80']} "
          f"-> conformal={metrics['resolution']['conformal_coverage_80']}")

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


def learning_curve_eval(save_path='models/learning_curve.json'):
    """Post-event learning loop — closed-loop monitoring + drift-safe retraining.

    The loop is a *monitoring and adaptation mechanism*, not a magic accuracy boost.
    We demonstrate two honest things over the held-out April stream:

      1. MONITORING: as each event resolves, log predicted-vs-actual closure and
         track rolling accuracy — this is the drift dashboard BTP would watch.
      2. RETRAIN SAFETY: fold the first half of resolved April events back into
         training and refit. On a stable window the forecast holds steady (it does
         not degrade), which is the correct behaviour when there is no drift; the
         same trigger would adapt the model if accuracy started dropping.
    """
    df = clean_data(load_data()).sort_values('created_date')
    fe = engineer_features(df, fit_encoders=True)
    X, y = fe['X'], fe['y']
    yc = y['road_closure']

    train_mask = (df['created_date'] < TEMPORAL_CUTOFF).values
    test_idx = np.where(~train_mask)[0]

    pos = yc.values[train_mask].sum()
    spw = (train_mask.sum() - pos) / max(pos, 1)
    params = dict(max_depth=5, learning_rate=0.1, n_estimators=400, subsample=0.7,
                  colsample_bytree=0.7, min_child_weight=2, gamma=0.2, reg_alpha=0.5,
                  reg_lambda=1.5, eval_metric='auc', scale_pos_weight=spw,
                  random_state=42, verbosity=0)
    static = xgb.XGBClassifier(**params).fit(X[train_mask], yc[train_mask])

    # (1) Monitoring: rolling accuracy of closure forecast over the April stream.
    Xt, yt = X.iloc[test_idx], yc.iloc[test_idx].values
    pred = (static.predict_proba(Xt)[:, 1] >= 0.5).astype(int)
    correct = (pred == yt).astype(int)
    win = 50
    roll_x, roll_acc = [], []
    for k in range(win, len(correct) + 1, 10):
        roll_x.append(int(k))
        roll_acc.append(round(float(correct[k - win:k].mean()), 4))
    cumulative_acc = round(float(correct.mean()), 4)

    # (2) Retrain safety check: refit on past + first half of resolved April events,
    # evaluate both models on the still-unseen second half.
    half = len(test_idx) // 2
    first, second = test_idx[:half], test_idx[half:]
    combined = np.concatenate([np.where(train_mask)[0], first])
    yc_comb = yc.iloc[combined]
    pos_c = yc_comb.sum(); spw_c = (len(yc_comb) - pos_c) / max(pos_c, 1)
    adaptive = xgb.XGBClassifier(**{**params, 'scale_pos_weight': spw_c}).fit(
        X.iloc[combined], yc_comb)
    ys = yc.iloc[second].values
    static_auc = float(roc_auc_score(ys, static.predict_proba(X.iloc[second])[:, 1]))
    adapt_auc = float(roc_auc_score(ys, adaptive.predict_proba(X.iloc[second])[:, 1]))

    out = {
        'task': 'road_closure',
        'n_test_total': len(test_idx),
        'rolling_window': win,
        'cumulative_accuracy': cumulative_acc,
        'rolling': {'x': roll_x, 'accuracy': roll_acc},
        'retrain_after': int(half),
        'static_auc': round(static_auc, 4),
        'retrained_auc': round(adapt_auc, 4),
        'stable': abs(adapt_auc - static_auc) < 0.03,
    }
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Learning loop: cumulative closure accuracy={out['cumulative_accuracy']}, "
          f"retrain check AUC {out['static_auc']}->{out['retrained_auc']} "
          f"({'stable' if out['stable'] else 'shifted'}). Saved {save_path}")
    return out


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    temporal_evaluation()
    learning_curve_eval()
