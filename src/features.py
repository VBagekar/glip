import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings

CAT_FEATURES = ['event_cause', 'event_type', 'corridor', 'time_slot',
                'veh_type', 'police_station', 'zone', 'junction']

NUM_FEATURES = ['hour', 'dayofweek', 'month', 'is_weekend']

TARGETS = {
    'high_priority': 'target_high_priority',
    'road_closure': 'target_road_closure',
    'log_resolution': 'log_resolution'
}

def _safe_transform(le, series):
    """LabelEncoder.transform that tolerates unseen categories at inference.

    A live event can carry a corridor / station / cause the encoder never saw.
    Map any such value to a known fallback ('Unknown' if present, else class 0)
    instead of raising, so prediction never crashes on real-world input.
    """
    classes = set(le.classes_)
    fallback = 'Unknown' if 'Unknown' in classes else le.classes_[0]
    vals = series.astype(str).where(series.astype(str).isin(classes), fallback)
    return le.transform(vals)


def engineer_features(df, fit_encoders=True, encoders=None):
    df = df.copy()
    
    # Basic temporal numerical features (no fitting needed)
    X_num = df[NUM_FEATURES].copy()
    
    # Domain-specific features
    X_num['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    X_num['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    X_num['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    
    # Event cause groups
    cause_group_map = {
        'vehicle_breakdown': 'breakdown',
        'accident': 'incident',
        'tree_fall': 'natural',
        'water_logging': 'natural',
        'pot_holes': 'infrastructure',
        'road_conditions': 'infrastructure',
        'construction': 'infrastructure',
        'congestion': 'flow',
        'public_event': 'event',
        'procession': 'event',
        'vip_movement': 'event',
        'protest': 'event',
        'Debris': 'natural',
        'debris': 'natural',
        'Fog / Low Visibility': 'natural',
        'others': 'other'
    }
    df['cause_group'] = df['event_cause'].map(cause_group_map).fillna('other')
    
    # Corridor groups
    corridor_group_map = {}
    for c in df['corridor'].unique():
        if c == 'Non-corridor':
            corridor_group_map[c] = 'minor'
        elif 'ORR' in c:
            corridor_group_map[c] = 'ring_road'
        elif 'Bellary' in c:
            corridor_group_map[c] = 'major_arterial'
        elif 'Mysore' in c:
            corridor_group_map[c] = 'major_arterial'
        elif 'Hosur' in c:
            corridor_group_map[c] = 'major_arterial'
        elif 'Tumkur' in c:
            corridor_group_map[c] = 'major_arterial'
        elif 'Magadi' in c:
            corridor_group_map[c] = 'major_arterial'
        elif 'Airport' in c:
            corridor_group_map[c] = 'major_arterial'
        else:
            corridor_group_map[c] = 'arterial'
    df['corridor_group'] = df['corridor'].map(corridor_group_map).fillna('arterial')

    # Encode categorical features
    cat_dfs = []
    new_encoders = {} if fit_encoders else encoders
    
    for col in CAT_FEATURES:
        if fit_encoders:
            le = LabelEncoder()
            encoded = le.fit_transform(df[col].astype(str))
            new_encoders[f'{col}_le'] = le
        else:
            le = encoders[f'{col}_le']
            encoded = _safe_transform(le, df[col])
        cat_dfs.append(pd.Series(encoded, name=col, index=df.index))

    # Additional grouped features
    for col in ['cause_group', 'corridor_group']:
        if fit_encoders:
            le = LabelEncoder()
            encoded = le.fit_transform(df[col].astype(str))
            new_encoders[f'{col}_le'] = le
        else:
            le = encoders[f'{col}_le']
            encoded = _safe_transform(le, df[col])
        cat_dfs.append(pd.Series(encoded, name=col, index=df.index))
    
    X_cat = pd.concat(cat_dfs, axis=1)
    
    # Interaction features
    X_interact = pd.DataFrame(index=df.index)
    X_interact['cause_corridor'] = (
        df['event_cause'].astype(str) + '_' + df['corridor'].astype(str)
    ).astype('category').cat.codes
    
    # Combine all features
    X = pd.concat([X_num, X_cat, X_interact], axis=1)
    
    # Target variables
    y = {}
    for task, col in TARGETS.items():
        if col in df.columns:
            y[task] = df[col].copy()
    
    # For resolution time, filter out NaN targets
    has_resolution = y['log_resolution'].notna()
    
    result = {
        'X': X,
        'y': y,
        'has_resolution': has_resolution,
        'feature_names': list(X.columns),
        'encoders': new_encoders if fit_encoders else encoders,
        'df': df
    }
    return result

def get_feature_info():
    return {
        'categorical': CAT_FEATURES + ['cause_group', 'corridor_group'],
        'numerical': NUM_FEATURES + ['hour_sin', 'hour_cos', 'is_night'],
        'interaction': ['cause_corridor'],
        'targets': TARGETS
    }

if __name__ == '__main__':
    from data_loader import load_data, clean_data
    df = load_data()
    df = clean_data(df)
    fe = engineer_features(df, fit_encoders=True)
    print(f'Feature matrix: {fe["X"].shape}')
    print(f'Feature names: {fe["feature_names"]}')
    print(f'Targets: {list(fe["y"].keys())}')
