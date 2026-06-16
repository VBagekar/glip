import pandas as pd
import numpy as np
from datetime import datetime
import os, sys

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
    'PS2 dataset',
    'Astram event data_anonymized - Astram event data_anonymizedb40ac87.csv'
)

def load_data(path=None):
    if path is None:
        path = DATA_PATH
    df = pd.read_csv(path, encoding='utf-8', low_memory=False)
    print(f'Loaded {len(df)} records, {len(df.columns)} columns')
    return df

def clean_data(df):
    df = df.copy()
    # Remove test_demo records
    df = df[df['event_cause'] != 'test_demo'].copy()
    # Remove records with NULL priority
    df = df[df['priority'] != 'NULL'].copy()
    # Parse timestamps
    for col in ['created_date', 'start_datetime', 'closed_datetime', 'modified_datetime']:
        df[col] = pd.to_datetime(df[col], utc=True, errors='coerce')
    # Extract temporal features
    df['hour'] = df['created_date'].dt.hour
    df['dayofweek'] = df['created_date'].dt.dayofweek
    df['month'] = df['created_date'].dt.month
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    # Time slot categorization
    def time_slot(h):
        if 6 <= h < 10: return 'morning_peak'
        elif 10 <= h < 16: return 'midday'
        elif 16 <= h < 21: return 'evening_peak'
        else: return 'night'
    df['time_slot'] = df['hour'].apply(time_slot)
    # Resolution time
    df['resolution_minutes'] = np.nan
    mask = df['closed_datetime'].notna() & df['start_datetime'].notna()
    df.loc[mask, 'resolution_minutes'] = (
        df.loc[mask, 'closed_datetime'] - df.loc[mask, 'start_datetime']
    ).dt.total_seconds() / 60
    # Filter unreasonable resolution times
    df.loc[df['resolution_minutes'] <= 0, 'resolution_minutes'] = np.nan
    df.loc[df['resolution_minutes'] > 1440, 'resolution_minutes'] = np.nan
    # Log transform resolution time
    df['log_resolution'] = np.log1p(df['resolution_minutes'])
    # Binary targets (handle both string and bool dtypes)
    priority_raw = df['priority'].astype(str)
    df['target_high_priority'] = (priority_raw.str.upper() == 'HIGH').astype(int)
    closure_raw = df['requires_road_closure'].astype(str)
    df['target_road_closure'] = (closure_raw.str.upper() == 'TRUE').astype(int)
    # Clean description
    df['description_clean'] = df['description'].fillna('').str.strip()
    # Fill missing vehicle type
    df['veh_type'] = df['veh_type'].fillna('unknown')
    df['veh_no'] = df['veh_no'].fillna('unknown')
    # Clean corridor
    df['corridor'] = df['corridor'].fillna('Non-corridor').replace('NULL', 'Non-corridor')
    # Clean zone
    df['zone'] = df['zone'].fillna('Unknown').replace('NULL', 'Unknown').replace('', 'Unknown')
    # Clean junction
    df['junction'] = df['junction'].fillna('Unknown').replace('NULL', 'Unknown').replace('', 'Unknown')
    # Clean police station
    df['police_station'] = df['police_station'].fillna('Unknown').replace('No Police Station', 'Unknown')
    print(f'Cleaned: {len(df)} records')
    return df

if __name__ == '__main__':
    df = load_data()
    df = clean_data(df)
    print(f'\nShape: {df.shape}')
    print(f'Columns: {list(df.columns)}')
    print(f'\nTarget distributions:')
    print(f'  High priority: {df["target_high_priority"].mean():.3f}')
    print(f'  Road closure: {df["target_road_closure"].mean():.3f}')
    print(f'  Has resolution: {df["resolution_minutes"].notna().mean():.3f}')
