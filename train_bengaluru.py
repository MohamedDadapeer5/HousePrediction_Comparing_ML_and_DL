"""Reusable training utilities for Bengaluru and Mumbai datasets.

Provides train_city() which trains a set of models (LinearRegression, RandomForest,
GradientBoosting, XGBoost if available, and an ANN implemented with Keras if
installed otherwise sklearn.MLPRegressor). The trained artifacts are saved as
pickles under the supplied output path.
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None


def _ensure_numeric_sqft(df):
    # Try common columns and coerce to numeric
    if 'total_sqft' not in df.columns and 'area' in df.columns:
        df['total_sqft'] = df['area']
    if 'total_sqft' in df.columns:
        df['total_sqft'] = pd.to_numeric(df['total_sqft'], errors='coerce')
    return df


def _extract_bedrooms(df):
    if 'bedrooms' in df.columns:
        try:
            df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce').fillna(2).astype(int)
            return df
        except Exception:
            pass
    if 'size' in df.columns:
        def parse_size(s):
            try:
                if pd.isna(s):
                    return 2
                s = str(s)
                if 'BHK' in s:
                    return int(s.split()[0])
                return int(float(s))
            except Exception:
                return 2
        df['bedrooms'] = df['size'].apply(parse_size)
    elif 'bhk' in df.columns:
        try:
            df['bedrooms'] = pd.to_numeric(df['bhk'], errors='coerce').fillna(2).astype(int)
        except Exception:
            df['bedrooms'] = 2
    else:
        df['bedrooms'] = 2
    return df


def train_city(csv_path, model_output_path, feature_cols=None, quick=False, city_name='City'):
    """Train models for a city dataset and save artifacts.

    - csv_path: path to CSV dataset
    - model_output_path: path to write the pickle with trained artifacts
    - feature_cols: ordered list of features to use (if None defaults used)
    - quick: if True, run a much smaller training cycle for quick validation
    - city_name: friendly name used in logging
    """
    print(f"Training models for {city_name} using {csv_path}")
    if not os.path.exists(csv_path):
        print(f"Dataset not found: {csv_path}. Skipping {city_name}.")
        return False

    df = pd.read_csv(csv_path)
    df = _ensure_numeric_sqft(df)
    df = _extract_bedrooms(df)

    # Target selection heuristics
    target_col = None
    for col in ('price', 'Price', 'total_price'):
        if col in df.columns:
            target_col = col
            break
    if target_col is None:
        print('No price column found; aborting training for', city_name)
        return False

    # Basic cleansing
    df = df.dropna(subset=[target_col])

    # Encode categorical columns
    encoders = {}
    for cat in ('area_type', 'area', 'type'):
        if cat in df.columns:
            le = LabelEncoder()
            try:
                df[cat] = df[cat].astype(str).fillna('')
                le.fit(df[cat])
                df[f'{cat}_enc'] = le.transform(df[cat])
                encoders[cat] = le
            except Exception:
                continue

    # location/locality
    loc_col = None
    for c in ('location', 'locality'):
        if c in df.columns:
            loc_col = c
            break
    if loc_col:
        le_loc = LabelEncoder()
        try:
            df[loc_col] = df[loc_col].astype(str).fillna('')
            le_loc.fit(df[loc_col])
            df['location_enc'] = le_loc.transform(df[loc_col])
            encoders['location'] = le_loc
        except Exception:
            pass

    # Feature list defaults
    if feature_cols is None:
        feature_cols = []
        if 'total_sqft' in df.columns:
            feature_cols.append('total_sqft')
        if 'bath' in df.columns:
            feature_cols.append('bath')
        if 'balcony' in df.columns:
            feature_cols.append('balcony')
        if 'bedrooms' in df.columns:
            feature_cols.append('bedrooms')
        if 'location_enc' in df.columns:
            feature_cols.append('location_enc')
        # include encoded area_type variants if present
        if 'area_type_enc' in df.columns:
            feature_cols.append('area_type_enc')
        if 'area_enc' in df.columns:
            feature_cols.append('area_enc')

    # Ensure features exist
    X = df.copy()
    X = X.reindex(columns=feature_cols)
    # Fill numeric missing values with medians
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(X.median())
    y = pd.to_numeric(df[target_col], errors='coerce').fillna(0)

    # Scale for models that need it
    scaler = StandardScaler()
    try:
        X_scaled = scaler.fit_transform(X.values)
    except Exception:
        X_scaled = X.values

    models = {}

    # Linear Regression
    try:
        lr = LinearRegression()
        lr.fit(X_scaled, y.values)
        models['Linear Regression'] = lr
    except Exception as e:
        print('Linear Regression failed:', e)

    # Random Forest
    try:
        rf = RandomForestRegressor(n_estimators=50 if not quick else 10, random_state=42)
        rf.fit(X.values, y.values)
        models['Random Forest'] = rf
    except Exception as e:
        print('Random Forest failed:', e)

    # Gradient Boosting
    try:
        gb = GradientBoostingRegressor(n_estimators=50 if not quick else 10, random_state=42)
        gb.fit(X.values, y.values)
        models['Gradient Boosting'] = gb
    except Exception as e:
        print('Gradient Boosting failed:', e)

    # XGBoost (optional)
    if XGBRegressor is not None:
        try:
            xgb = XGBRegressor(n_estimators=50 if not quick else 10, random_state=42, verbosity=0)
            xgb.fit(X.values, y.values)
            models['XGBoost'] = xgb
        except Exception as e:
            print('XGBoost failed:', e)

    # ANN: prefer Keras if available, otherwise sklearn MLPRegressor
    ann_trained = False
    try:
        # Try to import Keras/TensorFlow
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.optimizers import Adam

        input_dim = X.shape[1]
        model = Sequential()
        model.add(Dense(64, activation='relu', input_shape=(input_dim,)))
        model.add(Dropout(0.1))
        model.add(Dense(32, activation='relu'))
        model.add(Dropout(0.1))
        model.add(Dense(1, activation='linear'))
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

        # Fit (small epochs by default)
        epochs = 20 if not quick else 2
        model.fit(X_scaled, y.values, epochs=epochs, batch_size=32, verbose=0)
        models['ANN_Keras'] = model
        ann_trained = True
    except Exception as e:
        print('Keras not available or failed, falling back to sklearn MLP:', str(e))

    if not ann_trained:
        try:
            mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300 if not quick else 50)
            mlp.fit(X_scaled, y.values)
            models['ANN_MLP'] = mlp
        except Exception as e:
            print('Sklearn MLP failed:', e)

    # Save artifacts
    artifacts = {
        'models': models,
        'scaler': scaler,
        'label_encoders': encoders,
        'feature_cols': feature_cols
    }

    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    try:
        with open(model_output_path, 'wb') as f:
            pickle.dump(artifacts, f)
        print(f'Saved artifacts to {model_output_path}')
        return True
    except Exception as e:
        print('Failed to save artifacts:', e)
        return False


if __name__ == '__main__':
    # Quick CLI to train a single dataset for convenience
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--csv', default='Bengaluru_House_Data.csv')
    p.add_argument('--out', default=os.path.join('models', 'bengaluru_models.pkl'))
    p.add_argument('--quick', action='store_true')
    p.add_argument('--city', default='Bengaluru')
    args = p.parse_args()
    train_city(args.csv, args.out, quick=args.quick, city_name=args.city)

