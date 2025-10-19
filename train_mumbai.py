"""Training utility for the Mumbai dataset.

This mirrors `train_bengaluru.train_city` behavior and produces the same
artifact layout so `app.py` can load the pickle and use the trained models.

Usage:
    python train_mumbai.py --csv Mumbai_house_prices.csv --out models/mumbai_models.pkl

If TensorFlow/Keras is available an ANN_Keras model will be trained; otherwise
it falls back to sklearn's MLPRegressor (saved as 'ANN_MLP').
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


def train_city(csv_path, model_output_path, feature_cols=None, quick=False, city_name='Mumbai', ann_samples=None):
    print(f"Training models for {city_name} using {csv_path}")
    if not os.path.exists(csv_path):
        print(f"Dataset not found: {csv_path}. Skipping {city_name}.")
        return False

    df = pd.read_csv(csv_path)
    df = _ensure_numeric_sqft(df)
    df = _extract_bedrooms(df)

    # Determine target column
    target_col = None
    for col in ('price', 'Price', 'total_price'):
        if col in df.columns:
            target_col = col
            break
    if target_col is None:
        print('No price column found; aborting training for', city_name)
        return False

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

    # Default feature selection if not provided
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
        if 'area_type_enc' in df.columns:
            feature_cols.append('area_type_enc')
        if 'area_enc' in df.columns:
            feature_cols.append('area_enc')

    X = df.copy()
    X = X.reindex(columns=feature_cols)
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(X.median())
    y = pd.to_numeric(df[target_col], errors='coerce').fillna(0)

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

    # XGBoost optional
    if XGBRegressor is not None:
        try:
            xgb = XGBRegressor(n_estimators=50 if not quick else 10, random_state=42, verbosity=0)
            xgb.fit(X.values, y.values)
            models['XGBoost'] = xgb
        except Exception as e:
            print('XGBoost failed:', e)

    # ANN: Keras preferred, otherwise sklearn MLP
    ann_trained = False
    try:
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

        # Prepare training data for ANN. For efficiency we optionally
        # downsample the training set for the ANN only (keeps other models
        # trained on the full dataset). This is useful when the dataset is
        # very large and ANN training becomes the bottleneck.
        X_ann = X_scaled
        y_ann = y.values
        if ann_samples is not None and len(X_ann) > int(ann_samples):
            n_target = int(ann_samples)
            # create a DataFrame to allow stratified sampling by target quantiles
            try:
                df_ann = pd.DataFrame(X_ann, columns=feature_cols if feature_cols else [f'f{i}' for i in range(X_ann.shape[1])])
            except Exception:
                df_ann = pd.DataFrame(X_ann)
            df_ann['__target__'] = y_ann
            try:
                # create up to 10 quantile bins (duplicates dropped)
                df_ann['__bin__'] = pd.qcut(df_ann['__target__'], q=10, duplicates='drop')
                # sample proportionally from each bin to keep target distribution
                sampled_parts = []
                for _, grp in df_ann.groupby('__bin__'):
                    k = max(1, int(round(n_target * len(grp) / len(df_ann))))
                    sampled_parts.append(grp.sample(n=min(k, len(grp)), replace=False))
                sampled_df = pd.concat(sampled_parts, ignore_index=True)
                # if rounding left us short/long, adjust by simple sampling
                if len(sampled_df) < n_target:
                    extra = df_ann.drop(sampled_df.index).sample(n=(n_target - len(sampled_df)))
                    sampled_df = pd.concat([sampled_df, extra], ignore_index=True)
                elif len(sampled_df) > n_target:
                    sampled_df = sampled_df.sample(n=n_target)
            except Exception:
                # fallback to random sampling
                sampled_df = df_ann.sample(n=n_target)

            y_ann = sampled_df['__target__'].values
            # preserve only feature columns
            X_ann = sampled_df.drop(columns=['__target__', '__bin__'] if '__bin__' in sampled_df.columns else ['__target__']).values

        epochs = 20 if not quick else 2
        model.fit(X_ann, y_ann, epochs=epochs, batch_size=32, verbose=0)
        models['ANN_Keras'] = model
        ann_trained = True
    except Exception as e:
        print('Keras not available or failed, falling back to sklearn MLP:', str(e))

    if not ann_trained:
        try:
            # If ANN training uses sklearn MLP fallback, apply the same
            # optional downsampling to the training data for parity.
            X_mlp = X_scaled
            y_mlp = y.values
            if ann_samples is not None and len(X_mlp) > int(ann_samples):
                n_target = int(ann_samples)
                df_mlp = pd.DataFrame(X_mlp, columns=feature_cols if feature_cols else [f'f{i}' for i in range(X_mlp.shape[1])])
                df_mlp['__target__'] = y_mlp
                try:
                    df_mlp['__bin__'] = pd.qcut(df_mlp['__target__'], q=10, duplicates='drop')
                    sampled_parts = []
                    for _, grp in df_mlp.groupby('__bin__'):
                        k = max(1, int(round(n_target * len(grp) / len(df_mlp))))
                        sampled_parts.append(grp.sample(n=min(k, len(grp)), replace=False))
                    sampled_df = pd.concat(sampled_parts, ignore_index=True)
                    if len(sampled_df) < n_target:
                        extra = df_mlp.drop(sampled_df.index).sample(n=(n_target - len(sampled_df)))
                        sampled_df = pd.concat([sampled_df, extra], ignore_index=True)
                    elif len(sampled_df) > n_target:
                        sampled_df = sampled_df.sample(n=n_target)
                except Exception:
                    sampled_df = df_mlp.sample(n=n_target)
                y_mlp = sampled_df['__target__'].values
                X_mlp = sampled_df.drop(columns=['__target__', '__bin__'] if '__bin__' in sampled_df.columns else ['__target__']).values

            mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300 if not quick else 50)
            mlp.fit(X_mlp, y_mlp)
            models['ANN_MLP'] = mlp
        except Exception as e:
            print('Sklearn MLP failed:', e)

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
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--csv', default='Mumbai_house_prices.csv')
    p.add_argument('--out', default=os.path.join('models', 'mumbai_models.pkl'))
    p.add_argument('--quick', action='store_true')
    p.add_argument('--ann-samples', type=int, default=None, help='If set, downsample the training set to this many samples when training the ANN only')
    p.add_argument('--city', default='Mumbai')
    args = p.parse_args()
    train_city(args.csv, args.out, quick=args.quick, city_name=args.city, ann_samples=args.ann_samples)
