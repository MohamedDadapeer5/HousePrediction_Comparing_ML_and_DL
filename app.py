from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import logging
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
import pickle
import os
import re
import json
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import matplotlib
# Use Agg backend to avoid GUI/Tk issues when running inside Flask threads
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Initialize Flask app early so other modules (tests) can import it
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'dev-secret')

# Configure simple console logging so API requests/responses show up in the terminal
handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
if not any(isinstance(h, logging.StreamHandler) for h in app.logger.handlers):
    app.logger.addHandler(handler)
app.logger.setLevel(logging.INFO)
logging.getLogger('werkzeug').addHandler(handler)
logging.getLogger('werkzeug').setLevel(logging.INFO)


@app.before_request
def log_request_info():
    try:
        app.logger.info('Incoming request: %s %s from %s', request.method, request.path, request.remote_addr)
    except Exception:
        pass


@app.after_request
def log_response_info(response):
    try:
        app.logger.info('Response: %s %s -> %s', request.method, request.path, response.status)
    except Exception:
        pass
    return response

# SQLAlchemy instance (project may use it later). If not configured, db operations will be no-ops.
db = SQLAlchemy()

# Configure SQLAlchemy defaults (use a local sqlite file if none configured)
app.config.setdefault('SQLALCHEMY_DATABASE_URI', os.environ.get('DATABASE_URL', 'sqlite:///app.db'))
app.config.setdefault('SQLALCHEMY_TRACK_MODIFICATIONS', False)

# Bind the SQLAlchemy instance to the Flask app
db.init_app(app)

# Globals used across the app (initialized by load_model_and_data / load_mumbai_artifacts)
models = {}
scaler = None
label_encoders = {}
data = None

mumbai_models = {}
mumbai_scaler = None
mumbai_label_encoders = {}
mumbai_feature_cols = []
mumbai_df = None

bengaluru_feature_cols = []

# Do not import shap at module import time (it pulls in heavy deps like numba).
# Import it lazily only when we need explainability to avoid startup hangs.
_shap = None
def get_shap():
    """Lazily import shap and cache the module. Returns None if import fails."""
    global _shap
    if _shap is not None:
        return _shap
    try:
        import shap as _s
        _shap = _s
    except Exception as _e:
        # Keep failure non-fatal; log to console so user can see why explainability is unavailable.
        print('SHAP import failed (explainability disabled):', _e)
        _shap = None
    return _shap

# Optional placeholders for database models (some deployments/tests may not have DB models)
try:
    # Try to import project models if present
    from models import User, Prediction  # noqa: F401
except Exception:
    # Provide simple fallback models backed by the configured `db` so login/signup work
    class User(db.Model):
        __tablename__ = 'users'
        id = db.Column(db.Integer, primary_key=True)
        name = db.Column(db.String(128), nullable=False)
        email = db.Column(db.String(255), unique=True, nullable=False)
        password = db.Column(db.String(255), nullable=False)  # NOTE: store hashes in production
        created_at = db.Column(db.DateTime, default=datetime.utcnow)

        def __repr__(self):
            return f"<User {self.email}>"

    class Prediction(db.Model):
        __tablename__ = 'predictions'
        id = db.Column(db.Integer, primary_key=True)
        user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
        input_data = db.Column(db.Text, nullable=True)
        prediction_result = db.Column(db.Text, nullable=True)
        explanation = db.Column(db.Text, nullable=True)
        created_at = db.Column(db.DateTime, default=datetime.utcnow)

        user = db.relationship('User', backref=db.backref('predictions', lazy=True))
def get_feature_dataframe_for_mumbai():
    """Build a cleaned feature DataFrame from `mumbai_df` using `mumbai_feature_cols`.

    This function is defensive: it handles messy string formats in `total_sqft`,
    fills reasonable defaults for `balcony` and `bath`, extracts bedroom counts,
    and applies pre-fit label encoders when available. It returns None when
    required columns or feature list are not available.
    """
    global mumbai_df, mumbai_feature_cols, mumbai_label_encoders
    if mumbai_df is None or not mumbai_feature_cols:
        return None

    df = mumbai_df.copy()

    # map area -> total_sqft when needed
    if 'area' in df.columns and 'total_sqft' not in df.columns:
        df['total_sqft'] = df['area']

    # Robust cleaning for total_sqft values (handles '123 - 145', '1000 sqft', etc.)
    def clean_sqft(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x)
        # keep digits, dot and hyphen
        s = re.sub(r'[^0-9.\-]', '', s)
        if not s:
            return np.nan
        if '-' in s:
            parts = s.split('-')
            try:
                a = float(parts[0])
                b = float(parts[1])
                return (a + b) / 2.0
            except Exception:
                return np.nan
        try:
            return float(s)
        except Exception:
            return np.nan

    if 'total_sqft' in df.columns:
        df['total_sqft'] = df['total_sqft'].apply(clean_sqft)

    # bedrooms/size extraction
    if 'bhk' in df.columns and 'size' not in df.columns:
        def bhk_to_size(x):
            try:
                if pd.isna(x):
                    return np.nan
                return f"{int(float(x))} BHK"
            except Exception:
                return np.nan
        df['size'] = df['bhk'].apply(bhk_to_size)

    def extract_bedrooms_local(s):
        if pd.isna(s):
            return 2
        try:
            if isinstance(s, str):
                if 'BHK' in s or 'Bedroom' in s:
                    return int(s.split()[0])
                if 'RK' in s:
                    return 1
            return int(float(s))
        except Exception:
            return 2

    if 'size' in df.columns:
        df['bedrooms'] = df['size'].apply(extract_bedrooms_local)
    elif 'bhk' in df.columns:
        try:
            df['bedrooms'] = df['bhk'].astype(float).apply(lambda x: int(max(1, round(x))))
        except Exception:
            df['bedrooms'] = 2
    else:
        df['bedrooms'] = 2

    # availability/status -> ready to move
    if 'status' in df.columns and 'availability' not in df.columns:
        df['availability'] = df['status']
    if 'availability' in df.columns:
        df['is_ready_to_move'] = df['availability'].str.contains('Ready', case=False, na=False).astype(int)
    else:
        df['is_ready_to_move'] = 0

    # location frequency
    if 'location' in df.columns:
        loc_counts = df['location'].value_counts().to_dict()
        df['location_frequency'] = df['location'].apply(lambda x: loc_counts.get(x, 1))
    else:
        df['location_frequency'] = 1

    # Apply label encoders when available, otherwise create hashed fallbacks
    if 'area_type' in df.columns and mumbai_label_encoders and 'area_type' in mumbai_label_encoders:
        try:
            df['area_type_encoded'] = mumbai_label_encoders['area_type'].transform(df['area_type'].astype(str))
        except Exception:
            df['area_type_encoded'] = df['area_type'].astype(str).apply(lambda v: abs(hash(v)) % 1000)

    if 'location' in df.columns and mumbai_label_encoders and 'location' in mumbai_label_encoders:
        try:
            df['location_encoded'] = mumbai_label_encoders['location'].transform(df['location'].astype(str))
        except Exception:
            df['location_encoded'] = df['location'].astype(str).apply(lambda v: abs(hash(v)) % 10000)

    # fill numeric medians for balcony and bath if present
    if 'balcony' in df.columns:
        df['balcony'] = pd.to_numeric(df['balcony'], errors='coerce').fillna(df['balcony'].median())
    if 'bath' in df.columns:
        df['bath'] = pd.to_numeric(df['bath'], errors='coerce').fillna(df['bath'].median())

    cols = [c for c in mumbai_feature_cols if c in df.columns]
    if not cols:
        return None

    # Return a copy of the selected columns (downstream code expects a DataFrame)
    return df[cols].copy()
    def clean_sqft(x):
        if pd.isna(x):
            return np.nan


def evaluate_models_on_data(models_dict, X_df, y_series=None):
    """Compute RMSE for each model on X_df (if y_series provided) or return a simple stability metric.
    Returns dict model_name -> rmse (lower better)."""
    from sklearn.metrics import mean_squared_error
    res = {}
    if X_df is None or len(X_df) == 0:
        return res
    for name, mdl in models_dict.items():
        try:
            if name == 'Linear Regression' and scaler is not None:
                X_in = scaler.transform(X_df.values)
            else:
                X_in = X_df.values
            preds = mdl.predict(X_in)
            if y_series is not None and len(y_series) == len(preds):
                rmse = float(np.sqrt(mean_squared_error(y_series, preds)))
                res[name] = rmse
            else:
                # fallback: use standard deviation of residuals to zero as a proxy (not available without y)
                res[name] = float(np.std(preds))
        except Exception:
            continue
    return res


def get_feature_dataframe_for_mumbai():
    """Build a feature DataFrame from mumbai_df using mumbai_feature_cols."""
    global mumbai_df, mumbai_feature_cols, mumbai_label_encoders
    if mumbai_df is None or not mumbai_feature_cols:
        return None


def get_sample_properties():
    """Return exactly 9 sample property dicts for the home page.

    Uses global `data` (Bengaluru dataset) and falls back to random sampling when
    specific-location picks are not available.
    """
    global data
    # If `data` global is not loaded (we don't want to load model artifacts at
    # app startup), try to read a local copy of the Bengaluru CSV for the
    # purposes of producing sample properties for the homepage. Do not set the
    # global so we avoid loading artifacts or changing app state.
    local_df = None
    if data is None:
        try:
            local_df = pd.read_csv('Bengaluru_House_Data.csv')
        except Exception:
            local_df = None
    else:
        local_df = data

    if local_df is None:
        return []

    sample_properties = []
    target_count = 9

    try:
        # Try to pick some known neighborhoods first (if present)
        if 'location' in local_df.columns:
            vijayanagar_props = local_df[local_df['location'].str.contains('Vijayanagar', case=False, na=False)]
            if len(vijayanagar_props) > 0:
                for _, row in vijayanagar_props.sample(min(2, len(vijayanagar_props))).iterrows():
                    if len(sample_properties) < target_count:
                        r = row.to_dict()
                        prop = {
                            'location': r.get('location', ''),
                            'area_type': r.get('area_type', ''),
                            'size': r.get('size', ''),
                            'total_sqft': r.get('total_sqft', ''),
                            'price': r.get('price', 0),
                            'bath': r.get('bath', 1),
                            'balcony': r.get('balcony', 0),
                            'category': 'Premium' if r.get('price', 0) > 100 else 'Mid-Range' if r.get('price', 0) >= 50 else 'Budget'
                        }
                        sample_properties.append(prop)

            dodda_props = local_df[local_df['location'].str.contains('Dodda Nekkundi', case=False, na=False)]
            if len(dodda_props) > 0:
                for _, row in dodda_props.sample(min(2, len(dodda_props))).iterrows():
                    if len(sample_properties) < target_count:
                        r = row.to_dict()
                        prop = {
                            'location': r.get('location', ''),
                            'area_type': r.get('area_type', ''),
                            'size': r.get('size', ''),
                            'total_sqft': r.get('total_sqft', ''),
                            'price': r.get('price', 0),
                            'bath': r.get('bath', 1),
                            'balcony': r.get('balcony', 0),
                            'category': 'Premium' if r.get('price', 0) > 100 else 'Mid-Range' if r.get('price', 0) >= 50 else 'Budget'
                        }
                        sample_properties.append(prop)
    except Exception:
        pass

    # Fill remaining slots by category-based sampling
    remaining_slots = target_count - len(sample_properties)
    if remaining_slots > 0:
        try:
            premium = local_df[local_df['price'] > 100]
            mid = local_df[(local_df['price'] >= 50) & (local_df['price'] <= 100)]
            budget = local_df[local_df['price'] < 50]

            for df_part in (premium, mid, budget):
                if remaining_slots <= 0:
                    break
                if len(df_part) == 0:
                    continue
                take = min(remaining_slots, max(1, remaining_slots // 3))
                for _, row in df_part.sample(min(take, len(df_part))).iterrows():
                    if len(sample_properties) < target_count:
                        r = row.to_dict()
                        prop = {
                            'location': r.get('location', ''),
                            'area_type': r.get('area_type', ''),
                            'size': r.get('size', ''),
                            'total_sqft': r.get('total_sqft', ''),
                            'price': r.get('price', 0),
                            'bath': r.get('bath', 1),
                            'balcony': r.get('balcony', 0),
                            'category': 'Premium' if r.get('price', 0) > 100 else 'Mid-Range' if r.get('price', 0) >= 50 else 'Budget'
                        }
                        sample_properties.append(prop)
                        remaining_slots -= 1
        except Exception:
            pass

    # Last-resort fill
    while len(sample_properties) < target_count:
        try:
            random_prop = local_df.sample(1).iloc[0]
            r = random_prop.to_dict()
            prop = {
                'location': r.get('location', ''),
                'area_type': r.get('area_type', ''),
                'size': r.get('size', ''),
                'total_sqft': r.get('total_sqft', ''),
                'price': r.get('price', 0),
                'bath': r.get('bath', 1),
                'balcony': r.get('balcony', 0),
                'category': 'Premium' if r.get('price', 0) > 100 else 'Mid-Range' if r.get('price', 0) >= 50 else 'Budget'
            }
            sample_properties.append(prop)
        except Exception:
            break

    return sample_properties[:target_count]


def get_mumbai_sample_properties():
    """Return up to 9 sample property dicts based on the Mumbai dataset (mumbai_df).

    Mirrors `get_sample_properties()` layout but sourced from `mumbai_df` if available.
    Each dict will include keys referenced by `home.html` (location, area_type, size,
    total_sqft, price, bath, balcony, category) to avoid template errors.
    """
    global mumbai_df
    # If no dataset is available, return a sensible set of placeholder Mumbai properties
    if mumbai_df is None:
        placeholder = [
            {'location': 'Andheri West', 'area_type': 'Apartment', 'size': '2 BHK', 'total_sqft': 750, 'price': 125.0, 'bath': 2, 'balcony': 1, 'category': 'Premium', 'image': 'https://images.unsplash.com/photo-1560184897-6f0d04f4f5c9?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Bandra West', 'area_type': 'Apartment', 'size': '3 BHK', 'total_sqft': 1200, 'price': 450.0, 'bath': 3, 'balcony': 2, 'category': 'Premium', 'image': 'https://images.unsplash.com/photo-1570129477492-45c003edd2be?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Dombivali', 'area_type': 'Apartment', 'size': '1 BHK', 'total_sqft': 420, 'price': 35.0, 'bath': 1, 'balcony': 0, 'category': 'Budget', 'image': 'https://images.unsplash.com/photo-1570129477623-3a7ace014b5b?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Thane West', 'area_type': 'Apartment', 'size': '2 BHK', 'total_sqft': 650, 'price': 75.0, 'bath': 2, 'balcony': 1, 'category': 'Mid-Range', 'image': 'https://images.unsplash.com/photo-1592595896551-3e3c9f50d0c1?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Goregaon East', 'area_type': 'Apartment', 'size': '2 BHK', 'total_sqft': 800, 'price': 95.0, 'bath': 2, 'balcony': 1, 'category': 'Mid-Range', 'image': 'https://images.unsplash.com/photo-1580587771525-78b9dba3b914?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Powai', 'area_type': 'Apartment', 'size': '3 BHK', 'total_sqft': 1400, 'price': 280.0, 'bath': 3, 'balcony': 2, 'category': 'Premium', 'image': 'https://images.unsplash.com/photo-1560448204-e02f11c3d0e2?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Kandivali', 'area_type': 'Apartment', 'size': '1 BHK', 'total_sqft': 430, 'price': 48.0, 'bath': 1, 'balcony': 0, 'category': 'Budget', 'image': 'https://images.unsplash.com/photo-1570129477422-cc0b2c3b3f45?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Vikhroli', 'area_type': 'Apartment', 'size': '2 BHK', 'total_sqft': 700, 'price': 82.0, 'bath': 2, 'balcony': 1, 'category': 'Mid-Range', 'image': 'https://images.unsplash.com/photo-1599423300746-b62533397364?auto=format&fit=crop&w=1350&q=80'},
            {'location': 'Chembur', 'area_type': 'Apartment', 'size': '2 BHK', 'total_sqft': 850, 'price': 110.0, 'bath': 2, 'balcony': 1, 'category': 'Mid-Range', 'image': 'https://images.unsplash.com/photo-1542314831-068cd1dbfeeb?auto=format&fit=crop&w=1350&q=80'}
        ]
        return placeholder

    sample_properties = []
    target_count = 9
    try:
        # prefer popular localities
        if 'locality' in mumbai_df.columns:
            popular = mumbai_df['locality'].value_counts().head(5).index.tolist()
            for loc in popular:
                if len(sample_properties) >= target_count:
                    break
                rows = mumbai_df[mumbai_df['locality'] == loc]
                for _, row in rows.sample(min(1, len(rows))).iterrows():
                    r = row.to_dict()
                    # attempt to pick an image by locality, fallback to a default Unsplash
                    img_map = {
                        'Andheri': 'https://images.unsplash.com/photo-1560184897-6f0d04f4f5c9?auto=format&fit=crop&w=1350&q=80',
                        'Bandra': 'https://images.unsplash.com/photo-1570129477492-45c003edd2be?auto=format&fit=crop&w=1350&q=80',
                        'Dombivali': 'https://images.unsplash.com/photo-1570129477623-3a7ace014b5b?auto=format&fit=crop&w=1350&q=80',
                        'Thane': 'https://images.unsplash.com/photo-1592595896551-3e3c9f50d0c1?auto=format&fit=crop&w=1350&q=80',
                        'Powai': 'https://images.unsplash.com/photo-1560448204-e02f11c3d0e2?auto=format&fit=crop&w=1350&q=80',
                        'Goregaon': 'https://images.unsplash.com/photo-1580587771525-78b9dba3b914?auto=format&fit=crop&w=1350&q=80',
                        'Kandivali': 'https://images.unsplash.com/photo-1570129477422-cc0b2c3b3f45?auto=format&fit=crop&w=1350&q=80',
                        'Vikhroli': 'https://images.unsplash.com/photo-1599423300746-b62533397364?auto=format&fit=crop&w=1350&q=80',
                        'Chembur': 'https://images.unsplash.com/photo-1542314831-068cd1dbfeeb?auto=format&fit=crop&w=1350&q=80'
                    }
                    chosen_img = None
                    loc_name = (r.get('locality') or r.get('location') or '')
                    for key, url in img_map.items():
                        if key.lower() in str(loc_name).lower():
                            chosen_img = url
                            break
                    if chosen_img is None:
                        chosen_img = 'https://images.unsplash.com/photo-1560518883-ce09059eeffa?auto=format&fit=crop&w=1350&q=80'
                    prop = {
                        'location': r.get('locality', '') or r.get('location', ''),
                        'area_type': r.get('type', '') or r.get('area_type', ''),
                        'size': r.get('size', '') or r.get('bhk', ''),
                        'total_sqft': r.get('area', '') or r.get('total_sqft', ''),
                        'price': r.get('price', 0),
                        'bath': r.get('bath', 1),
                        'balcony': r.get('balcony', 0),
                        'category': 'Premium' if r.get('price', 0) > 100 else 'Mid-Range' if r.get('price', 0) >= 50 else 'Budget',
                        'image': chosen_img
                    }
                    sample_properties.append(prop)
                    if len(sample_properties) >= target_count:
                        break

        # fill remaining
        remaining = target_count - len(sample_properties)
        if remaining > 0:
            others = mumbai_df.sample(min(remaining, len(mumbai_df)))
            for _, row in others.iterrows():
                if len(sample_properties) >= target_count:
                    break
                r = row.to_dict()
                prop = {
                    'location': r.get('locality', '') or r.get('location', ''),
                    'area_type': r.get('type', '') or r.get('area_type', ''),
                    'size': r.get('size', '') or r.get('bhk', ''),
                    'total_sqft': r.get('area', '') or r.get('total_sqft', ''),
                    'price': r.get('price', 0),
                    'bath': r.get('bath', 1),
                    'balcony': r.get('balcony', 0),
                    'category': 'Premium' if r.get('price', 0) > 100 else 'Mid-Range' if r.get('price', 0) >= 50 else 'Budget'
                }
                sample_properties.append(prop)
    except Exception:
        pass

    return sample_properties[:target_count]


def load_model_and_data():
    """Load Bengaluru models and dataset into globals used by the app.

    This is defensive: it will set globals to safe defaults if artifacts are missing.
    """
    global models, scaler, label_encoders, bengaluru_feature_cols, data
    models = {}
    scaler = None
    label_encoders = {}
    bengaluru_feature_cols = ['total_sqft', 'bath', 'balcony', 'bedrooms', 'is_ready_to_move', 'location_frequency', 'area_type_encoded', 'location_encoded']

    # Load Bengaluru dataset
    try:
        data = pd.read_csv('Bengaluru_House_Data.csv')
    except Exception:
        data = None

    # Load model artifact if available
    model_path = os.path.join('models', 'bengaluru_models.pkl')
    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                artifacts = pickle.load(f)
            models = artifacts.get('models', {}) or {}
            scaler = artifacts.get('scaler')
            label_encoders = artifacts.get('label_encoders', {}) or {}
            bengaluru_feature_cols = artifacts.get('feature_cols', bengaluru_feature_cols) or bengaluru_feature_cols
            print('Loaded Bengaluru artifacts:', list(models.keys()))
        except Exception as e:
            print('Failed to load Bengaluru artifacts:', e)
    else:
        print('No Bengaluru artifact found at', model_path)



def load_mumbai_artifacts():
    """Load Mumbai trained artifacts (models, scaler, encoders) saved by train.py"""
    global mumbai_models, mumbai_scaler, mumbai_label_encoders, mumbai_feature_cols, mumbai_df
    # Load mumbai dataset for dropdowns
    try:
        mumbai_df = pd.read_csv('Mumbai_house_prices.csv')
    except Exception:
        mumbai_df = None

    model_path = os.path.join('models', 'mumbai_models.pkl')
    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                artifacts = pickle.load(f)
            mumbai_models = artifacts.get('models', {})
            mumbai_scaler = artifacts.get('scaler')
            mumbai_label_encoders = artifacts.get('label_encoders', {})
            mumbai_feature_cols = artifacts.get('feature_cols', [])
            print('Mumbai artifacts loaded:', list(mumbai_models.keys()))
        except Exception as e:
            print('Failed to load Mumbai artifacts:', e)
    else:
        print('No Mumbai artifacts found at', model_path)


@app.template_filter('format_lakhs')
def format_lakhs(value):
    """Format a numeric value (assumed in lakhs) into a compact human string.

    Examples:
      12.0 -> '12'
      12.50 -> '12.5'
      0.75 -> '0.75'
    """
    try:
        v = float(value)
    except Exception:
        return value
    # Use at most 2 decimal places, but strip trailing zeros
    s = f"{v:.2f}".rstrip('0').rstrip('.')
    return s

@app.route('/')
def index():
    """Landing page with animated title"""
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        # If the DB models are not available, avoid querying and provide a helpful message
        if User is None:
            flash('Login is disabled because database models are not configured. Use the test client or enable DB.', 'error')
            return render_template('login.html')

        user = User.query.filter_by(email=email).first()
        if user and user.password == password:
            session['user'] = user.email
            session['username'] = user.name
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password!', 'error')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Signup page"""
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
        else:
            if User is None:
                flash('Signup is disabled because database models are not configured.', 'error')
                return render_template('signup.html')

            if User.query.filter_by(email=email).first():
                flash('Email already registered!', 'error')
            else:
                new_user = User(name=name, email=email, password=password)
                db.session.add(new_user)
                db.session.commit()
                flash('Registration successful! Please login.', 'success')
                return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/logout')
def logout():
    """Logout user"""
    session.pop('user', None)
    session.pop('username', None)
    flash('Logged out successfully!', 'success')
    return redirect(url_for('index'))

@app.route('/home')
def home():
    """Home page with sample properties"""
    if 'user' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    sample_properties = get_sample_properties()
    mumbai_properties = get_mumbai_sample_properties()
    # Ensure Mumbai dataset is available for stats (do NOT load artifacts here).
    try:
        if mumbai_df is None:
            try:
                _temp = pd.read_csv('Mumbai_house_prices.csv')
                # keep mumbai_df as-is (don't assign to global) to avoid loading artifacts
            except Exception:
                pass
    except Exception:
        pass

    # Compute simple dataset comparison stats for Bengaluru and Mumbai
    def compute_summary(df, city_name):
        if df is None:
            return {
                'record_count': None,
                'median_price': None,
                'unique_locations': None,
                'avg_total_sqft': None
            }
        # record count
        rc = int(len(df))
        # median price (handle various column names)
        med_price = None
        for col in ('price', 'Price', 'total_price'):
            if col in df.columns:
                try:
                    med_price = float(pd.to_numeric(df[col], errors='coerce').median())
                    break
                except Exception:
                    med_price = None
        # unique locations - try common names
        uniq_loc = None
        for loc_col in ('location', 'locality', 'Location'):
            if loc_col in df.columns:
                try:
                    uniq_loc = int(df[loc_col].dropna().astype(str).nunique())
                    break
                except Exception:
                    uniq_loc = None
        # avg total sqft - try common sqft/area columns
        avg_sqft = None
        for sqft_col in ('total_sqft', 'area', 'Total_Sqft'):
            if sqft_col in df.columns:
                try:
                    vals = pd.to_numeric(df[sqft_col], errors='coerce')
                    if vals.dropna().size > 0:
                        avg_sqft = float(vals.dropna().mean())
                        break
                except Exception:
                    avg_sqft = None

        return {
            'record_count': rc,
            'median_price': med_price,
            'unique_locations': uniq_loc,
            'avg_total_sqft': avg_sqft
        }

    bengaluru_stats = compute_summary(data, 'Bengaluru')
    mumbai_stats = compute_summary(mumbai_df, 'Mumbai')
    dataset_comparison = {'Bengaluru': bengaluru_stats, 'Mumbai': mumbai_stats}
    return render_template('home.html', 
                         username=session.get('username', 'User'),
                         properties=sample_properties,
                         mumbai_properties=mumbai_properties,
                         dataset_comparison=dataset_comparison)

@app.route('/predict', methods=['GET', 'POST'])
def predict_page():
    """Prediction page"""
    if 'user' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    # Prepare defaults so template rendering won't fail if variables are referenced
    area_types = []
    locations = []

    if request.method == 'GET':
        # Defensive: Ensure data and Bengaluru artifacts are loaded
        if data is None:
            # try lazy load of bengaluru data and artifacts
            load_model_and_data()
        if data is None:
            flash('Data not loaded. Please restart the app.', 'error')
            return redirect(url_for('login'))
        # Get unique values for dropdowns - Fix sorting issue with mixed data types
        try:
            area_types = sorted(data['area_type'].unique().tolist())
        except Exception:
            area_types = []
        
        # Handle location sorting with mixed data types
        try:
            locations = data['location'].unique().tolist()
            # Filter out any non-string values and sort
            locations = sorted([str(loc) for loc in locations if pd.notna(loc) and str(loc).strip()])
        except Exception:
            locations = []

        return render_template('predict.html', 
                     username=session.get('username', 'User'),
                     area_types=area_types, 
                     locations=locations)

    # POST: Handle prediction submission
    try:
        # Defensive: Ensure data is loaded
        if data is None:
            # attempt lazy load
            load_model_and_data()
        if data is None:
            flash('Data not loaded. Please restart the app.', 'error')
            return redirect(url_for('login'))
        # Ensure Bengaluru models are loaded before predicting
        if not models:
            load_model_and_data()
        print('DEBUG: /predict using Bengaluru artifacts:', list(models.keys()))
        # Get form data (Bengaluru flow)
        area_type = request.form.get('area_type') or request.form.get('areaType')
        location = request.form.get('location') or request.form.get('locality')
        size = request.form.get('size') or request.form.get('bhk')
        # Some forms may send different names; try safe conversions
        try:
            total_sqft = float(request.form.get('total_sqft') or request.form.get('area') or 0)
        except Exception:
            total_sqft = 0.0
        try:
            bath = int(request.form.get('bath') or 0)
        except Exception:
            bath = 1
        try:
            balcony = int(request.form.get('balcony') or 0)
        except Exception:
            balcony = 0
        availability = request.form.get('availability') or request.form.get('status') or ''
        
        # Preprocess the input
        def extract_bedrooms(size_str):
            if not size_str:
                return 2
            if 'BHK' in size_str:
                try:
                    return int(size_str.split()[0])
                except Exception:
                    return 2
            elif 'Bedroom' in size_str:
                try:
                    return int(size_str.split()[0])
                except Exception:
                    return 2
            elif 'RK' in size_str:
                return 1
            try:
                return int(float(size_str))
            except Exception:
                return 2
        
        bedrooms = extract_bedrooms(size)
        is_ready_to_move = 1 if availability and 'Ready' in availability else 0
        
        # Encode categorical variables where possible; if encoders are missing we'll continue
        # and later fall back to a simple median-based baseline if no trained models exist.
        try:
            area_type_encoded = label_encoders['area_type'].transform([area_type])[0] if label_encoders and 'area_type' in label_encoders else 0
        except Exception:
            area_type_encoded = 0
        try:
            location_encoded = label_encoders['location'].transform([location])[0] if label_encoders and 'location' in label_encoders else 0
        except Exception:
            location_encoded = 0

        # Get location frequency
        try:
            location_counts = data['location'].value_counts()
            location_frequency = location_counts.get(location, 1)
        except Exception:
            location_frequency = 1

        # Build a feature dict first, then order by `bengaluru_feature_cols` so the
        # input matches how the models were trained and how the saved scaler expects inputs.
        feature_values = {
            'total_sqft': float(total_sqft),
            'bath': int(bath),
            'balcony': int(balcony),
            'bedrooms': int(bedrooms),
            'is_ready_to_move': int(is_ready_to_move),
            'location_frequency': int(location_frequency),
            'area_type_encoded': int(area_type_encoded) if area_type_encoded is not None else 0,
            'location_encoded': int(location_encoded) if location_encoded is not None else 0
        }

        # Ensure we use the feature column order from the loaded artifacts (fallback to defaults)
        try:
            cols = bengaluru_feature_cols if bengaluru_feature_cols else ['total_sqft', 'bath', 'balcony', 'bedrooms', 'is_ready_to_move', 'location_frequency', 'area_type_encoded', 'location_encoded']
        except Exception:
            cols = ['total_sqft', 'bath', 'balcony', 'bedrooms', 'is_ready_to_move', 'location_frequency', 'area_type_encoded', 'location_encoded']

        features_np = np.array([[feature_values.get(c, 0) for c in cols]])

        # Predict with all models
        results = {}
        model_metrics = {}
        r2_scores = []
        rmse_scores = []
    # features_np already constructed above from artifact feature order
        import traceback as _tb
        for name, mdl in models.items():
            try:
                # Linear Regression and ANN models were trained on scaled features
                if name == 'Linear Regression' or name.lower().startswith('ann'):
                    if scaler is not None:
                        X_in = scaler.transform(features_np)
                    else:
                        print('ERROR: scaler missing when predicting for', name)
                        raise RuntimeError('Scaler not loaded')
                else:
                    # tree-based and many sklearn models were trained on raw X.values
                    X_in = features_np

                # Some models (xgboost) are tolerant of numpy arrays; ensure 2D input
                pred = mdl.predict(X_in)
                # sklearn predict returns array-like
                pred_val = float(pred[0]) if hasattr(pred, '__len__') else float(pred)
                results[name] = round(pred_val, 2)
                # Metrics (best-effort)
                if hasattr(mdl, '__dict__') and 'X' in mdl.__dict__ and 'y' in mdl.__dict__:
                    X_train = mdl.X
                    y_train = mdl.y
                    r2 = mdl.score(X_train, y_train)
                    y_pred = mdl.predict(X_train)
                    from sklearn.metrics import mean_squared_error
                    rmse = np.sqrt(mean_squared_error(y_train, y_pred))
                else:
                    r2 = 0
                    rmse = 0
                r2_scores.append(r2)
                rmse_scores.append(rmse)
                model_metrics[name] = {'r2': r2, 'rmse': rmse}
            except Exception as _e:
                # Log the error so we can diagnose why a model failed to predict
                print(f'Prediction error for model {name}:', _e)
                _tb.print_exc()
                continue

        # If no trained models produced results, ask user to train models instead
        if not results:
            flash('No trained models available to predict. Please train models (run training) and try again.', 'error')
            return redirect(url_for('predict_page'))
        # Compute area and overall medians from dataset for display (optional)
        area_median = None
        overall_median = None
        try:
            if data is not None and 'price' in data.columns:
                overall_median = float(pd.to_numeric(data['price'], errors='coerce').median())
            # area median: try location + area_type then area_type only
            if data is not None:
                df_loc = None
                try:
                    if location and area_type and 'location' in data.columns and 'area_type' in data.columns:
                        df_loc = data[(data['location'] == location) & (data['area_type'] == area_type)]
                    if df_loc is None or len(df_loc) == 0:
                        if area_type and 'area_type' in data.columns:
                            df_loc = data[data['area_type'] == area_type]
                except Exception:
                    df_loc = None
                if df_loc is not None and len(df_loc) > 0 and 'price' in df_loc.columns:
                    area_median = float(pd.to_numeric(df_loc['price'], errors='coerce').median())
        except Exception:
            area_median = None
            overall_median = overall_median

        mean_prediction = np.mean(list(results.values()))
        # Prefer the model with lowest training RMSE when available (recorded in model_metrics).
        best_model = None
        try:
            # Collect valid RMSE entries (positive numbers)
            valid_rmse = {m: model_metrics[m]['rmse'] for m in model_metrics if model_metrics.get(m, {}).get('rmse') not in (None, 0)}
            if valid_rmse:
                # choose model with smallest RMSE
                best_model = min(valid_rmse, key=lambda k: valid_rmse[k])
            else:
                best_model = min(results, key=lambda k: abs(results[k] - mean_prediction))
        except Exception:
            best_model = min(results, key=lambda k: abs(results[k] - mean_prediction))

        # --- Generate Graphs (same visuals as before) ---
        import os
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
        os.makedirs('static', exist_ok=True)

        # 1. Model vs. Predicted Price
        plt.figure(figsize=(7,5))
        bars = plt.bar(list(results.keys()), list(results.values()), color=[('green' if k==best_model else 'skyblue') for k in results.keys()])
        plt.title('Model vs. Predicted Price')
        plt.ylabel('Predicted Price (Lakhs)')
        plt.xlabel('Model')
        plt.xticks(rotation=15)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 2, f'{yval:.2f}', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        price_chart = os.path.join('static', 'bengaluru_model_pred_price.png')
        plt.savefig(price_chart)
        plt.close()

        # Pie chart
        plt.figure(figsize=(6,6))
        prices = list(results.values())
        labels = list(results.keys())
        pie_colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2']
        plt.pie(prices, labels=labels, autopct='%1.1f%%', startangle=140, colors=pie_colors[:len(prices)])
        plt.tight_layout()
        pie_chart = os.path.join('static', 'bengaluru_model_pie.png')
        plt.savefig(pie_chart)
        plt.close()

        # Consensus
        plt.figure(figsize=(7,5))
        mean_pred = mean_prediction
        diffs = [abs(p - mean_pred) for p in prices]
        plt.barh(labels, diffs, color='coral')
        plt.xlabel('Absolute Difference from Mean (Lakhs)')
        plt.title('Model Consensus (Lower is More Stable)')
        for i, v in enumerate(diffs):
            plt.text(v + 1, i, f'{v:.2f}', va='center', fontsize=10)
        plt.tight_layout()
        consensus_chart = os.path.join('static', 'bengaluru_model_consensus.png')
        plt.savefig(consensus_chart)
        plt.close()

        chart_files = [os.path.basename(price_chart), os.path.basename(pie_chart), os.path.basename(consensus_chart)]

        # SHAP explainability (generate only for the best-performing model)
        shap_charts_by_model = {}
        try:
            features_np_shap = features_np
            # Only generate explainability for the chosen best_model
            if best_model in models:
                shap = get_shap()
                if shap is None:
                    raise RuntimeError('SHAP not available')
                mdl = models[best_model]
                feature_names = cols
                model_charts = []

                # Prepare a small background dataset for KernelExplainer when needed
                try:
                    if data is not None and len(data) > 0:
                        # use the same feature columns as training
                        bg_df = data[feature_names].dropna()
                        if len(bg_df) > 50:
                            bg_df = bg_df.sample(50)
                        background = bg_df.values
                    else:
                        background = np.zeros((1, len(feature_names)))
                except Exception:
                    background = np.zeros((1, len(feature_names)))

                # Predictor wrapper: accepts numpy array X and returns predictions
                def _predict_wrapper(X_in):
                    X_arr = np.array(X_in)
                    try:
                        if best_model == 'Linear Regression' or best_model.lower().startswith('ann'):
                            if scaler is not None:
                                return mdl.predict(scaler.transform(X_arr))
                            else:
                                return mdl.predict(X_arr)
                        else:
                            return mdl.predict(X_arr)
                    except Exception:
                        # Last-resort: call predict row-wise
                        out = []
                        for row in X_arr:
                            try:
                                out.append(float(mdl.predict(row.reshape(1, -1))[0]))
                            except Exception:
                                out.append(0.0)
                        return np.array(out)

                # Prefer TreeExplainer for tree models
                if best_model in ['Random Forest', 'Gradient Boosting', 'XGBoost'] and hasattr(shap, 'TreeExplainer'):
                    explainer = shap.TreeExplainer(mdl)
                    try:
                        shap_values = explainer.shap_values(features_np_shap, check_additivity=False)
                    except Exception:
                        shap_values = explainer.shap_values(features_np_shap) if hasattr(explainer, 'shap_values') else None
                    exp_val = getattr(explainer, 'expected_value', None)
                else:
                    # Use KernelExplainer for linear/ANN/other models
                    try:
                        explainer = shap.KernelExplainer(_predict_wrapper, background)
                        shap_values = explainer.shap_values(features_np_shap)
                        exp_val = getattr(explainer, 'expected_value', None)
                    except Exception:
                        shap_values = None
                        exp_val = None

                if shap_values is not None:
                    sv = shap_values[0] if isinstance(shap_values, (list, tuple)) else shap_values
                    try:
                        plt.figure(figsize=(8, 3))
                        # force_plot can accept expected value and shap values
                        shap.force_plot(exp_val, sv[0], features_np_shap[0], feature_names=feature_names, matplotlib=True, show=False)
                        shap_chart = os.path.join('static', f"bengaluru_shap_force_{best_model.replace(' ', '_').lower()}.png")
                        plt.savefig(shap_chart, bbox_inches='tight')
                        model_charts.append(os.path.basename(shap_chart))
                    finally:
                        plt.close()
                    try:
                        plt.figure(figsize=(8, 5))
                        # waterfall plotting helper (use legacy if available)
                        try:
                            shap.plots._waterfall.waterfall_legacy(exp_val if exp_val is not None else 0, sv[0], features_np_shap[0], feature_names=feature_names, show=False)
                        except Exception:
                            # fallback to newer API if available
                            try:
                                shap.plots.waterfall(sv[0], max_display=len(feature_names))
                            except Exception:
                                pass
                        waterfall_chart = os.path.join('static', f"bengaluru_shap_waterfall_{best_model.replace(' ', '_').lower()}.png")
                        plt.savefig(waterfall_chart, bbox_inches='tight')
                        model_charts.append(os.path.basename(waterfall_chart))
                    finally:
                        plt.close()

                shap_charts_by_model[best_model] = model_charts
        except Exception as _sh:
            print('Bengaluru SHAP generation error:', _sh)
            shap_charts_by_model = {}

        # Save prediction to DB (best-effort)
        try:
            user_email = session.get('user')
            user = User.query.filter_by(email=user_email).first() if user_email else None
            if user:
                input_data = json.dumps({
                    'area_type': area_type,
                    'location': location,
                    'size': size,
                    'total_sqft': float(total_sqft),
                    'bath': int(bath),
                    'balcony': int(balcony),
                    'availability': availability
                })
                prediction_results = json.dumps({k: float(v) for k, v in results.items()})
                explanation = f"Predicted by ensemble; mean {mean_prediction:.2f}"
                new_pred = Prediction(user_id=user.id, input_data=input_data, prediction_result=prediction_results, explanation=explanation)
                db.session.add(new_pred)
                db.session.commit()
        except Exception:
            pass

        # Limit the number of chart files and shap charts returned to the template
        chart_files = chart_files[:5]
        for k in shap_charts_by_model:
            shap_charts_by_model[k] = shap_charts_by_model[k][:5]

        # If SHAP generation produced nothing, create a small placeholder PNG so the UI shows a clear message
        try:
            if not shap_charts_by_model:
                os.makedirs('static', exist_ok=True)
                placeholder_path = os.path.join('static', 'shap_unavailable.png')
                if not os.path.exists(placeholder_path):
                    try:
                        plt.figure(figsize=(8,2))
                        plt.text(0.5, 0.5, 'SHAP explanation unavailable', ha='center', va='center', fontsize=16)
                        plt.axis('off')
                        plt.tight_layout()
                        plt.savefig(placeholder_path, bbox_inches='tight', dpi=150)
                        plt.close()
                    except Exception:
                        try:
                            # fallback: write an empty file to avoid missing asset errors
                            open(placeholder_path, 'wb').close()
                        except Exception:
                            pass
                shap_charts_by_model = {best_model: [os.path.basename(placeholder_path)]}
        except Exception:
            pass

        return render_template('predict.html', 
                             username=session.get('username', 'User'),
                             area_types=sorted(data['area_type'].unique().tolist()) if data is not None and 'area_type' in data.columns else area_types,
                             locations=sorted([str(loc) for loc in data['location'].unique().tolist() if pd.notna(loc) and str(loc).strip()]) if data is not None and 'location' in data.columns else locations,
                             prediction_stats={
                                 'results': results,
                                 'mean_prediction': mean_prediction,
                                 'best_model': best_model,
                                 'chart_files': [os.path.basename(f) for f in chart_files],
                                 'shap_charts_by_model': shap_charts_by_model,
                                 'explainable_ai_text': f"Best model: {best_model} (mean {mean_prediction:.2f})"
                             })
    except Exception as e:
        # Log full traceback for debugging during test runs
        import traceback
        print('Prediction error in /predict POST:', e)
        traceback.print_exc()
        flash(f'Prediction error: {str(e)}', 'error')
        return redirect(url_for('predict_page'))


@app.route('/predict_mumbai', methods=['GET', 'POST'])
def predict_mumbai():
    """Prediction page for Mumbai models"""
    if 'user' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))

    # Lazy-load mumbai artifacts
    if not mumbai_models:
        load_mumbai_artifacts()
    print('DEBUG: /predict_mumbai using Mumbai artifacts:', list(mumbai_models.keys()))

    # For GET, render the form; attempt to provide some location/type suggestions
    if request.method == 'GET':
        area_types = []
        locations = []
        if mumbai_df is not None:
            if 'type' in mumbai_df.columns:
                area_types = sorted(mumbai_df['type'].dropna().unique().tolist())
            if 'locality' in mumbai_df.columns:
                locations = sorted(mumbai_df['locality'].dropna().unique().tolist())
        # prepare locality median area map and balcony median for client-side preview
        locality_stats = {}
        balcony_median = 0
        try:
            if mumbai_df is not None and 'area' in mumbai_df.columns and 'locality' in mumbai_df.columns:
                grp = pd.to_numeric(mumbai_df['area'], errors='coerce')
                for loc, group in mumbai_df.groupby('locality'):
                    med = pd.to_numeric(group['area'], errors='coerce').median()
                    if not np.isnan(med):
                        locality_stats[loc] = float(med)
            if mumbai_df is not None and 'balcony' in mumbai_df.columns:
                bal_med = pd.to_numeric(mumbai_df['balcony'], errors='coerce').median()
                if not np.isnan(bal_med):
                    balcony_median = int(bal_med)
        except Exception:
            locality_stats = {}
            balcony_median = 0
        return render_template('predict_mumbai.html', username=session.get('username', 'User'), area_types=area_types, locations=locations, locality_stats=locality_stats, balcony_median=balcony_median)

    # POST: collect inputs and predict
    try:
        bhk = request.form.get('bhk')
        area_type = request.form.get('type')
        locality = request.form.get('locality')
        # UI no longer provides total_sqft, bath, balcony — estimate them
        status = request.form.get('status')
        age = request.form.get('age')

        # Estimate total_sqft: try locality median then bhk-based heuristic
        total_sqft = None
        try:
            if mumbai_df is not None and 'area' in mumbai_df.columns and locality:
                med = pd.to_numeric(mumbai_df[mumbai_df['locality'] == locality]['area'], errors='coerce').median()
                if not np.isnan(med):
                    total_sqft = float(med)
        except Exception:
            total_sqft = None
        if total_sqft is None:
            # fallback: typical sqft per bhk heuristic
            try:
                sqft_per_bhk = 500
                total_sqft = int(float(bhk) * sqft_per_bhk) if bhk else sqft_per_bhk * 2
            except Exception:
                total_sqft = 1000

        # Estimate bath and balcony
        try:
            bath = int(round(float(bhk) * 0.7)) if bhk else 1
        except Exception:
            bath = 1
        # balcony: try dataset median
        balcony = 0
        try:
            if mumbai_df is not None and 'balcony' in mumbai_df.columns:
                bal_med = pd.to_numeric(mumbai_df['balcony'], errors='coerce').median()
                if not np.isnan(bal_med):
                    balcony = int(bal_med)
        except Exception:
            balcony = 0

        # Build feature vector consistent with mumbai_feature_cols
        features = {}
        features['total_sqft'] = total_sqft
        features['bath'] = int(float(bath)) if bath not in (None, '', 'None') else 1
        features['balcony'] = int(float(balcony)) if balcony not in (None, '', 'None') else 0
        # bedrooms from bhk
        try:
            features['bedrooms'] = int(float(bhk))
        except Exception:
            features['bedrooms'] = 2
        features['is_ready_to_move'] = 1 if status and 'Ready' in status else 0
        # location frequency - simple fallback to 1
        if mumbai_df is not None and 'locality' in mumbai_df.columns and locality:
            loc_counts = mumbai_df['locality'].value_counts()
            features['location_frequency'] = int(loc_counts.get(locality, 1))
        else:
            features['location_frequency'] = 1

        # area_type and location encodings
        # If label encoders exist, encode; otherwise use 0. We populate both
        # '..._enc' and '..._encoded' variants because training scripts historically
        # used names like 'area_type_enc' / 'location_enc' while other parts use
        # 'area_type_encoded' / 'location_encoded'. Keeping both ensures feature
        # names align with saved artifact `mumbai_feature_cols`.
        area_enc_val = 0
        if 'area_type' in mumbai_label_encoders and area_type:
            try:
                area_enc_val = int(mumbai_label_encoders['area_type'].transform([area_type])[0])
            except Exception:
                area_enc_val = 0
        elif area_type:
            area_enc_val = abs(hash(area_type)) % 1000
        features['area_type_encoded'] = area_enc_val
        features['area_type_enc'] = area_enc_val

        loc_enc_val = 0
        if 'location' in mumbai_label_encoders and locality:
            try:
                loc_enc_val = int(mumbai_label_encoders['location'].transform([locality])[0])
            except Exception:
                loc_enc_val = 0
        elif locality:
            loc_enc_val = abs(hash(locality)) % 10000
        features['location_encoded'] = loc_enc_val
        features['location_enc'] = loc_enc_val

        # also create area_enc (some trainers use 'area_enc')
        if 'area' in mumbai_label_encoders and area_type:
            try:
                area_other = int(mumbai_label_encoders['area'].transform([area_type])[0])
            except Exception:
                area_other = 0
        else:
            area_other = 0
        features['area_enc'] = area_other
        features['area_encoded'] = area_other

        # Construct DataFrame with correct feature order
        input_df = pd.DataFrame([features])
        # Ensure columns match mumbai_feature_cols
        for col in mumbai_feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0

        # Get predictions from each model
        predictions = {}
        if mumbai_models:
            # Build the raw input matrix in the expected feature order
            X_raw = input_df[mumbai_feature_cols].to_numpy()
            for name, model in mumbai_models.items():
                try:
                    # Decide whether to scale inputs: Linear Regression and ANN
                    # models were trained on scaled features (scaler saved in artifacts).
                    use_scaler = False
                    if name == 'Linear Regression' or name.lower().startswith('ann') or name.lower().startswith('ann_'):
                        use_scaler = True

                    if use_scaler:
                        if mumbai_scaler is not None:
                            X_in = mumbai_scaler.transform(X_raw)
                        else:
                            # fallback to raw if scaler missing but log warning
                            print('Warning: mumbai_scaler missing, using raw features for', name)
                            X_in = X_raw
                    else:
                        X_in = X_raw

                    # Keras models may expose a `predict` that returns array-like
                    pred_raw = model.predict(X_in)
                    # Normalize prediction extraction for sklearn and Keras
                    try:
                        pred_val = float(pred_raw[0]) if hasattr(pred_raw, '__len__') else float(pred_raw)
                    except Exception:
                        # handle nested arrays like [[val]]
                        pred_val = float(np.array(pred_raw).ravel()[0])
                    predictions[name] = pred_val
                except Exception as _e:
                    print(f'Mumbai prediction error for model {name}:', _e)
                    continue

        if not predictions:
            flash('No Mumbai models available to predict.', 'error')
            return redirect(url_for('predict_mumbai'))

        # Aggregate predictions and compute statistics
        import numpy as _np
        vals = list(predictions.values())
        mean_pred = float(_np.mean(vals))
        # Compute per-model RMSE if training data is embedded in model (best-effort)
        model_metrics_mumbai = {}
        from sklearn.metrics import mean_squared_error
        for name, mdl in mumbai_models.items():
            try:
                if hasattr(mdl, '__dict__') and 'X' in mdl.__dict__ and 'y' in mdl.__dict__:
                    X_train = mdl.X
                    y_train = mdl.y
                    y_pred = mdl.predict(X_train)
                    rmse = float(np.sqrt(mean_squared_error(y_train, y_pred)))
                else:
                    rmse = None
                model_metrics_mumbai[name] = {'rmse': rmse}
            except Exception:
                model_metrics_mumbai[name] = {'rmse': None}

        # Prefer lowest RMSE if available, otherwise use consensus (closest to mean)
        try:
            valid_rmse_m = {m: v['rmse'] for m, v in model_metrics_mumbai.items() if v.get('rmse') not in (None, 0)}
            if valid_rmse_m:
                most_stable = min(valid_rmse_m, key=lambda k: valid_rmse_m[k])
            else:
                most_stable = min(predictions.keys(), key=lambda k: abs(predictions[k] - mean_pred))
        except Exception:
            most_stable = min(predictions.keys(), key=lambda k: abs(predictions[k] - mean_pred))

        # Generate charts (save under static/) — Model vs Predicted Price, Pie, Consensus
        import matplotlib.pyplot as plt
        import os
        os.makedirs('static', exist_ok=True)
        # 1 Model vs Predicted Price
        plt.figure(figsize=(7,5))
        bars = plt.bar(list(predictions.keys()), list(predictions.values()), color=[('green' if k==most_stable else 'skyblue') for k in predictions.keys()])
        plt.title('Model vs. Predicted Price (Mumbai)')
        plt.ylabel('Predicted Price (Lakhs)')
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.2f}', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        price_chart = os.path.join('static', 'mumbai_model_pred_price.png')
        plt.savefig(price_chart)
        plt.close()

        # Pie chart
        plt.figure(figsize=(6,6))
        labels = list(predictions.keys())
        prices = list(predictions.values())
        plt.pie(prices, labels=labels, autopct='%1.1f%%', startangle=140)
        pie_chart = os.path.join('static', 'mumbai_model_pie.png')
        plt.savefig(pie_chart)
        plt.close()

        # Consensus bar (distance from mean)
        plt.figure(figsize=(7,5))
        diffs = [abs(p - mean_pred) for p in prices]
        plt.barh(labels, diffs, color='coral')
        plt.xlabel('Absolute Difference from Mean (Lakhs)')
        plt.title('Model Consensus (Mumbai)')
        for i, v in enumerate(diffs):
            plt.text(v + 0.1, i, f'{v:.2f}', va='center')
        consensus_chart = os.path.join('static', 'mumbai_model_consensus.png')
        plt.tight_layout()
        plt.savefig(consensus_chart)
        plt.close()

        chart_files = [os.path.basename(price_chart), os.path.basename(pie_chart), os.path.basename(consensus_chart)]

        # SHAP explanations — generate only for the best-performing model (most_stable)
        shap_charts_by_model = {}
        feature_names = mumbai_feature_cols
        features_np = input_df[mumbai_feature_cols].to_numpy()
        try:
            if most_stable in mumbai_models:
                shap = get_shap()
                if shap is None:
                    raise RuntimeError('SHAP not available')
                mdl = mumbai_models[most_stable]
                model_charts = []
                # Tree-based models
                if most_stable in ['Random Forest', 'Gradient Boosting', 'XGBoost']:
                    explainer = shap.TreeExplainer(mdl)
                    try:
                        shap_values = explainer.shap_values(features_np, check_additivity=False)
                    except Exception:
                        shap_values = explainer.shap_values(features_np) if hasattr(explainer, 'shap_values') else None
                    exp_val = getattr(explainer, 'expected_value', None)
                    try:
                        if isinstance(exp_val, (list, tuple, np.ndarray)):
                            exp_val = float(np.array(exp_val).ravel()[0])
                        else:
                            exp_val = float(exp_val)
                    except Exception:
                        exp_val = None

                    if shap_values is not None:
                        sv = shap_values[0] if isinstance(shap_values, (list, tuple)) else shap_values
                        try:
                            plt.figure(figsize=(8,3))
                            shap.force_plot(exp_val, sv[0], features_np[0], feature_names=feature_names, matplotlib=True, show=False)
                            fn = os.path.join('static', f'mumbai_shap_force_{most_stable.replace(" ", "_").lower()}.png')
                            plt.savefig(fn, bbox_inches='tight')
                            model_charts.append(os.path.basename(fn))
                        finally:
                            plt.close()
                        try:
                            plt.figure(figsize=(8,5))
                            ev = exp_val if exp_val is not None else float(np.array(getattr(explainer, 'expected_value', 0)).ravel()[0])
                            shap.plots._waterfall.waterfall_legacy(ev, sv[0], features_np[0], feature_names=feature_names, show=False)
                            fn2 = os.path.join('static', f'mumbai_shap_waterfall_{most_stable.replace(" ", "_").lower()}.png')
                            plt.savefig(fn2, bbox_inches='tight')
                            model_charts.append(os.path.basename(fn2))
                        finally:
                            plt.close()
                # Linear Regression or ANN: use KernelExplainer (works for any model but can be slow)
                elif most_stable == 'Linear Regression' or most_stable.lower().startswith('ann'):
                    # Prepare features for explainer and a small background dataset
                    feature_names = mumbai_feature_cols
                    try:
                        if mumbai_df is not None and len(mumbai_df) > 0:
                            bg_df = mumbai_df[feature_names].dropna()
                            if len(bg_df) > 50:
                                bg_df = bg_df.sample(50)
                            background = bg_df.values
                        else:
                            background = np.zeros((1, len(feature_names)))
                    except Exception:
                        background = np.zeros((1, len(feature_names)))

                    # Build predict wrapper that applies scaler when needed
                    def _predict_wrapper(X_in):
                        X_arr = np.array(X_in)
                        try:
                            if most_stable == 'Linear Regression' or most_stable.lower().startswith('ann'):
                                if mumbai_scaler is not None:
                                    return mdl.predict(mumbai_scaler.transform(X_arr))
                                else:
                                    return mdl.predict(X_arr)
                            else:
                                return mdl.predict(X_arr)
                        except Exception:
                            out = []
                            for row in X_arr:
                                try:
                                    out.append(float(mdl.predict(row.reshape(1, -1))[0]))
                                except Exception:
                                    out.append(0.0)
                            return np.array(out)

                    try:
                        # keep background small to limit KernelExplainer cost
                        if hasattr(background, 'shape') and background.shape[0] > 20:
                            background = background[:20]
                        explainer = shap.KernelExplainer(_predict_wrapper, background)
                        # Use the actual instance(s) we want explanations for
                        X_for_expl = input_df[feature_names].values
                        shap_values = explainer.shap_values(X_for_expl)
                        exp_val = getattr(explainer, 'expected_value', None)
                    except Exception as _se:
                        shap_values = None
                        exp_val = None
                        app.logger.exception('SHAP KernelExplainer failed for %s: %s', most_stable, _se)

                    if shap_values is not None:
                        sv = shap_values[0] if isinstance(shap_values, (list, tuple)) else shap_values
                        try:
                            plt.figure(figsize=(8,3))
                            shap.force_plot(exp_val, sv[0], X_for_expl[0], feature_names=feature_names, matplotlib=True, show=False)
                            fn = os.path.join('static', f'mumbai_shap_force_{most_stable.replace(" ", "_").lower()}.png')
                            plt.savefig(fn, bbox_inches='tight')
                            model_charts.append(os.path.basename(fn))
                        finally:
                            plt.close()
                        try:
                            plt.figure(figsize=(8,5))
                            # waterfall plotting helper (use legacy if available)
                            try:
                                shap.plots._waterfall.waterfall_legacy(exp_val if exp_val is not None else 0, sv[0], X_for_expl[0], feature_names=feature_names, show=False)
                            except Exception:
                                try:
                                    shap.plots.waterfall(sv[0], max_display=len(feature_names))
                                except Exception:
                                    pass
                            fn2 = os.path.join('static', f'mumbai_shap_waterfall_{most_stable.replace(" ", "_").lower()}.png')
                            plt.savefig(fn2, bbox_inches='tight')
                            model_charts.append(os.path.basename(fn2))
                        finally:
                            plt.close()

                shap_charts_by_model[most_stable] = model_charts
        except Exception as shap_ex:
            print(f'SHAP error for {most_stable}:', shap_ex)

        # Build prediction_stats payload and render template with results
        prediction_stats = {
            'results': predictions,
            'mean_prediction': mean_pred,
            'best_model': most_stable,
            'chart_files': chart_files,
            'shap_charts_by_model': shap_charts_by_model,
            'explainable_ai_text': f"Average: {mean_pred:.2f} Lakhs — Most stable: {most_stable}"
        }

        # prepare locality_stats and balcony_median for template (same as GET behavior)
        locality_stats = {}
        balcony_median = 0
        try:
            if mumbai_df is not None and 'area' in mumbai_df.columns and 'locality' in mumbai_df.columns:
                for loc, group in mumbai_df.groupby('locality'):
                    med = pd.to_numeric(group['area'], errors='coerce').median()
                    if not np.isnan(med):
                        locality_stats[loc] = float(med)
            if mumbai_df is not None and 'balcony' in mumbai_df.columns:
                bal_med = pd.to_numeric(mumbai_df['balcony'], errors='coerce').median()
                if not np.isnan(bal_med):
                    balcony_median = int(bal_med)
        except Exception:
            locality_stats = {}
            balcony_median = 0

        return render_template('predict_mumbai.html', username=session.get('username', 'User'), area_types=sorted(mumbai_df['type'].dropna().unique().tolist()) if mumbai_df is not None and 'type' in mumbai_df.columns else [], locations=sorted(mumbai_df['locality'].dropna().unique().tolist()) if mumbai_df is not None and 'locality' in mumbai_df.columns else [], prediction_stats=prediction_stats, locality_stats=locality_stats, balcony_median=balcony_median)
    except Exception as e:
        flash('Prediction failed: ' + str(e), 'error')
        return redirect(url_for('predict_mumbai'))
    
    

@app.route('/about')
def about():
    """About page with project information"""
    return render_template('about.html')

if __name__ == '__main__':
    # Initialize database tables
    with app.app_context():
        db.create_all()
    # Load model when starting the app
    # Run the Flask app
    # Disable the reloader on Windows to avoid 'OSError: [WinError 10038]' which
    # can be triggered by the debug reloader creating extra threads/sockets.
    # Enable threaded=True so the development server can handle concurrent
    # requests from multiple browser tabs/pages. Keep use_reloader=False on
    # Windows to avoid issues with the debug reloader and socket handling.
    app.run(debug=True, use_reloader=False, threaded=True, host='0.0.0.0', port=5000)

# NOTE: Do NOT load artifacts eagerly at import/startup. Artifacts are now
# loaded on-demand when a user submits a prediction for Bengaluru or Mumbai.