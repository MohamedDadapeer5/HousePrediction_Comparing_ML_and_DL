# HousePrediction_Comparing_ML_and_DL

A simple Flask web app and training pipeline that compares classical ML models and a small ANN for house price prediction (Bengaluru and Mumbai datasets). The app supports per-city artifacts, lazy SHAP explainability for the best model, and both ML/ANN model types (Keras if available, sklearn MLP fallback).

---

## What’s in this repo

- `app.py` — Flask application (web UI, prediction endpoints for Bengaluru and Mumbai, lazy model loading, SHAP explainability invoked only for the best model).
- `train.py` — Orchestrator that runs training for both Bengaluru and Mumbai.
- `train_bengaluru.py` / `train_mumbai.py` — City-specific training logic. They save artifacts to `models/<city>_models.pkl` containing:
  - `models` (dict of trained model objects)
  - `scaler` (StandardScaler instance used for scaled models)
  - `label_encoders` (dict of label encoders used for categorical encodings)
  - `feature_cols` (ordered list of features used during training)
- `Bengaluru_House_Data.csv`, `Mumbai_house_prices.csv` — example datasets (should be present in repo root).
- `templates/` and `static/` — Flask templates and static assets used by the UI.
- `test_prediction.py` — lightweight integration-style test that trains small in-memory models and runs sample predictions.


## Prerequisites

- Python 3.8+
- Recommended to use a virtual environment (venv/venvwrapper/conda)

Optional (for best results):
- Git LFS when committing large model artifacts (see below)
- TensorFlow (for Keras ANN). If TensorFlow is not installed, training will fall back to `sklearn.neural_network.MLPRegressor`.


## Install

1. Create and activate a virtual environment (example using venv):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install Python dependencies:

```powershell
pip install -r requirements.txt
```

Note: `requirements.txt` lists the main dependencies (pandas, numpy, scikit-learn, xgboost, flask, shap, matplotlib). If you don't need SHAP or XGBoost you can omit them. TensorFlow is not included in `requirements.txt` because of its large size; install it manually if you want Keras ANN training:

```powershell
pip install tensorflow   # or tensorflow-cpu
```


## Training models

The repository includes `train.py` which trains models for both cities and writes artifacts into `models/`:

- `models/bengaluru_models.pkl`
- `models/mumbai_models.pkl`

Quick training (shorter, good for CI or fast validation):

```powershell
python train.py --quick
```

Full training (longer):

```powershell
python train.py
```

Train a single city directly using the city-specific scripts:

```powershell
python train_bengaluru.py --csv Bengaluru_House_Data.csv --out models/bengaluru_models.pkl
python train_mumbai.py --csv Mumbai_house_prices.csv --out models/mumbai_models.pkl
```

ANN-specific downsampling (new)
--------------------------------
If your Mumbai dataset is large and ANN training is slow, the Mumbai trainer supports an ANN-only downsampling option. Use `--ann-samples N` to train the ANN (Keras or sklearn MLP fallback) on an N-sample subset while keeping other models trained on the full dataset. The downsampling is stratified by target quantiles to preserve the target distribution as much as possible.

Examples (PowerShell):

```powershell
# Train Mumbai models and train the ANN on a downsampled set of 2,000 samples
python train_mumbai.py --csv Mumbai_house_prices.csv --out models/mumbai_models.pkl --ann-samples 2000

# Quick training with ANN downsampling (useful for CI or fast validation)
python train_mumbai.py --csv Mumbai_house_prices.csv --out models/test_mumbai_models.pkl --quick --ann-samples 1000
```

Notes:
- If TensorFlow/Keras is available the trainer will attempt to train `ANN_Keras`; otherwise it falls back to `ANN_MLP` (sklearn's MLPRegressor), and the `--ann-samples` option will apply to the fallback as well.
- Pickle artifacts can be large (ANN or XGBoost). See the Git LFS section below for guidance on storing large artifacts.


## Running the web app (Flask)

1. Make sure you have trained artifacts in `models/` (or skip: the app will still run but prediction endpoints will ask you to train first).

2. Start the Flask app (development mode):

```powershell
python app.py
```

The app starts on port 5000 by default. Open http://127.0.0.1:5000/ in your browser.

Important runtime notes:
- The app lazy-loads artifacts — it will load models for a city when you first call the corresponding prediction endpoint (`/predict` for Bengaluru and `/predict_mumbai` for Mumbai).
- SHAP is imported lazily to avoid startup hangs. If SHAP is not installed, the app continues but explainability will be disabled.


## Testing

A simple integration-style test is provided in `test_prediction.py`. It trains small models in-memory using the Bengaluru dataset and runs sample predictions. Run it with:

```powershell
python test_prediction.py
```

This script is intended for local validation and debugging rather than a unit-test harness.


## Git large files and model artifacts

Model artifacts (files in `models/*.pkl`) can be large and may exceed GitHub's 100MB limit. You should NOT commit large artifacts to the main repository. Two approaches:

1. Use Git LFS (recommended):

```powershell
# install git-lfs (Windows users can use the official installer or choco)
# choco install git-lfs
git lfs install
git lfs track "models/*.pkl"
git add .gitattributes
# re-add the model file(s) so they are stored via LFS
git add -f models/bengaluru_models.pkl
git add -f models/mumbai_models.pkl
git commit -m "Add model artifacts via Git LFS"
git push origin main
```

2. Remove large files from Git history and keep only small artifacts in the repo (useful if you accidentally committed a large file). Tools: BFG Repo-Cleaner, git filter-repo. WARNING: rewriting history is destructive — collaborators will need to re-clone.

If you already attempted to push and received the GH001 error, use either Git LFS or remove the file from history before pushing again. The project `.gitignore` includes `models/*.pkl` to avoid accidental commits in the future.


## Where models and metadata are stored

- Models: `models/<city>_models.pkl` — a Python pickle storing `{'models', 'scaler', 'label_encoders', 'feature_cols'}`.
- Static charts and SHAP images: `static/` — the app writes images here when generating prediction charts or SHAP visualizations. The app writes placeholder SHAP images when explainability isn't available.


## Troubleshooting

- Push rejected due to large file: follow Git LFS instructions above or remove the file from git history.
- SHAP import timeouts/hangs: SHAP is imported lazily. If you still see long imports, install a compatible version of `shap` and ensure `numba` and `llvmlite` are compatible with your Python environment.
- TensorFlow OOM / heavy weight: if you have limited memory, skip Keras training and use `--quick` or install `tensorflow-cpu`.


## Development notes & contributions

- The app is intentionally defensive: feature engineering functions tolerate messy CSV formats and missing columns.
- Best-model selection in the UI prefers models that provide a training RMSE inside the model object, otherwise it picks the model closest to the mean prediction (consensus).
- If you'd like deterministic best-model selection, modify the training scripts to record validation RMSE into the artifacts (e.g., add an `artifacts['metrics']` dict mapping model names to a `val_rmse`). The app can then read artifact metrics instead of probing model internals.


## License

This project is provided as-is for educational purposes. No license file is included; add an appropriate license if you plan to publish or share this repository.


## Contact / Support

If you want me to:
- Convert the README to include step-by-step screenshots or video walkthroughs, say so.
- Set up Git LFS for you and convert the current pickles to LFS (I can run the commands here if you approve).
- Purge the large file from history using BFG (I'll create a local backup branch first and show the exact commands). 

Tell me which option you prefer for handling the large model files and I'll proceed with the safe sequence.
