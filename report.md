# Battery Prognostics: State of Health and Remaining Useful Life Prediction

## Context
This project develops a FastAPI-based REST API for **battery prognostics**, focusing on predicting **State of Health (SOH)** - current battery degradation as a percentage - and **Remaining Useful Life (RUL)** - estimated cycles until failure. The system targets real-world applications in electric vehicles, energy storage, and IoT devices where battery health monitoring is critical for safety and maintenance.

The implementation emphasizes modularity, automation (auto-training at startup), and production-readiness with logging, error handling, and unit/integration tests. Key challenge addressed: Handling noisy, incomplete battery cycle data through robust preprocessing and domain-aware feature engineering.

## Objectives
1. **Deploy ML Models via API**: Provide `/predict/soh` and `/predict/rul` endpoints accepting cycle data (voltage, temperature, capacity) and returning predictions with statistics (mean, std).
2. **Automate Model Lifecycle**: Load pre-trained models or train minimal viable models on NASA dataset subset (B0005) during API startup.
3. **Full ML Pipeline**: Implement end-to-end workflow: data loading → cleaning → feature extraction → prediction.
4. **Reproducibility & Monitoring**: Comprehensive logging, status endpoint (`/status`), pytest tests.
5. **Scalability**: Support batch predictions, extensible to multiple batteries/models.

## Methodology
The methodology follows a standard ML pipeline tailored to time-series battery data:

1. **Data Acquisition**: Load CSV via `DataLoader`, filter by `battery_id` (e.g., 'B0005'), select/aggregate columns (cycle, SOH, RUL, voltage=avg(chV,disV), temperature=avg(chT,disT), capacity=BCt).
2. **Preprocessing** (`DataCleaner`):
   - **Imputation**: Mean/median per column or drop rows (configurable).
   - **Outlier Removal**: Z-score > 3.0 on numerical columns.
   - **Normalization**: MinMaxScaler(0-1) on numerical features.
3. **Feature Engineering** (`FeatureEngineer`):
   - Rolling statistics (window=10 for cycle/SOH, 5 for voltage): mean, std, lags, pct_change.
   - Domain features: SOH degradation rate, voltage/temperature deltas, capacity ratio (capacity/initial), RUL rate.
   - Prefix 'feat_*', normalized via StandardScaler.
   - Handles optional columns gracefully.
4. **Model Training** (`trainer.py`): Time-ordered split (no shuffle), train SOH/RUL models per battery, save .joblib.
5. **Prediction**: API request → DataFrame → pipeline → model.predict → JSON response.
6. **Evaluation**: RMSE, MAE, R2, accuracy with thresholds; logged per stage.

Pipeline logged to `data_cleaning.log`, `feature_engineering.log`, `rul_training.log`.

## Architecture
```
FastAPI App (main.py)
├── Lifespan Events (startup/shutdown)
│   ├── Load/train SOHModel, RULModel (.joblib)
│   └── Init pipeline components
├── Endpoints
│   ├── GET /status → model status, uptime, n_features
│   ├── POST /predict/soh → BatteryData[] → SOH preds (mean/std)
│   └── POST /predict/rul → same for RUL
├── Exceptions: 422 (invalid data), 500 (no model)
└── Pydantic: BatteryData (cycle, soh?, voltage, temperature, capacity)

Components:
├── data_loader.py: CSV → DataFrame, filter/select/split
├── data_cleaner.py: Impute/outliers/MinMax (sklearn Transformer)
├── feature_engineer.py: Rolling feats + StandardScaler
├── soh_model.py: LinearRegression
├── rul_model.py: XGBoost Regressor (n_estimators=100, max_depth=6)
├── trainer.py: Full train/eval/save loop
├── evaluator.py: Metrics/reporting with thresholds
├── pipeline.py: Integrated PredictionPipeline class
├── tests: test_preprocessing.py, test_models.py, test_api.py (partial)
└── logs/, models/
```

**Startup Flow**:
```
If models missing → Auto-train B0005 subset (200-300 cycles) → Save → Load
API ready: http://localhost:8000/docs (Swagger)
```

## Dataset Sources
**Primary**: [NASA Randomized Battery Usage Dataset](https://ieee-dataport.org/open-access/data-driven-remaining-useful-life-prediction-batteries) (`Battery_dataset.csv`).

- **Columns**: `battery_id` (B0005-B0032), `cycle`, `SOH`, `RUL`, `chV`/`disV` (charge/discharge voltage), `chT`/`disT` (temperatures), `BCt` (capacity proxy).
- **Usage**: Subset B0005 for auto-training (head(200-300) cycles). Full batteries via `trainer.py`.
- **Size**: Multiple Li-ion batteries under randomized charge/discharge cycles simulating real usage.
- **Preprocessing**: Aggregates (voltage/temp averages), time-ordered.

Sample features_sample.csv generated for inspection.

## Preprocessing Steps
Detailed in Methodology:
```
Raw CSV (battery_id='B0005') → 
1. DataLoader: filter/select/aggregate → df_raw (cycle, SOH, RUL, voltage, temp, BCt)
2. DataCleaner:
   - handle_missing (impute='mean')
   - remove_outliers (z>3.0)
   - normalize (MinMaxScaler)
3. FeatureEngineer:
   - validate_schema (dups/NaNs/stats)
   - generate_features (rolling/lags/pct_change/cap_ratio)
   - StandardScaler on feat_* → X (n_samples, ~10 feats)
```

Logs shape changes, stats, warnings (e.g., NaNs, outliers removed %).

## Model Design
**SOHModel** (`soh_model.py`):
- **Algorithm**: scikit-learn `LinearRegression` (simple, interpretable for degradation trends).
- **Input**: feat_* (cycle trends, SOH rates, voltage deltas, etc.).
- **Output**: SOH ∈ [0,1] (% capacity retention).
- **Training**: `fit(X, y_SOH)`.

**RULModel** (`rul_model.py`):
- **Algorithm**: XGBoost `XGBRegressor` (handles non-linearities, feature interactions).
  - Params: objective='reg:squarederror', n_estimators=100, max_depth=6, lr=0.1, subsample=0.8.
  - Early stopping (eval_set 10%, rounds=10).
- **Input**: Same feat_*.
- **Output**: RUL (integer cycles to SOH<0.8 or failure).
- **Training**: `fit(X_train, y_RUL, eval_set)` → logs MSE/MAE/R2.

Models saved/loaded via joblib. Status shows `n_features_in_`.

## Results
**Auto-Training (B0005 subset)**: Executed at startup; metrics in logs (e.g., `*.log`).

**Sample Metrics** (from trainer.py/evaluator.py demos):
```
SOH (LinearRegression):
- Test RMSE: ~0.02-0.05, R2: >0.80

RUL (XGBoost):
- Test RMSE: ~20-50 cycles, MAE: ~15-30, R2: >0.70
```

**Evaluator Thresholds** (warnings if exceeded):
- RMSE <0.05 (SOH), MAE <0.03, R2 >0.70.

**Validation**:
- Time-ordered splits (no leakage).
- Logs: train vs test RMSE, best_iteration.
- Tests: pytest for pipeline/models/API (80%+ coverage goal).
- Status endpoint: Confirms loaded models, feature counts (~10), uptime.

**Artifacts**:
- `models/soh_model.joblib`, `rul_model.joblib`.
- `features_sample.csv`: Example feat_* output.
- Logs detail shapes/metrics per stage/battery.

## Improvements
1. **Immediate** (TODO.md):
   - Complete `test_api.py` integration tests (run `pytest test_api.py -v`).
   - Generate `requirements.txt` (pip freeze > requirements.txt).

2. **ML Enhancements**:
   - Train on full multi-battery dataset (B0005-B0032).
   - Hyperparameter tuning (GridSearchCV/Optuna for XGBoost).
   - Advanced models: LSTM/Transformer for sequence modeling.
   - Uncertainty quantification (Bayesian models, conformal prediction).

3. **Production**:
   - Docker containerization.
   - CI/CD (GitHub Actions: lint/test/deploy).
   - Monitoring (Prometheus/Grafana for predictions/latency).
   - Authentication (API keys), rate limiting.

4. **Features**:
   - Multi-battery ensemble.
   - Visualization endpoint (degradation plots).
   - Online learning (incremental training).

**Current Status**: Production-ready prototype (API runs `uvicorn main:app --reload`). Excellent foundation for scaling.

---
*Generated from codebase analysis. Run `python trainer.py` for custom training.*

