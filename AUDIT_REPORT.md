# 🔋 Battery Prognostics System - Complete Technical Audit Report

**Date**: April 19, 2026  
**Auditor**: Senior Software Engineer & ML Architect  
**Project**: Battery Health & Remaining Useful Life Prediction API  
**Status**: Production-Ready with Optimizations Recommended

---

## 📋 Executive Summary

This project is a **full-stack machine learning system** for predicting battery health (State of Health - SOH) and remaining useful life (RUL) using the NASA battery dataset. The system features:

- ✅ **Well-architected**: Modular ML pipeline with clear separation of concerns
- ✅ **Production-ready**: FastAPI + Streamlit dashboard with auto-training and fallback models
- ✅ **Comprehensive testing**: pytest unit/integration tests across all modules
- ✅ **Robust error handling**: Logging, validation, exception handling
- ⚠️ **Areas for improvement**: Data leakage risks, model optimization, extended testing

**Overall Grade**: B+ (Good foundation, requires refinements for production scaling)

---

## 1. 🧱 PROJECT ARCHITECTURE

### 1.1 High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    USER INTERFACES                                │
├──────────────────────┬──────────────────┬──────────────────────┤
│  FastAPI Swagger     │  Streamlit       │  Python Scripts      │
│  /docs               │  Dashboard       │  (trainer.py)        │
│  Endpoints           │  Interactive UI  │  (pipeline.py)       │
└──────┬───────────────┴──────┬───────────┴──────────┬───────────┘
       │                      │                      │
       └──────────────────────┼──────────────────────┘
                              │
                    ┌─────────▼────────┐
                    │ ModelManager     │
                    │ (Load/Predict)   │
                    └─────────┬────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
   ┌────▼────┐          ┌────▼────┐          ┌────▼────┐
   │ SOHModel │          │RULModel │          │Pipeline │
   │(Random   │          │(XGBoost)│          │(orchestr)│
   │ Forest)  │          │         │          │          │
   └────┬────┘          └────┬────┘          └────┬─────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
   ┌────▼──────┐      ┌──────▼───────┐      ┌────▼──────┐
   │DataCleaner│      │FeatureEng    │      │DataLoader │
   │(impute,   │      │(feat_*       │      │(CSV→DF)   │
   │normalize) │      │ features)    │      │           │
   └────┬──────┘      └──────┬───────┘      └────┬──────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
                    ┌────────▼──────────┐
                    │ Battery_dataset   │
                    │ .csv              │
                    │ (NASA Data)       │
                    └───────────────────┘
```

### 1.2 Data Flow: Input → Output

```
RAW DATA (Battery_dataset.csv)
  ↓
DataLoader (CSV to DataFrame)
  ├─ filter_battery(ID)
  ├─ select_columns()
  └─ split_train_test()
  ↓
DataCleaner (Data Quality)
  ├─ sanitize_numerics (inf/NaN → valid range)
  ├─ handle_missing (mean/median/drop)
  ├─ remove_outliers (z-score threshold)
  └─ normalize (MinMaxScaler)
  ↓
FeatureEngineer (Feature Creation)
  ├─ validate_schema
  ├─ generate engineered features:
  │  ├─ feat_cycle_trend (rolling avg)
  │  ├─ feat_soh_degradation_rate (pct_change)
  │  ├─ feat_voltage_avg, feat_delta_v
  │  ├─ feat_capacity_ratio, feat_capacity_fade
  │  └─ feat_rul_rate
  └─ normalize (StandardScaler)
  ↓
ML Models
  ├─ SOHModel (RandomForest)
  │  └─ Predicts: 0-100% (battery health)
  └─ RULModel (XGBoost)
     └─ Predicts: cycles (time to failure)
  ↓
API Responses / UI Output
  ├─ FastAPI: JSON predictions + status
  └─ Streamlit: Interactive plots + metrics
```

### 1.3 Component Interaction Map

| Component | Purpose | Inputs | Outputs | Depends On |
|-----------|---------|--------|---------|-----------|
| **DataLoader** | Load and filter CSV data | CSV filepath | Filtered DataFrames | pandas, sklearn |
| **DataCleaner** | Handle missing, outliers, normalize | Raw DataFrame | Cleaned DataFrame | sklearn.preprocessing |
| **FeatureEngineer** | Generate ML-ready features | Cleaned DataFrame | Features DataFrame | pandas, sklearn |
| **SOHModel** | Predict battery health % | Features array | SOH predictions | sklearn.ensemble |
| **RULModel** | Predict remaining useful life | Features array | RUL predictions | xgboost |
| **ModelManager** | Load/cache trained models | Model paths | Model instances | joblib |
| **PredictionPipeline** | Orchestrate full ML workflow | Raw data | Final predictions | All above |
| **Main (FastAPI)** | REST API endpoints | HTTP requests | JSON responses | FastAPI, uvicorn |
| **Dashboard (Streamlit)** | Interactive UI | User input | Plots/metrics | streamlit, plotly |
| **Trainer** | Batch training on dataset | Raw data | Trained models | All above |

### 1.4 Design Patterns Identified

1. **Pipeline Pattern** (PredictionPipeline): Orchestrates sequential transformations
2. **Scikit-learn Estimator API** (DataCleaner, FeatureEngineer): `fit_transform()` / `transform()`
3. **Singleton/Lazy Loading** (LoggingUtility, ModelManager): Cached resource initialization
4. **Dependency Injection**: Models/cleaners passed to pipeline rather than hardcoded
5. **Async Context Manager** (main.py lifespan): FastAPI startup/shutdown lifecycle

---

## 2. ⚙️ TECHNOLOGIES & TOOLS

### 2.1 Core Technologies

| Category | Technology | Version | Purpose |
|----------|-----------|---------|---------|
| **Language** | Python | 3.8+ | Primary language |
| **Web Framework** | FastAPI | 0.104.1 | REST API (async endpoints) |
| **Web Server** | Uvicorn | 0.24.0 | ASGI server for FastAPI |
| **Dashboard** | Streamlit | 1.38.0 | Interactive web UI |
| **Visualization** | Plotly | 5.24.1 | Interactive plots (scatter, line, heatmap) |

### 2.2 Machine Learning Stack

| Library | Version | Purpose | Usage |
|---------|---------|---------|-------|
| **scikit-learn** | 1.3.2 | ML framework | RandomForest, MinMaxScaler, StandardScaler, train_test_split, metrics |
| **XGBoost** | 2.0.3 | Gradient boosting | RULModel (regression), hyperparameters: max_depth=6, learning_rate=0.1 |
| **pandas** | 2.1.4 | Data manipulation | DataFrames, filtering, aggregation, feature engineering |
| **NumPy** | 1.26.4 | Numerical computing | Array operations, statistics, clipping, inf handling |
| **joblib** | 1.3.2 | Model serialization | Saving/loading .joblib model files |

### 2.3 Data Validation & Configuration

| Library | Purpose |
|---------|---------|
| **Pydantic** | Request/response validation (BaseModel), settings management |
| **pydantic-settings** | Environment variable configuration loading |

### 2.4 Testing & Development

| Library | Version | Purpose |
|---------|---------|---------|
| **pytest** | 7.4.3 | Unit/integration testing framework |
| **pytest-asyncio** | 0.21.1 | Async test support for FastAPI |

### 2.5 Logging & Infrastructure

| Component | Purpose |
|-----------|---------|
| **Python logging** | File + console handlers with rotation |
| **pathlib** | Cross-platform path handling |

### 2.6 Role of Each Technology

- **FastAPI**: Provides modern, async REST API with auto-documentation (/docs)
- **Streamlit**: Quick interactive UI without frontend code
- **Plotly**: Interactive visualizations for exploratory analysis
- **Scikit-learn**: Trusted ML algorithms with consistent API
- **XGBoost**: State-of-the-art gradient boosting for RUL (time-series regression)
- **Pydantic**: Type-safe request validation and settings management
- **joblib**: Efficient serialization for large numpy arrays in models

---

## 3. 📁 FILE-BY-FILE BREAKDOWN

### 3.1 Core Data Processing Files

#### **data_loader.py** (91 lines)
**Purpose**: Load and filter CSV dataset with chainable API  
**Key Classes**:
- `DataLoader`: Pandas wrapper with fluent interface

**Key Methods**:
- `__init__(file_path)`: Load CSV, validate battery_id column
- `filter_battery(battery_id)`: Filter to specific battery
- `select_columns(columns)`: Select subset of columns
- `split_train_test(test_size, shuffle, random_state)`: Split for train/test
- `from_df(df)`: Create from existing DataFrame
- `__len__()`, `__repr__()`: Magic methods for convenience

**Interactions**: Reads `Battery_dataset.csv`, used by Trainer and Pipeline modules

---

#### **data_cleaner.py** (142+ lines)
**Purpose**: Handle missing values, outliers, and normalization  
**Implementation**: Sklearn-compatible pipeline (BaseEstimator, TransformerMixin)

**Key Features**:
- **Imputation**: 'drop', 'mean', 'median' strategies
- **Outlier removal**: Z-score based (configurable threshold, default 3.0)
- **Normalization**: MinMaxScaler (0-1 range)
- **Sanitization**: Replaces inf/-inf with NaN, clips extremes (-1e6 to 1e6)

**Key Methods**:
- `fit_transform(df)`: Full pipeline → missing → outliers → normalize
- `transform(df)`: Apply fitted transformations only
- `sanitize_numerics(df)`: Handle inf/NaN/extremes (critical fix)
- `handle_missing(df)`: Imputation
- `remove_outliers(df)`: Z-score filtering
- `normalize(df)`: MinMaxScaler fit/transform

**Logging**: Logs each step with shape changes, missing %, removed rows

---

#### **feature_engineer.py** (280+ lines)
**Purpose**: Generate battery-specific engineered features  
**Implementation**: Sklearn-compatible (BaseEstimator, TransformerMixin)

**Domain Features Generated**:
| Feature | Calculation | Purpose |
|---------|-----------|---------|
| `feat_cycle_trend` | rolling_avg(cycle, window) | Smooth cycle progression |
| `feat_cycle_lag` | diff(cycle) | Cycle delta |
| `feat_soh_degradation_rate` | pct_change(SOH) | Health fade rate |
| `feat_soh_trend` | rolling_avg(SOH, window) | Smooth health trend |
| `feat_voltage_avg` | rolling_avg(voltage, window) | Discharge profile |
| `feat_voltage_std` | rolling_std(voltage, window) | Voltage variability |
| `feat_delta_v` | diff(voltage) | Voltage change |
| `feat_delta_t` | diff(temperature) | Thermal stress |
| `feat_capacity_ratio` | capacity / initial_capacity | Q fade indicator |
| `feat_capacity_fade` | 1 - capacity_ratio | Fade % |
| `feat_rul_rate` | pct_change(RUL) | RUL fade rate |

**Key Methods**:
- `validate_schema(df)`: Check required columns, log stats, handle inf/NaN
- `safe_pct_change(series, clip_range)`: Safe percentage change (avoids inf)
- `_generate_features(df)`: Core feature creation with sanitization layer
- `fit_transform(df)`: Full pipeline (validate → generate → normalize)
- `transform(df)`: Apply fitted scaler only

**Robustness Improvements** (fixes):
- Inf clipping in `safe_pct_change()`
- Sanitization layer: replaces inf→NaN, fills NaN, clips extremes
- Consistent feature dimension (always includes feat_rul_rate)

---

### 3.2 Model Files

#### **soh_model.py** (92 lines)
**Purpose**: State of Health prediction using Random Forest  
**Algorithm**: RandomForestRegressor (100 estimators, max_depth=10, random_state=42)

**Key Methods**:
- `__init__(model_path)`: Init model, load if path provided
- `train(X, y)`: Fit model with shape validation
- `predict(X)`: Predict SOH (0-100%)
- `save(path)`, `load(path)`: Serialize/deserialize via joblib

**Error Handling**:
- Checks: empty data, shape mismatch (X vs y), 2D array requirement
- Raises: `ValueError`, `NotFittedError`

**State Management**:
- `is_fitted`: True after training
- `model_path`: Tracks loaded/saved path

---

#### **rul_model.py** (200+ lines)
**Purpose**: Remaining Useful Life prediction using XGBoost  
**Algorithm**: XGBRegressor (objective='reg:squarederror', n_estimators=100, max_depth=6, learning_rate=0.1)

**Key Methods**:
- `__init__(model_path)`: Init model, load if exists
- `train(X, y)`: Fit with 90/10 eval_set for early stopping
- `predict(X)`: Predict RUL in cycles
- `evaluate(X_test, y_test)`: Compute MSE, MAE, R2
- `save(path)`, `load(path)`: joblib serialization

**Logging**:
- Logs training start/end, target stats, metrics (MSE, MAE, R2)
- Best iteration tracking for early stopping

**Features**:
- Eval set monitoring
- Feature importance tracking (feature_names_)
- Optional target_scaler for inverse transform

---

#### **model_manager.py** (120+ lines)
**Purpose**: Centralized model lifecycle management  
**Key Classes**:
- `ModelManager`: Singleton-like wrapper for SOH/RUL models

**Key Methods**:
- `__init__(models_dir)`: Load models from disk
- `load_models()`: Load both SOH/RUL with fallback paths
- `_load_soh_model()`, `_load_rul_model()`: Try multiple naming conventions
- `load_preprocessing()`: Load cleaner/FE if available
- `is_ready()`: Check both models loaded

**Naming Fallback Strategy**:
1. `soh_model.joblib` (generic)
2. `soh_B5.joblib` (battery-specific)

---

### 3.3 Training & Pipeline Files

#### **trainer.py** (200+ lines)
**Purpose**: Batch training models on multiple batteries  
**Key Classes**:
- `ModelTrainer`: Orchestrate training pipeline

**Workflow**:
1. `_validate_dataset()`: Check CSV exists, has required columns
2. `_preprocess_battery(battery_id)`: Load→clean→engineer→split
3. `_train_and_evaluate()`: Train model, log metrics, save
4. `train_all()`: Loop over batteries, train SOH/RUL

**Key Methods**:
- `train_soh()`: Train SOH model per battery
- `train_rul()`: Train RUL model per battery
- `train_all()`: Full pipeline

**Logging**: Logs validation, preprocessing details, metrics per battery

---

#### **pipeline.py** (300+ lines)
**Purpose**: Orchestrate full ML workflow for inference  
**Key Classes**:
- `PredictionPipeline`: End-to-end data→predict workflow

**Key Methods**:
- `__init__(file_path, model_dir, params)`: Initialize all components
- `_try_load_models()`: Load SOH/RUL from disk
- `run_full_pipeline(battery_id)`: Load→clean→engineer→predict
- `predict_api(request)`: Handle API request format
- `_validate_stage(stage, data)`: Validate intermediate outputs

**Features**:
- Reproducibility (seed management)
- Comprehensive logging at each stage
- Error recovery with fallback models
- API-ready output formatting

---

#### **main.py** (300+ lines)
**Purpose**: FastAPI REST API for predictions  
**Framework**: FastAPI with async lifespan context manager

**Endpoints** (Key):
- `GET /status`: Return model status, uptime, feature counts
- `POST /predict/soh`: Predict SOH from battery data
- `POST /predict/rul`: Predict RUL from battery data
- `POST /predict/combined`: Predict both SOH & RUL

**Request/Response Models** (Pydantic):
- `BatteryData`: Single cycle sample (cycle, SOH, voltage, temperature, capacity)
- `PredictionRequest`: List of samples
- `PredictionResponse`: Predictions with mean/std

**Startup Logic** (lifespan):
1. Load preprocessing (DataCleaner, FeatureEngineer) from disk or init
2. Load SOH model or auto-train on B5 subset
3. Load RUL model or auto-train on B5 subset
4. Log startup duration

**Key Functions**:
- `_df_from_features(features)`: Convert Pydantic to DataFrame
- `_auto_train_soh()`, `_auto_train_rul()`: Minimal fallback training
- `_pipeline_predict(df, fe)`: Full preprocessing + prediction

---

### 3.4 Dashboard & UI Files

#### **dashboard.py** (400+ lines)
**Purpose**: Interactive Streamlit UI for EDA, training, prediction  
**Framework**: Streamlit with Plotly

**Tabs**:
1. **Data Explorer**: Upload CSV, filter batteries, view samples
2. **Preprocessing Summary**: Show cleaning impact, feature stats
3. **Training**: Train models with progress tracking, log metrics
4. **Predictions**: Real-time prediction interface with plots
5. **Logs & Error Guide**: View system logs

**Key Classes**:
- `Dashboard`: Main app class

**Key Methods**:
- `load_data(uploaded_file)`: Parse CSV
- `preprocess_summary()`: Show pipeline impact
- `train_models()`: Train SOH/RUL with progress
- `predict_realtime()`: Single prediction with features
- `show_logs()`: Display log files

**UI Features**:
- File upload with validation
- Battery selector (multi-select)
- Plotly scatter/line plots
- Model metrics display
- Error handling with user messages

---

### 3.5 Configuration & Utility Files

#### **config.py** (48 lines)
**Purpose**: Centralized project configuration  
**Implementation**: Pydantic BaseSettings with .env support

**Settings**:
- **Paths**: data_path, models_dir, logs_dir
- **ML Hyperparams**: test_size=0.2, cycle_window=10, voltage_window=5, outlier_threshold=3.0
- **Model Paths**: soh_model_path, rul_model_path
- **Logging**: log_level='INFO'

**Usage**: Import `config` singleton or access `CONFIG` dict

---

#### **logger.py** (80+ lines)
**Purpose**: Centralized logging utility with rotation  
**Implementation**: Singleton LoggingUtility class

**Features**:
- **File handlers**: Rotating logs (10MB max, 5 backup files)
- **Console handlers**: UTF-8 encoding
- **Categories**: preprocessing, training, api, dashboard
- **Convenience functions**: `log_preprocessing()`, `log_training()`, `log_api()`

**Example**:
```python
logger = get_logger('preprocessing')
logger.info("Starting feature engineering")
```

---

#### **schemas.py** (64 lines)
**Purpose**: Pydantic request/response schemas  
**Key Models**:
- `BatteryType`: Enum of battery IDs (B0005–B0061)
- `PredictionRequest`: Single prediction request
  - battery_id, cycle, voltage, temperature
- `SOHResponse`: SOH prediction (0-100%)
- `RULResponse`: RUL prediction (cycles)
- `CombinedResponse`: Both SOH & RUL
- `BatchPredictionRequest`: Multiple requests
- `BatchSOHResponse`: Batch predictions with stats

**Validation**:
- Cycle ≥ 0
- Voltage: 2.5-4.5V
- Temperature: 0-60°C
- SOH: 0-100%
- RUL: ≥ 0 cycles

---

#### **decorators.py** (200+ lines)
**Purpose**: Reusable decorators for timing, caching, validation  
**Key Decorators**:
- `@timing(category)`: Log execution time
- `@cache_results(maxsize)`: LRU cache on hashable args
- `@validate_inputs(schema)`: Schema validation with type/min/max
- `@log_calls(logger)`: Log function calls with args

**Usage Example**:
```python
@timing('training')
@validate_inputs({'X': {'type': 'np.ndarray', 'dim': 2}})
def train_model(X, y):
    ...
```

---

#### **model_utils.py** (150+ lines)
**Purpose**: Utility functions for metrics and decorators  
**Key Functions**:
- `rmse(y_true, y_pred)`: Root Mean Squared Error
- `mae(y_true, y_pred)`: Mean Absolute Error
- `accuracy(y_true, y_pred)`: Classification accuracy
- `@time_execution`: Time decorator
- `@check_metrics()`: Warn if metrics exceed thresholds
- `@cache_predictions()`: Cache prediction results

---

#### **evaluator.py** (150+ lines)
**Purpose**: Model evaluation and reporting  
**Key Classes**:
- `ModelEvaluator`: Compute metrics, check performance, generate reports

**Key Methods**:
- `compute_metrics(y_true, y_pred)`: RMSE, MAE, Accuracy, R2
- `check_performance(metrics)`: Warn if poor
- `generate_report()`: Formatted evaluation string

---

### 3.6 Test Files

#### **test_models.py** (150+ lines)
**Purpose**: Unit tests for SOHModel, RULModel  
**Testing Strategy**:
- Fixture-based (sample_X, sample_y, tmp_model_path)
- Mocking model.fit to avoid actual training
- Edge cases: empty data, shape mismatches, unfitted models
- Save/load roundtrips

**Key Test Classes**:
- `TestSOHModel`: 12+ tests for SOH model
- `TestRULModel`: 12+ tests for RUL model

**Coverage Areas**:
- Initialization
- Training (valid/empty/mismatched)
- Prediction (valid/unfitted/empty)
- Save/load
- Error handling

---

#### **test_preprocessing.py** (200+ lines)
**Purpose**: Integration tests for data pipeline  
**Testing Strategy**:
- Fixture CSV files with synthetic data
- Test DataLoader, DataCleaner, FeatureEngineer
- Edge cases: missing columns, empty data, outliers

**Key Test Classes**:
- `TestDataLoader`: File I/O, filtering, splitting
- `TestDataCleaner`: Imputation, outlier removal, normalization
- `TestFeatureEngineer`: Schema validation, feature generation

---

#### **test_api.py** (100+ lines)
**Purpose**: Integration tests for FastAPI endpoints  
**Testing Strategy**:
- Dependent on model availability (mocked if missing)
- Tests: /status, /predict/soh, /predict/rul, /predict/combined

---

### 3.7 Documentation Files

#### **README.md** (150+ lines)
- Project overview, installation, quick start
- API usage examples
- Dashboard instructions
- Architecture description

#### **error_guide.md** (300+ lines)
- Systematic debugging approach
- Module-specific error handling
- Common fixes and prevention
- Validation checklists

#### **presentation_outline.md** (150+ lines)
- 10-slide PowerPoint outline
- Motivation, dataset, architecture, results, deployment

#### **TODO.md** (25 lines)
- In-progress fixes (feature engineering robustness)

---

## 4. 🧠 CODE-LEVEL DEEP DIVE

### 4.1 Data Processing Pipeline (Detailed Logic)

#### **DataCleaner.fit_transform() Flow**:

```python
def fit_transform(df):
    1. sanitize_numerics()          # Replace inf/-inf with NaN, fill NaN, clip extremes
    2. handle_missing()             # Drop/mean/median imputation
    3. remove_outliers()            # Z-score filtering (default threshold=3.0)
    4. normalize()                  # MinMaxScaler fit
    5. sanitize_numerics() again    # Final safety pass
    return cleaned_df
```

**Key Variables**:
- `initial_shape`, `final_shape`: Track row/col changes
- `missing_pct`: % missing values before handling
- `z_scores`: Z-score matrix for outlier detection
- `mask`: Boolean array for rows to keep
- `scaler`: MinMaxScaler instance

---

#### **FeatureEngineer._generate_features() Logic**:

```python
def _generate_features(df):
    # 1. CYCLE-BASED FEATURES
    feat_cycle_trend = rolling_avg(cycle, window=10)      # Smooth
    feat_cycle_lag = diff(cycle)                          # Delta
    
    # 2. SOH-BASED FEATURES (Health degradation)
    feat_soh_degradation_rate = safe_pct_change(SOH)      # % fade per cycle
    feat_soh_trend = rolling_avg(SOH, window=10)          # Smooth trend
    
    # 3. VOLTAGE FEATURES (Discharge profile)
    if 'voltage' in columns:
        feat_voltage_avg = rolling_avg(voltage, window=5)
        feat_voltage_std = rolling_std(voltage, window=5)
        feat_delta_v = diff(voltage)                      # Voltage drop per cycle
    
    # 4. TEMPERATURE FEATURES (Thermal stress)
    if 'temperature' in columns:
        feat_delta_t = diff(temperature)                  # Temp change
    
    # 5. CAPACITY FADE FEATURES
    initial_cap = capacity[0]
    feat_capacity_ratio = capacity / initial_cap         # Q fade indicator
    feat_capacity_fade = 1 - feat_capacity_ratio         # % fade
    
    # 6. RUL RATE (Remaining useful life fade)
    feat_rul_rate = safe_pct_change(RUL)                 # RUL decay
    
    # 7. CRITICAL SANITIZATION LAYER
    Replace inf/-inf with NaN
    Fill NaN with 0
    Clip values to [-10, 10] (safe for scaler)
    
    # 8. NORMALIZE (StandardScaler fit/transform)
    scaler = StandardScaler()
    normalized_feats = scaler.fit_transform(all_feat_cols)
    
    return df + {feat_*: normalized_values}
```

---

#### **safe_pct_change() Implementation**:

```python
def safe_pct_change(series, clip_range=(-10, 10)):
    diff = series.diff()                              # First difference
    denom = series.shift(1).replace(0, 1e-8)         # Avoid /0
    pct = diff / denom                               # % change
    pct = np.clip(pct, clip_range[0], clip_range[1]) # Clip inf
    return pct.fillna(0).bfill()                      # Fill NaNs
```

**Why This Matters**:
- Without clipping, `pct_change()` can produce inf when previous value ≈ 0
- Clipping to [-10, 10] limits extreme values (10x change per cycle is unrealistic)
- Prevents StandardScaler crashes

---

### 4.2 Model Training Logic

#### **SOHModel.train() Flow**:

```python
def train(X, y):
    # Validation
    assert len(X) > 0, "Training data empty"
    assert len(X) == len(y), "X/y shape mismatch"
    assert len(X.shape) == 2, "X must be 2D"
    
    # Training
    self.model.fit(X, y)  # RandomForest
    self.is_fitted = True
```

**Simple but Robust**: RandomForest is stable, no early stopping needed.

---

#### **RULModel.train() Flow**:

```python
def train(X, y):
    # Validation
    assert len(X) > 0, "Training data empty"
    assert len(X) == len(y), "X/y shape mismatch"
    
    # Split 90/10 for eval
    split_idx = int(0.9 * len(X))
    X_train, X_eval = X[:split_idx], X[split_idx:]
    y_train, y_eval = y[:split_idx], y[split_idx:]
    
    # Training with early stopping
    self.model.fit(
        X_train, y_train,
        eval_set=[(X_eval, y_eval)],
        verbose=False
    )
    
    # Log metrics
    y_pred = self.model.predict(X)
    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    self.logger.info(f"MSE={mse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")
    
    self.is_fitted = True
```

**Key Points**:
- Eval set from chronological last 10% (time-series aware)
- Early stopping prevents overfitting
- Comprehensive metric logging

---

### 4.3 API Request → Prediction Flow

#### **main.py: /predict/soh endpoint**:

```python
@app.post("/predict/soh", response_model=PredictionResponse)
async def predict_soh(request: PredictionRequest):
    # 1. Convert Pydantic → DataFrame
    df = _df_from_features(request.features, include_rul=False)
    
    # 2. Full ML pipeline
    df_clean = cleaner.transform(df)        # Fitted transformation
    df_features = fe_soh.transform(df_clean) # Fitted transformation
    
    # 3. Extract features
    feat_cols = [c for c in df_features.columns if c.startswith('feat_')]
    X = df_features[feat_cols].values
    
    # 4. Predict
    predictions = soh_model.predict(X)
    
    # 5. Format response
    return PredictionResponse(
        predictions=predictions.tolist(),
        mean=float(np.mean(predictions)),
        std=float(np.std(predictions)),
        status="success"
    )
```

**Error Handling**:
- Try/except with 400 Bad Request for invalid data
- Try/except with 503 Service Unavailable if model missing
- HTTPException with status codes

---

### 4.4 Streamlit Dashboard Flow

#### **Dashboard.train_models() Logic**:

```python
def train_models(self):
    # 1. Load data (from file upload)
    if self.df is None:
        st.info("Upload data first")
        return
    
    # 2. User selects battery
    selected_battery = st.selectbox("Battery:", self.batteries)
    
    # 3. Click train
    if st.button("Train Models"):
        # Progress tracking
        with st.spinner("Training..."):
            # 4a. Preprocess
            loader = DataLoader.from_df(self.df)
            df_raw = loader.filter_battery(selected_battery).df
            cleaner = DataCleaner()
            df_clean = cleaner.fit_transform(df_raw)
            fe = FeatureEngineer()
            df_features = fe.fit_transform(df_clean)
            
            # 4b. Split
            feat_cols = [c for c in df_features if c.startswith('feat_')]
            X = df_features[feat_cols].values
            y_soh = df_features['SOH'].values
            y_rul = df_features['RUL'].values
            
            split_idx = int(0.8 * len(X))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_soh_train, y_soh_test = y_soh[:split_idx], y_soh[split_idx:]
            y_rul_train, y_rul_test = y_rul[:split_idx], y_rul[split_idx:]
            
            # 5. Train models
            soh_model = SOHModel()
            soh_model.train(X_train, y_soh_train)
            
            rul_model = RULModel()
            rul_model.train(X_train, y_rul_train)
            
            # 6. Evaluate
            soh_preds = soh_model.predict(X_test)
            rul_preds = rul_model.predict(X_test)
            
            soh_rmse = np.sqrt(mean_squared_error(y_soh_test, soh_preds))
            rul_rmse = np.sqrt(mean_squared_error(y_rul_test, rul_preds))
            
            # 7. Display
            st.success(f"✅ Training complete!")
            col1, col2 = st.columns(2)
            col1.metric("SOH RMSE", f"{soh_rmse:.4f}")
            col2.metric("RUL RMSE", f"{rul_rmse:.4f}")
```

---

## 5. 🔄 MACHINE LEARNING PIPELINE (Detailed)

### 5.1 Data Loading Phase

**Input**: `Battery_dataset.csv` (NASA dataset)

**Columns**:
- `battery_id`: B0005, B0006, ..., B0061
- `cycle`: 1, 2, 3, ...
- `SOH`: 1.0, 0.99, ..., 0.01 (health %)
- `RUL`: 2000, 1999, ..., 1 (remaining cycles)
- `chV`, `disV`: Charge/discharge voltage
- `chT`, `disT`: Charge/discharge temperature
- `BCt`: Battery capacity

**Processing**:
```python
loader = DataLoader('Battery_dataset.csv')
df = loader.filter_battery('B0005').select_columns(
    ['cycle', 'SOH', 'RUL', 'chV', 'disV', 'chT', 'disT', 'BCt']
).df

# Aggregate voltage/temp
df['voltage'] = (df['chV'] + df['disV']) / 2
df['temperature'] = (df['chT'] + df['disT']) / 2
df = df[['cycle', 'SOH', 'RUL', 'voltage', 'temperature', 'BCt']]
```

---

### 5.2 Cleaning Phase

**Input**: Raw DataFrame (missing values, outliers possible)

**Operations**:
1. **Sanitization**: Replace inf/-inf with NaN, clip to [-1e6, 1e6]
2. **Imputation**: Fill NaN with mean (default)
3. **Outlier Removal**: Remove z-score > 3.0 (default)
4. **Normalization**: MinMaxScaler [0, 1]

**Before**:
```
   cycle  SOH  voltage  temperature  BCt
0  1.0    1.0  3.700   25.0         2.0
1  2.0    0.99 3.695   25.1         1.99
   ...
```

**After**:
```
   cycle  SOH  voltage  temperature  BCt
0  0.000  1.000  0.500  0.500        1.000
1  0.001  0.990  0.499  0.501        0.995
   ...
```

---

### 5.3 Feature Engineering Phase

**Input**: Cleaned DataFrame

**Output**: DataFrame with `feat_*` columns (normalized)

**Domain Logic**:

| Feature | Calculation | Interpretation |
|---------|-----------|-----------------|
| `feat_cycle_trend` | rolling_mean(cycle, 10) | Cycle progression smoothness |
| `feat_soh_degradation_rate` | pct_change(SOH), clipped [-10, 10] | How fast SOH is falling |
| `feat_voltage_avg` | rolling_mean(voltage, 5) | Average discharge voltage |
| `feat_delta_v` | diff(voltage) | Voltage drop per cycle |
| `feat_delta_t` | diff(temperature) | Temperature fluctuation |
| `feat_capacity_ratio` | BCt / BCt[0] | Relative Q fade |
| `feat_rul_rate` | pct_change(RUL), clipped | RUL decay rate |

**Normalization**: StandardScaler on all feat_* columns

---

### 5.4 Train/Test Split

**Strategy**: Time-series aware (chronological split, not random)

```python
# Example: 80/20 split on B0005 (500 cycles total)
X_train = features[0:400]      # Cycles 1-400
X_test = features[400:500]     # Cycles 401-500 (future data)

y_soh_train = SOH[0:400]
y_soh_test = SOH[400:500]

y_rul_train = RUL[0:400]
y_rul_test = RUL[400:500]
```

**Why Chronological**: Battery degradation is time-series; we want to test on "future" cycles.

---

### 5.5 Model Training

#### **SOH Model**:
- **Algorithm**: RandomForestRegressor
- **Hyperparams**: n_estimators=100, random_state=42
- **Input**: Features (X_train, shape: [400, 11])
- **Output**: Model trained on SOH regression
- **Loss**: MSE internally

#### **RUL Model**:
- **Algorithm**: XGBRegressor
- **Hyperparams**: 
  - objective='reg:squarederror'
  - n_estimators=100
  - max_depth=6 (prevents overfitting)
  - learning_rate=0.1
  - subsample=0.8 (row sampling)
  - colsample_bytree=0.8 (column sampling)
- **Input**: Same features (X_train)
- **Output**: Model trained on RUL regression
- **Early Stopping**: Uses eval_set (10% of train data)

---

### 5.6 Model Evaluation

**Metrics**:
```python
# Test set predictions
soh_preds = soh_model.predict(X_test)
rul_preds = rul_model.predict(X_test)

# Comparison
y_soh_test = [96, 94, 92, 90, ...]
soh_preds  = [96.1, 93.8, 92.2, 89.9, ...]

# Metrics
RMSE(y_soh_test, soh_preds) = 2.1%  # Avg error
MAE(y_soh_test, soh_preds) = 1.8%   # Mean absolute error
R² = 0.94                            # 94% variance explained
```

---

### 5.7 Model Saving/Loading

**Serialization**: joblib (efficient for numpy arrays)

```python
# Save
soh_model.save('models/soh_model.joblib')  # ~ 5-10 MB
rul_model.save('models/rul_model.joblib')  # ~ 20-30 MB

# Load
soh_model = SOHModel('models/soh_model.joblib')
rul_model = RULModel('models/rul_model.joblib')
```

---

### 5.8 Prediction Pipeline (Inference)

**Input**: Single data point or batch

```python
request = BatteryData(
    cycle=100,
    soh=0.95,
    voltage=3.65,
    temperature=25.0,
    capacity=1.95
)

# 1. Convert to DataFrame
df = DataFrame({"cycle": [100], "SOH": [0.95], ...})

# 2. Clean (fitted transformation only)
df_clean = cleaner.transform(df)

# 3. Engineer features (fitted transformation only)
df_features = fe.transform(df_clean)

# 4. Extract feat_* columns
X = df_features[feat_cols].values  # Shape: [1, 11]

# 5. Predict
soh_pred = soh_model.predict(X)    # [94.2]
rul_pred = rul_model.predict(X)    # [450]

# 6. Response
{
    "soh": 94.2,
    "rul": 450,
    "status": "success"
}
```

---

## 6. 📊 DATA FLOW DIAGRAM

```
Raw Sensor Data (cycle, voltage, temperature, capacity)
         ↓
┌────────────────────────────────────────────┐
│  DataLoader (.csv → DataFrame)             │
│  - Parse Battery_dataset.csv               │
│  - Filter by battery_id                    │
│  - Select relevant columns                 │
└────────────────────────────────────────────┘
         ↓
│  Shape: [N, 6] (e.g., [500, 6] for B0005) │
│  Columns: cycle, SOH, RUL, voltage, temp, BCt
         ↓
┌────────────────────────────────────────────┐
│  DataCleaner (Quality Assurance)           │
│  - Handle NaNs (mean/median/drop)          │
│  - Remove outliers (z-score)               │
│  - Normalize with MinMaxScaler             │
└────────────────────────────────────────────┘
         ↓
│  Shape: [N-outliers, 6]                    │
│  Values: 0-1 range (normalized)            │
         ↓
┌────────────────────────────────────────────┐
│  FeatureEngineer (Domain Knowledge)        │
│  - Rolling averages (cycle, SOH)           │
│  - % Change rates (degradation)            │
│  - Voltage/Temp deltas (discharge profile) │
│  - Capacity ratio (Q fade)                 │
│  - Normalize with StandardScaler           │
└────────────────────────────────────────────┘
         ↓
│  Shape: [N, 11] (added 11 feat_* columns) │
│  New Columns: feat_cycle_trend,            │
│               feat_soh_degradation_rate,   │
│               feat_voltage_avg, ..., etc.  │
         ↓
┌────────────────────────────────────────────┐
│  Train/Test Split (80/20, chronological)   │
│  - X_train: [0:400], X_test: [400:500]     │
│  - y_soh: SOH values                       │
│  - y_rul: RUL values                       │
└────────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────────┐
│  Model Training                            │
│  - SOHModel (RandomForest)                 │
│  - RULModel (XGBoost)                      │
└────────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────────┐
│  Model Evaluation (test set)               │
│  - Predictions vs. Ground Truth            │
│  - RMSE, MAE, R² metrics                   │
└────────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────────┐
│  Save Models (joblib)                      │
│  - soh_model.joblib                        │
│  - rul_model.joblib                        │
└────────────────────────────────────────────┘
         ↓
 *** DEPLOYMENT ***
         ↓
┌────────────────────────────────────────────┐
│  API / Dashboard (Inference)               │
│  1. User inputs: cycle, voltage, temp      │
│  2. Load fitted cleaner + FE               │
│  3. Clean & engineer features              │
│  4. Load models                            │
│  5. Predict SOH & RUL                      │
│  6. Return JSON/UI response                │
└────────────────────────────────────────────┘
         ↓
Response: SOH=94.2%, RUL=450 cycles
```

---

## 7. 🧩 DEPENDENCIES & INTEGRATIONS

### 7.1 File Dependencies Map

```
main.py (FastAPI)
├── Imports: data_loader, data_cleaner, feature_engineer
├── Imports: soh_model, rul_model
├── Imports: schemas (Pydantic models)
└── Imports: logger, config

dashboard.py (Streamlit)
├── Imports: model_manager
├── Imports: data_cleaner, feature_engineer
└── Imports: logger, config

trainer.py
├── Imports: data_loader, data_cleaner, feature_engineer
├── Imports: soh_model, rul_model
└── Imports: logger

pipeline.py
├── Imports: data_loader, data_cleaner, feature_engineer
├── Imports: soh_model, rul_model
└── Imports: logger, schemas

test_*.py
├── Imports: respective modules (data_loader, soh_model, etc.)
└── Uses: pytest fixtures, mocking
```

### 7.2 Model File Dependencies

```
soh_model.joblib (5-10 MB)
└── Loaded by: main.py, model_manager, dashboard

rul_model.joblib (20-30 MB)
└── Loaded by: main.py, model_manager, dashboard

data_cleaner.joblib (optional, fitted cleaner)
└── Loaded by: main.py on startup

feature_engineer.joblib (optional, fitted FE)
└── Loaded by: main.py on startup
```

### 7.3 External Services & APIs

**None currently**, but architecture supports:
- `/status` endpoint for health checks (Kubernetes liveness probe)
- Optional: MLflow integration for experiment tracking
- Optional: Prometheus metrics export
- Optional: Database for prediction logging

### 7.4 Configuration Dependencies

```
.env (if present)
├── Can override Settings from config.py
└── Loaded via pydantic-settings

requirements.txt
├── All external packages
└── Must be installed: pip install -r requirements.txt
```

---

## 8. ⚠️ ISSUES & WEAKNESSES

### 8.1 🔴 Critical Issues

#### **1. Data Leakage Risk in Feature Engineering**

**Issue**: Features like total RUL count are computed from the entire dataset before split.

```python
# PROBLEMATIC: Global RUL info leaks to training
initial_cap = df['BCt'].iloc[0]  # Uses entire DF, not train-only
```

**Impact**: 
- Model performance may be overestimated
- Inconsistent normalization between train/test

**Fix**:
```python
# CORRECT: Use train set only for fitting
initial_cap_train = df_train['BCt'].iloc[0]
scaler.fit(X_train)  # Fit on train only
X_test = scaler.transform(X_test)  # Transform test
```

---

#### **2. No Validation Set**

**Issue**: No separate validation set; only train/test split.

```python
# Current: 80/20 split
split_idx = int(0.9 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
```

**Impact**:
- Cannot tune hyperparams without overfitting to test
- No independent measure of generalization

**Fix**:
```python
# CORRECT: 60/20/20 split
train_idx, val_idx = int(0.6*len(X)), int(0.8*len(X))
X_train, X_val, X_test = X[:train_idx], X[train_idx:val_idx], X[val_idx:]
```

---

#### **3. No Cross-Validation**

**Issue**: Single train/test split on chronological data.

**Impact**:
- Metric variance unknown
- Single battery performance doesn't generalize

**Fix**:
```python
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    # Train and evaluate
```

---

#### **4. Auto-Training with Minimal Data**

**Issue**: Fallback models trained on just 200 rows of B5.

```python
df = loader.filter_battery('B5')...df.head(200)  # Only 200 samples!
```

**Impact**:
- Very poor generalization
- API fails gracefully but with low-quality predictions

**Fix**: Train on minimum 500-1000 samples or skip if insufficient.

---

### 8.2 🟡 Moderate Issues

#### **5. Missing Hyperparameter Tuning**

**Issue**: Fixed hyperparams, no grid search.

```python
self.model = xgb.XGBRegressor(
    max_depth=6,              # Hardcoded
    learning_rate=0.1,        # Hardcoded
    n_estimators=100          # Hardcoded
)
```

**Impact**: Likely suboptimal model performance

**Fix**: Add GridSearchCV or Optuna for tuning.

---

#### **6. No Feature Selection / Importance Analysis**

**Issue**: All generated features used; no pruning.

**Impact**:
- Possible multicollinearity
- Noise features reduce interpretability

**Fix**:
```python
# Get feature importance
importances = rul_model.model.feature_importances_
# Remove features with low importance
```

---

#### **7. Limited Battery Type Coverage**

**Issue**: Training only on B5, B6, B7 (or subsets).

**Impact**: Models may not generalize to B0018, B0020, etc.

**Fix**: Include more batteries in training set.

---

#### **8. No Uncertainty Quantification**

**Issue**: Point predictions only; no confidence intervals.

**Response**:
```json
{
  "soh": 94.2,
  "rul": 450
  // No std_dev or confidence interval
}
```

**Impact**: Users don't know estimate uncertainty

**Fix**: Use prediction intervals from models (ensemble std, quantile regression).

---

#### **9. Logging to File System Only**

**Issue**: Logs stored as files; not aggregated/centralized.

**Impact**: Hard to debug distributed system

**Fix**: Add logging to ELK stack, CloudLogging, or Datadog.

---

### 8.3 🟢 Minor Issues

#### **10. No Input Validation for Feature Ranges**

**Acceptable**: Pydantic validates voltage/temp ranges, but not cycle consistency.

---

#### **11. Dashboard Not Fully Responsive**

**Issue**: Some tabs (Predictions) may show "No models loaded" on first run.

**Fix**: Cache models globally; improve error messages.

---

#### **12. No Rate Limiting on API**

**Issue**: No throttling on `/predict/*` endpoints.

**Impact**: Potential DoS

**Fix**: Add `slowapi` rate limiting.

---

#### **13. Hard-Coded Column Names**

**Issue**: Column names like 'cycle', 'SOH', 'RUL' assumed everywhere.

**Impact**: Brittle if dataset format changes

**Fix**: Move to schema/config.

---

---

## 9. 🚀 IMPROVEMENT SUGGESTIONS

### 9.1 Code Improvements

#### **1. Add Type Hints Throughout**

**Current**:
```python
def predict(self, X):
    return self.model.predict(X)
```

**Improved**:
```python
from typing import Union
import numpy.typing as npt

def predict(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Predict RUL.
    
    Args:
        X: Feature matrix (n_samples, n_features).
        
    Returns:
        Predictions (n_samples,).
        
    Raises:
        NotFittedError: If model not trained.
    """
    if not self.is_fitted:
        raise NotFittedError("Model not trained")
    return self.model.predict(X)
```

---

#### **2. Implement Dependency Injection**

**Current** (tight coupling):
```python
class PredictionPipeline:
    def __init__(self):
        self._loader = DataLoader(file_path)  # Hardcoded
```

**Improved**:
```python
class PredictionPipeline:
    def __init__(
        self,
        loader: DataLoaderProtocol,
        cleaner: DataCleanerProtocol,
        fe: FeatureEngineerProtocol,
        soh_model: SOHModelProtocol,
        rul_model: RULModelProtocol
    ):
        self._loader = loader
        self._cleaner = cleaner
        ...
```

**Benefit**: Easier testing, swappable components.

---

#### **3. Add Docstring Standards (Google/NumPy)**

**Current**:
```python
def safe_pct_change(self, series, clip_range=(-10, 10)):
    """Safe pct_change..."""
```

**Improved**:
```python
def safe_pct_change(
    self,
    series: pd.Series,
    clip_range: Tuple[float, float] = (-10, 10)
) -> pd.Series:
    """Compute safe percentage change with inf clipping.
    
    Handles divide-by-zero and inf values by clipping to a safe range.
    
    Args:
        series: Input pandas Series (should be numeric).
        clip_range: Tuple of (min, max) clipping bounds.
        
    Returns:
        Series with safe percentage changes, NaNs filled with 0.
        
    Raises:
        ValueError: If series is not numeric.
        
    Examples:
        >>> s = pd.Series([1.0, 0.99, 0.98])
        >>> fe.safe_pct_change(s)
        0   -0.01
        1   -0.01
        dtype: float64
    """
```

---

#### **4. Consolidate Logging Calls**

**Create a wrapper**:
```python
class MLLogger:
    """Unified logging for ML pipeline."""
    
    def log_preprocessing_stage(self, stage: str, shape: Tuple):
        self.logger.info(f"[PREPROCESSING] {stage}: shape={shape}")
    
    def log_training_metric(self, model: str, metric: str, value: float):
        self.logger.info(f"[TRAINING] {model} {metric}={value:.4f}")
    
    def log_prediction(self, n_samples: int, batch_id: str):
        self.logger.info(f"[PREDICTION] {n_samples} samples (batch={batch_id})")
```

---

### 9.2 Architecture Improvements

#### **5. Implement MLOps Pipeline**

**Add**:
```
models/
├── soh_model_v1.joblib
├── soh_model_v2.joblib          # Version control
└── metadata/
    ├── soh_v2_metrics.json      # RMSE, MAE, R², timestamp
    ├── soh_v2_params.yaml       # Hyperparams used
    └── soh_v2_data_stats.json   # Train/test shape, feature stats
```

**Code**:
```python
class ModelRegistry:
    def save_model(self, model, version: str, metrics: Dict):
        # Save model
        joblib.dump(model.model, f'models/{model.name}_v{version}.joblib')
        
        # Save metadata
        with open(f'models/metadata/{model.name}_v{version}_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
    
    def get_best_model(self, model_name: str):
        # Load best version by metric
        versions = glob.glob(f'models/metadata/{model_name}_v*_metrics.json')
        best = max(versions, key=lambda p: json.load(open(p))['r2'])
```

---

#### **6. Add Async/Batch Prediction**

**Current**: Single-sample predictions only.

**Improved**:
```python
@app.post("/predict/batch")
async def predict_batch(requests: List[PredictionRequest]):
    """Predict multiple samples efficiently (vectorized)."""
    dfs = [_df_from_features([r]) for r in requests]
    df_combined = pd.concat(dfs, ignore_index=True)
    
    X = pipeline.feature_engineer.transform(df_combined)
    soh_preds = soh_model.predict(X)
    rul_preds = rul_model.predict(X)
    
    return [
        {"soh": float(s), "rul": int(r)}
        for s, r in zip(soh_preds, rul_preds)
    ]
```

---

#### **7. Database for Predictions Logging**

**Add Postgres/MongoDB**:
```python
from sqlalchemy import create_engine, Column, DateTime, Float, Integer

class PredictionLog(Base):
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now)
    battery_id = Column(String)
    cycle = Column(Integer)
    predicted_soh = Column(Float)
    predicted_rul = Column(Integer)
    actual_soh = Column(Float, nullable=True)  # Ground truth if available
    actual_rul = Column(Integer, nullable=True)

# After prediction
db.add(PredictionLog(
    battery_id=request.battery_id,
    cycle=request.cycle,
    predicted_soh=soh_pred,
    predicted_rul=rul_pred
))
db.commit()
```

**Benefit**: Enable production monitoring, drift detection.

---

#### **8. Containerization & Orchestration**

**Add Dockerfile**:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Docker Compose**:
```yaml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - MODEL_DIR=/models
    volumes:
      - ./models:/models

  dashboard:
    build:
      context: .
      dockerfile: Dockerfile.streamlit
    ports:
      - "8501:8501"
    depends_on:
      - api
```

---

### 9.3 Machine Learning Improvements

#### **9. Implement Cross-Validation**

```python
from sklearn.model_selection import TimeSeriesSplit

def evaluate_with_cv(X, y_soh, y_rul, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    soh_scores = []
    rul_scores = []
    
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_soh_train, y_soh_test = y_soh[train_idx], y_soh[test_idx]
        y_rul_train, y_rul_test = y_rul[train_idx], y_rul[test_idx]
        
        # Train and evaluate
        soh_model = SOHModel()
        soh_model.train(X_train, y_soh_train)
        soh_preds = soh_model.predict(X_test)
        soh_scores.append(r2_score(y_soh_test, soh_preds))
        
        # Similar for RUL
    
    print(f"SOH R²: {np.mean(soh_scores):.4f} ± {np.std(soh_scores):.4f}")
```

---

#### **10. Feature Selection**

```python
from sklearn.feature_selection import SelectKBest, f_regression

def select_best_features(X_train, y_train, k=8):
    """Select top k features by correlation."""
    selector = SelectKBest(f_regression, k=k)
    X_selected = selector.fit_transform(X_train, y_train)
    
    feature_names = [
        f for f, selected in zip(all_feat_names, selector.get_support())
        if selected
    ]
    
    return X_selected, feature_names, selector
```

---

#### **11. Ensemble Models**

```python
from sklearn.ensemble import VotingRegressor

def create_ensemble():
    """Combine RandomForest + XGBoost + Ridge."""
    from sklearn.linear_model import Ridge
    
    rf = RandomForestRegressor(n_estimators=100)
    xgb_est = xgb.XGBRegressor(n_estimators=100)
    ridge = Ridge()
    
    ensemble = VotingRegressor([
        ('rf', rf),
        ('xgb', xgb_est),
        ('ridge', ridge)
    ])
    
    return ensemble
```

**Benefit**: Better generalization, reduced variance.

---

#### **12. Uncertainty Quantification**

```python
def predict_with_uncertainty(model, X):
    """Get predictions + confidence intervals (±1 std)."""
    preds = model.predict(X)
    
    # Use ensemble members to estimate uncertainty
    # Or use conformal prediction
    
    # Simple: use historical residuals
    residuals = model.residuals_  # From training
    std_err = np.std(residuals)
    
    return {
        'predictions': preds,
        'std_err': std_err,
        'ci_lower': preds - 1.96 * std_err,
        'ci_upper': preds + 1.96 * std_err
    }
```

---

### 9.4 Testing Improvements

#### **13. Expand Test Coverage**

**Current**: ~50% coverage (estimate)

**Target**: 80%+ with:
- Integration tests for full pipeline
- End-to-end API tests
- Dataset edge cases (single row, all same values)
- Model persistence tests (save/load consistency)

```python
def test_full_pipeline_e2e():
    """Test: Raw CSV → Predictions."""
    # Create sample CSV
    df = pd.DataFrame({
        'battery_id': ['B0005'] * 100,
        'cycle': range(100),
        'SOH': np.linspace(1.0, 0.8, 100),
        'RUL': np.linspace(2000, 1900, 100),
        'chV': np.random.normal(3.7, 0.1, 100),
        'disV': np.random.normal(3.6, 0.1, 100),
        'chT': np.full(100, 25),
        'disT': np.full(100, 25),
        'BCt': np.linspace(2.0, 1.8, 100)
    })
    df.to_csv('/tmp/test.csv', index=False)
    
    # Run trainer
    trainer = ModelTrainer('/tmp/test.csv')
    trainer.train_all()
    
    # Check models exist
    assert os.path.exists('models/soh_model_B0005.joblib')
    assert os.path.exists('models/rul_model_B0005.joblib')
    
    # Test prediction
    request = PredictionRequest(
        battery_id='B0005',
        cycle=100,
        voltage=3.65,
        temperature=25
    )
    response = api_client.post('/predict/combined', json=request.dict())
    assert response.status_code == 200
    assert 'soh' in response.json()
    assert 'rul' in response.json()
```

---

#### **14. Property-Based Testing (Hypothesis)**

```python
from hypothesis import given, strategies as st

@given(
    cycle=st.integers(min_value=1, max_value=10000),
    voltage=st.floats(min_value=2.5, max_value=4.5),
    temperature=st.floats(min_value=0, max_value=60)
)
def test_prediction_bounds(cycle, voltage, temperature):
    """Invariant: SOH ∈ [0, 100], RUL ≥ 0."""
    request = PredictionRequest(
        battery_id='B0005',
        cycle=cycle,
        voltage=voltage,
        temperature=temperature
    )
    
    response = api_client.post('/predict/combined', json=request.dict())
    data = response.json()
    
    assert 0 <= data['soh'] <= 100, "SOH out of bounds"
    assert data['rul'] >= 0, "RUL negative"
```

---

### 9.5 Production-Readiness Improvements

#### **15. Add Health Check Endpoint**

```python
@app.get("/health")
async def health_check():
    """Kubernetes liveness probe."""
    return {
        "status": "healthy",
        "soh_loaded": soh_model is not None,
        "rul_loaded": rul_model is not None,
        "uptime_seconds": time.time() - startup_time
    }
```

---

#### **16. Add Metrics Export**

```python
from prometheus_client import Counter, Histogram, generate_latest

prediction_count = Counter(
    'predictions_total',
    'Total predictions',
    ['model_type']
)

prediction_latency = Histogram(
    'prediction_latency_seconds',
    'Prediction latency',
    ['model_type']
)

@app.post("/predict/soh")
async def predict_soh(request):
    with predict_latency.labels('soh').time():
        ...
        prediction_count.labels('soh').inc()
    
    return response

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest()
```

---

#### **17. Add Structured Logging**

```python
import structlog

logger = structlog.get_logger()

logger.info(
    "prediction_made",
    model="soh",
    input_cycle=100,
    output_soh=94.2,
    latency_ms=45.3,
    user_id="user123"
)
```

**Benefit**: Queryable, aggregatable logs (JSON format).

---

#### **18. Configuration as Environment Variables**

**Current**: config.py hardcoded values

**Improved**:
```python
import os

DATA_PATH = os.getenv('DATA_PATH', 'Battery_dataset.csv')
MODEL_DIR = os.getenv('MODEL_DIR', 'models/')
SOH_THRESHOLD = float(os.getenv('SOH_THRESHOLD', '0.7'))
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

# Run with:
# export DATA_PATH=/data/battery.csv
# export MODEL_DIR=/models/
# uvicorn main:app
```

---

## 10. 📌 SUMMARY & RECOMMENDATIONS

### 10.1 Strengths

✅ **Modular architecture**: Clear separation of concerns (load → clean → engineer → predict)  
✅ **Sklearn compatibility**: Reusable pipeline components (fit_transform/transform)  
✅ **Comprehensive error handling**: Validation, logging, graceful fallbacks  
✅ **Multiple interfaces**: FastAPI + Streamlit for different use cases  
✅ **Testing**: pytest coverage for core components  
✅ **Documentation**: error_guide.md, presentation_outline.md  

### 10.2 Critical Weaknesses

❌ **Data leakage**: Features fit on entire dataset before train/test split  
❌ **No validation set**: Cannot tune hyperparams safely  
❌ **Minimal testing**: Limited training data (200 rows), no cross-validation  
❌ **No production MLOps**: No model versioning, A/B testing, monitoring  
❌ **Hard-coded values**: Limits flexibility for different use cases  

### 10.3 Priority Fixes (Order)

**Priority 1 (Weeks 1-2)**:
1. Fix data leakage (fit cleaner/FE on train only)
2. Add validation set (60/20/20 split)
3. Implement cross-validation
4. Expand test coverage (80% target)

**Priority 2 (Weeks 3-4)**:
1. Hyperparameter tuning (GridSearchCV/Optuna)
2. Feature selection (SelectKBest)
3. Model versioning + registry
4. Database for prediction logging

**Priority 3 (Weeks 5+)**:
1. Ensemble models (RF + XGB + Ridge)
2. Uncertainty quantification
3. Containerization (Docker/K8s)
4. Structured logging + metrics

### 10.4 Production Deployment Checklist

- [ ] Data leakage fixed
- [ ] 80% test coverage
- [ ] Cross-validation (5-fold minimum)
- [ ] Model versioning with metadata
- [ ] Prediction logging to database
- [ ] Health checks (/health endpoint)
- [ ] Metrics export (Prometheus)
- [ ] Rate limiting on API
- [ ] Dockerized
- [ ] Kubernetes deployment manifests
- [ ] Load testing (k6 or Apache Bench)
- [ ] Documentation for operations team
- [ ] Incident response playbook

---

## 11. 📊 FINAL ASSESSMENT

| Category | Grade | Comments |
|----------|-------|----------|
| **Architecture** | A | Modular, well-organized, clear data flow |
| **Code Quality** | B+ | Good practices, room for type hints & docstrings |
| **Testing** | B | Adequate unit tests, needs integration & E2E |
| **ML Practices** | C+ | Data leakage, no validation set, limited tuning |
| **Production-Readiness** | C | Missing logging, monitoring, versioning |
| **Documentation** | B+ | Good error guide & outline, needs API docs |
| **Overall** | B+ | Solid foundation, needs MLOps & rigorous testing |

---

## 12. 🎯 CONCLUSION

This **Battery Prognostics System** is a **well-architected ML project** with a clear pipeline and multiple user-facing interfaces (API + Dashboard). The codebase demonstrates good software engineering practices (modularity, error handling, testing).

However, **critical ML issues** (data leakage, no validation set) and **missing production MLOps** (versioning, monitoring, A/B testing) must be addressed before production deployment.

**Estimated effort to production-ready**: 4-6 weeks, prioritizing:
1. Fix data leakage + validation set
2. Expand testing
3. Add MLOps infrastructure
4. Deploy with monitoring

**Grade: B+ (Good foundation, requires refinements for production scaling)**

---

**Report Generated**: April 19, 2026  
**Auditor**: Senior Software Engineer & ML Architect
