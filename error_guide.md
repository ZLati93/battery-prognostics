# 🚨 Battery Health Prediction System - Error Correction Guide

## 📋 Table of Contents
1. [Systematic Debugging Approach](#debug-approach)
2. [Module-Specific Errors](#modules)
   - [Data Loading](#data-loading)
   - [Data Cleaning](#data-cleaning)
   - [Feature Engineering](#feature-eng)
   - [Model Training](#training)
   - [Model Prediction](#models)
   - [Evaluation](#evaluation)
   - [API Serving](#api)
   - [Pipeline](#pipeline)
3. [Logging & Monitoring](#logging)
4. [Validation Checklists](#checklists)
5. [Common Fixes Quick Reference](#quick-fixes)

## 🔍 Systematic Debugging Approach
1. **Check Logs First**: `logs/*.log`, `data_cleaning.log`, `feature_engineering.log`, `rul_training.log`, `pipeline.log`
2. **Validate Inputs**: Shapes, NaNs (`df.isnull().sum()`), cols (`df.columns.tolist()`)
3. **Reproduce Minimally**: Test single battery `B0005`, small subset `df.head(100)`
4. **Check Dependencies**: `pip check`, models exist (`ls models/`), dataset (`head Battery_dataset.csv`)
5. **Use Tests**: `pytest test_preprocessing.py -v`, `pytest test_models.py`
6. **IPython Debug**: `%debug` after error, or `pdb.set_trace()`
7. **Environment**: Python 3.8+, `pip install -r requirements.txt`

---

## <a name=\"data-loading\"></a>1. Data Loading (`data_loader.py`)

### Common Errors
| Error | Cause | Example Message |
|-------|-------|-----------------|
| `FileNotFoundError` | Missing CSV | \"File not found: Battery_dataset.csv\" |
| `ValueError: CSV file is empty` | Empty file | Corrupt download |
| `ValueError: CSV must contain 'battery_id' column` | Wrong format | Non-battery dataset |
| `ValueError: Missing columns: [...]` | `select_columns()` wrong cols | `['voltage', 'current']` but no `current` |
| `ValueError: No data found for battery_id: B999` | Invalid ID | Typo `B0005` → `B999` |
| `ValueError: test_size must be between 0 and 1` | Invalid split | `test_size=1.5` |

### Detection
```bash
# Check file/logs
ls -la Battery_dataset.csv
head -5 Battery_dataset.csv  # Verify battery_id
grep \"DataLoader\" logs/*.log
```

### Fixes
```python
# Fix 1: Verify dataset
import os
if not os.path.exists('Battery_dataset.csv'):
    print(\"❌ Download: https://...\")  # Add dataset URL in README

# Fix 2: Safe loading
try:
    loader = DataLoader('Battery_dataset.csv')
    print(f\"✅ Loaded: {loader.df.shape}, batteries: {loader.df['battery_id'].unique()}\")
except Exception as e:
    print(f\"❌ Load failed: {e}\")
    # Quick fix: Download redownload or check format

# Fix 3: Safe filtering
batteries = ['B0005', 'B0006', 'B0007']  # From dataset
for bat in batteries:
    try:
        df_bat = loader.filter_battery(bat).df
        print(f\"✅ {bat}: {len(df_bat)} rows\")
    except ValueError:
        print(f\"⚠️ Skip {bat}\")
```

**Prevention**: Add `loader.df.info()` after load.

---

## <a name=\"data-cleaning\"></a>2. Data Cleaning (`data_cleaner.py`)

### Common Errors
| Error | Cause | Example |
|-------|-------|---------|
| `ValueError: Invalid impute_method: 'ffill'` | Wrong method | Only `'drop'`, `'mean'`, `'median'` |
| High % missing logged | Extreme NaNs | Raw data corruption |
| Shape drop >50% | Outliers removed | `outlier_threshold=3.0` too strict |

### Fixes
```python
# Fix impute
cleaner = DataCleaner(impute_method='mean')  # Safe default

# Debug outliers
cleaner = DataCleaner(outlier_threshold=4.0)  # Relax
df_clean = cleaner.fit_transform(df_raw)
print(f\"Rows: {len(df_raw)} → {len(df_clean)} ({100*(1-len(df_clean)/len(df_raw)):.1f}% removed)\")

# NaN check pre/post
print(\"Pre-clean NaNs:\\n\", df_raw.isnull().sum())
```

**Log Check**:
```
grep \"Missing values\\|remove_outliers\" data_cleaning.log
```

---

## <a name=\"feature-eng\"></a>3. Feature Engineering (`feature_engineer.py`)

### Common Errors
| Error | Cause | Msg |
|-------|-------|-----|
| `ValueError: Missing required columns: ['cycle']` | Wrong input | After wrong `select_columns()` |
| `RuntimeError: Feature generation error` | Rolling window fail | Very short data `<10 rows` |
| `ValueError: Must fit before transform` | `transform()` before `fit_transform()` | Pipeline order |

### Fixes
```python
# Required cols check
req_cols = ['cycle', 'SOH']
missing = [c for c in req_cols if c not in df.columns]
if missing:
    print(f\"❌ Add: {missing}\")
    df = loader.select_columns(['cycle', 'SOH', 'voltage', ...]).df

# Safe FE
fe = FeatureEngineer(cycle_window=5)  # Smaller for short data
df_feat = fe.fit_transform(df_clean)  # Always fit_transform first
print(\"✅ Features:\", [c for c in df_feat.columns if c.startswith('feat_')])
```

**Validate Output**:
```python
feat_cols = [c for c in df_feat if c.startswith('feat_')]
assert len(feat_cols) > 0, \"No features!\"
print(df_feat[feat_cols].describe())  # Check normalized ~0-1
```

---

## <a name=\"training\"></a>4. Model Training (`trainer.py`)

### Common Errors
| Error | Cause | Msg |
|-------|-------|-----|
| `DatasetError: Dataset missing` | No CSV | Path wrong |
| `DatasetError: Insufficient data for B0005: 5 rows` | `<10 rows` | Wrong battery/filter |
| `DatasetError: No features generated` | FE failed | Missing upstream cols |

### Fixes
```python
trainer = ModelTrainer('Battery_dataset.csv', batteries=['B0005'])  # Valid battery
try:
    metrics = trainer.train_all()
    print(\"✅ Metrics:\", metrics)
except DatasetError as e:
    print(f\"❌ Dataset: {e}\")
    # Fix: Verify batteries first
    loader = DataLoader('Battery_dataset.csv')
    print(\"Available:\", loader.df['battery_id'].unique().tolist())
```

---

## <a name=\"models\"></a>5. Model Prediction (`soh_model.py`, `rul_model.py`)

### Common Errors
| Error | Cause | Msg |
|-------|-------|-----|
| `NotFittedError: Model has not been trained` | `predict()` before `train()` | Skip trainer |
| `ValueError: X must be 2D` | `X = df['feat1'].values` (1D) | Forgot `.values` on df[cols] |
| `ValueError: Training data cannot be empty` | Empty split | Battery too small |

### Fixes
```python
# Safe predict
assert model.is_fitted, \"Train first!\"
X = df[feat_cols].values  # 2D: (n, features)
assert X.ndim == 2 and X.shape[1] > 0, f\"X: {X.shape}\"
y_pred = model.predict(X)
```

**Load Check**:
```python
if os.path.exists('soh_model.joblib'):
    model = SOHModel('soh_model.joblib')
    print(f\"✅ Loaded, features: {getattr(model.model, 'n_features_in_', 'N/A')}\")
```

---

## <a name=\"evaluation\"></a>6. Evaluation (`evaluator.py`)

### Issues (Warnings)
```
UserWarning: Poor performance in SOH: RMSE 0.08 > 0.05; R2 0.45 < 0.70
```

### Fixes
```python
evaluator = ModelEvaluator(rmse_threshold=0.08)  # Relax for early data
result = evaluator.evaluate_model(y_test, y_pred)
print(result['report'])
if result['status'] == 'fail':
    print(\"🔧 Retrain with more data/features\")
```

---

## <a name=\"api\"></a>7. API Serving (`main.py`, `dashboard.py`)

### Errors
| HTTP Code | Msg | Cause |
|-----------|-----|-------|
| 500 | \"SOH model not loaded\" | Missing `soh_model.joblib` |
| 422 | \"Validation error: Empty input data\" | Empty `features: []` |

### Fixes
```bash
# Auto-train on startup
uvicorn main:app --reload
# Check logs for \"Auto-trained and saved\"

# Test endpoint
curl -X POST \"http://localhost:8000/status\"
curl -X POST \"http://localhost:8000/predict/soh\" \\
  -H \"Content-Type: application/json\" \\
  -d '{\"features\":[{\"cycle\":100,\"voltage\":3.8,\"temperature\":25,\"capacity\":2.0}]}'
```

---

## <a name=\"pipeline\"></a>8. Pipeline (`pipeline.py`)

### Errors
| Error | Cause |
|-------|-------|
| `NotFittedError: SOH model not fitted` | No models in `models/` |
| `ValueError: No features generated` | Bad API input cols |

### Fixes
```python
pipe = PredictionPipeline('Battery_dataset.csv')
pipe.save('pipeline_full.joblib')  # Save fitted state
pipe2 = PredictionPipeline.load('pipeline_full.joblib')
```

---

## <a name=\"logging\"></a>📊 Logging & Monitoring Strategies

### Enable Verbose Logging
```python
# logger.py: All modules use get_logger('module_name')
import logging
logging.getLogger().setLevel(logging.DEBUG)  # Verbose

# Tail logs
tail -f logs/*.log | grep ERROR
```

### Custom Handler
```python
def debug_pipeline(df):
    from logger import get_logger
    log = get_logger('debug')
    log.info(f\"Shape: {df.shape}, NaNs: {df.isnull().sum().sum()}\")
```

**Key Log Files**:
- `data_cleaning.log`: % missing, outliers removed
- `feature_engineering.log`: Schema, generated feats
- `rul_training.log`: Metrics, best iteration
- `pipeline.log`: Stage shapes/validations

---

## <a name=\"checklists\"></a>🛡️ Validation Checklists

### Before Training
```
✅ Battery_dataset.csv exists (112k+ rows)
✅ Columns: battery_id, cycle, SOH, RUL, chV/disV, chT/disT, BCt
✅ Batteries: B0005-B0018
✅ pip install -r requirements.txt
✅ Empty logs/, models/
```

### Post-Pipeline
```
✅ features_sample.csv has feat_* cols, normalized 0-1
✅ soh_model.joblib, rul_model.joblib exist
✅ Test RMSE SOH <0.05, RUL <100 cycles
✅ API /status: soh_loaded=True
```

---

## <a name=\"quick-fixes\"></a>⚡ Common Fixes Quick Reference

| Symptom | Command/Fix |
|---------|-------------|
| `File not found` | `wget dataset_url` or redownload |
| `No battery_id` | Verify CSV format |
| `No features` | `df = loader.select_columns(['cycle','SOH','voltage','BCt'])` |
| `NotFittedError` | Run `trainer.train_all()` first |
| `Shape mismatch` | `X = df[feat_cols].values` (2D) |
| API 500 | `rm models/*.joblib; uvicorn main:app` (re-auto-train) |
| Poor metrics | Relax `ModelEvaluator` thresholds or add batteries |

## 🎯 Pro Tips
- **Start Small**: Test `B0005` only: `batteries=['B0005']`
- **Subset Data**: `df.head(1000)` for quick iterations
- **Feature Debug**: `print(fe.feat_cols_)` after `fit_transform`
- **Model Compare**: `SOH` LinearRegression (simple), `RUL` XGBoost (powerful)

**Last Updated**: Auto-generated from codebase analysis. Run `pytest` for latest tests.

---

*Happy Debugging! 🔋*
