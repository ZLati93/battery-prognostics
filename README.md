# Battery Prognostics API

## Project Overview

This is a FastAPI-based REST API for **battery prognostics**, providing predictions for:

- **State of Health (SOH)**: Current battery degradation (%)
- **Remaining Useful Life (RUL)**: Cycles until failure

Built on the [NASA Randomized Battery Usage Dataset](https://ieee-dataport.org/open-access/data-driven-remaining-useful-life-prediction-batteries). 

**Key Features**:
- Auto-training: Loads pre-trained models or trains minimal models on B0005 subset at startup.
- Full ML pipeline: Data cleaning, feature engineering (rolling stats), model prediction.
- Global models (SOHModel, RULModel) using scikit-learn/XGBoost.
- Exception handling, logging, status endpoint.
- pytest unit/integration tests.

Project structure:
```
proLast/
├── main.py               # FastAPI app & endpoints
├── schemas.py            # Pydantic models (some)
├── soh_model.py, rul_model.py  # Model classes
├── data_loader.py, data_cleaner.py, feature_engineer.py  # Pipeline
├── trainer.py            # Training scripts
├── test_*.py             # Tests
├── Battery_dataset.csv   # NASA dataset
├── models/               # .joblib models
└── venv_tests/           # Test virtualenv
```

## Installation

1. **Clone/Navigate**:
   ```
   cd c:/Users/hp/OneDrive/Bureau/proLast
   ```

2. **Virtual Environment** (recommended):
   ```
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```

3. **Dependencies**:
   ```
   pip install -r requirements.txt
   ```
   Now includes Streamlit + Plotly for dashboard.

## 🎨 New: Interactive Dashboard

4. **Data & Models**:
   - `Battery_dataset.csv` included (NASA data).
   - Models auto-generated in `models/` if missing (`soh_model.joblib`, `rul_model.joblib`).

## 🚀 Quick Start

### API (Original)
```
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
Docs: http://localhost:8000/docs

### Dashboard (New!)
```
streamlit run dashboard.py
```
Open: http://localhost:8501

**Features**:
- 📈 SOH/RUL plots (Plotly interactive)
- 🔧 Preprocessing summaries
- 🏋️ Model training w/ progress + metrics
- 🔮 Real-time predictions
- 📋 Logs + error handling

2. **Auto-startup**:
   - Loads/trains SOH & RUL models.
   - Logs to console/logs/.

3. **Access**:
   - Open http://localhost:8000/docs (Swagger UI)
   - /redoc for ReDoc.

4. **Train Models Manually** (optional):
   ```
   python trainer.py  # Or trainer_fixed.py
   ```

## API Usage

Base URL: `http://localhost:8000`

### 1. Status Check
```
GET /status
```
Response:
```json
{
  "soh_loaded": true,
  "rul_loaded": true,
  "soh_features": 10,
  "rul_features": 2,
  "uptime": 5.2,
  "version": "1.0.0"
}
```

### 2. SOH Prediction
```
POST /predict/soh
Content-Type: application/json
```
Payload:
```json
{
  "features": [
    {
      "cycle": 1.0,
      "soh": null,
      "voltage": 3.7,
      "temperature": 25.0,
      "capacity": 2.0
    },
    ...
  ]
}
```
Response:
```json
{
  "predictions": [0.95, 0.92],
  "mean": 0.935,
  "std": 0.021,
  "status": "success"
}
```

### 3. RUL Prediction
```
POST /predict/rul
```
Same payload/response format.

**Notes**:
- `features`: List of cycles (min ~10+ for good features).
- Errors: 422 (invalid/empty), 500 (no model).
- Pipeline: clean → features (rolling windows) → predict.

## Running Tests

```
venv_tests\Scripts\activate
pytest test_api.py -v
pytest test_models.py -v
pytest test_preprocessing.py -v
```

- `test_api.py`: FastAPI TestClient integration (endpoints, errors).
- Model/unit tests included.

## Dependencies & Notes

- **Python 3.8+**
- Battery data processed for voltage/temp/capacity/SOH/RUL.
- Logs: `*.log`, `logs/`.
- Customize: `FeatureEngineer(cycle_window=10)`, `DataCleaner(outlier_threshold=3.0)`.

## Troubleshooting

- Models not loading? Delete `models/*.joblib`, restart (auto-trains).
- Pipeline errors? Ensure CSV, check input features.
- Tests fail? Install deps in `venv_tests/`.

Enjoy battery prognostics! 🚀
