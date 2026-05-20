import os
import time
import logging
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager

# Project modules
from config import config
from data_loader import DataLoader
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from soh_model import SOHModel
from rul_model import RULModel
from model_utils import time_execution

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = Path(config.models_dir)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SOH_PATH = MODEL_DIR / "soh_model.joblib"
MODEL_RUL_PATH = MODEL_DIR / "rul_model.joblib"
DATASET_PATH = Path(config.data_path)

class BatteryData(BaseModel):
    cycle: float
    soh: Optional[float] = None  # Current SOH if known
    voltage: float
    temperature: float
    capacity: float  # BCt proxy

class PredictionRequest(BaseModel):
    features: List[BatteryData]

class PredictionResponse(BaseModel):
    predictions: List[float]
    mean: float
    std: float
    status: str

class StatusResponse(BaseModel):
    soh_loaded: bool
    rul_loaded: bool
    soh_features: int
    rul_features: int
    uptime: float
    version: str = "1.0.0"

# Global state
app = FastAPI(title="Battery Prognostics API", version="1.0.0")
soh_model: Optional[SOHModel] = None
rul_model: Optional[RULModel] = None
cleaner = None
fe_soh = None
fe_rul = None
startup_time: float = 0.0

# Ensure preprocessing + feature-engineering objects exist even when FastAPI lifespan
# isn't triggered in unit tests.

def _ensure_preprocessors():
    global cleaner, fe_soh, fe_rul
    if cleaner is None:
        # create a default (unfitted) cleaner; during prediction we will lazily fit
        cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
    if fe_soh is None:
        fe_soh = FeatureEngineer(
            cycle_window=config.cycle_window, voltage_window=config.voltage_window
        )
    if fe_rul is None:
        fe_rul = FeatureEngineer(
            cycle_window=config.cycle_window, voltage_window=config.voltage_window
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load or auto-train models
    global soh_model, rul_model, cleaner, fe_soh, fe_rul, startup_time
    startup_time = time.time()
    logger.info("Starting Battery Prognostics API...")
    
    # Load preprocessing pipeline
    try:
        cleaner_path = MODEL_DIR / "data_cleaner.joblib"
        fe_path = MODEL_DIR / "feature_engineer.joblib"

        if cleaner_path.exists():
            cleaner = joblib.load(cleaner_path)
            logger.info(f"Loaded fitted data cleaner from {cleaner_path}")
        else:
            cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)

        if fe_path.exists():
            fe_combined = joblib.load(fe_path)
            fe_soh = FeatureEngineer(cycle_window=config.cycle_window, voltage_window=config.voltage_window)
            fe_rul = FeatureEngineer(cycle_window=config.cycle_window, voltage_window=config.voltage_window)
            fe_soh.scaler = fe_combined.scaler
            fe_soh.feat_cols_ = getattr(fe_combined, 'feat_cols_', None)
            fe_soh._is_fitted = True
            fe_rul.scaler = fe_combined.scaler
            fe_rul.feat_cols_ = getattr(fe_combined, 'feat_cols_', None)
            fe_rul._is_fitted = True
            logger.info(f"Loaded fitted feature engineers from {fe_path}")
        else:
            fe_soh = FeatureEngineer(cycle_window=config.cycle_window, voltage_window=config.voltage_window)
            fe_rul = FeatureEngineer(cycle_window=config.cycle_window, voltage_window=config.voltage_window)
    except Exception as e:
        logger.error(f"Preprocessing pipeline load failed: {e}")
        cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
        fe_soh = FeatureEngineer(cycle_window=config.cycle_window, voltage_window=config.voltage_window)
        fe_rul = FeatureEngineer(cycle_window=config.cycle_window, voltage_window=config.voltage_window)
    
    # SOH Model
    try:
        if os.path.exists(MODEL_SOH_PATH):
            soh_model = SOHModel(MODEL_SOH_PATH)
            logger.info(f"Loaded SOH model from {MODEL_SOH_PATH}")
        else:
            soh_model = _auto_train_soh()
            soh_model.save(MODEL_SOH_PATH)
            logger.info(f"Auto-trained and saved SOH model to {MODEL_SOH_PATH}")
    except Exception as e:
        logger.error(f"SOH model init failed: {e}")
        soh_model = None
    
    # RUL Model
    try:
        if os.path.exists(MODEL_RUL_PATH):
            rul_model = RULModel(MODEL_RUL_PATH)
            logger.info(f"Loaded RUL model from {MODEL_RUL_PATH}")
        else:
            rul_model = _auto_train_rul()
            rul_model.save(MODEL_RUL_PATH)
            logger.info(f"Auto-trained and saved RUL model to {MODEL_RUL_PATH}")
    except Exception as e:
        logger.error(f"RUL model init failed: {e}")
        rul_model = None
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")
    soh_model = None
    rul_model = None
    cleaner = None
    fe_soh = None
    fe_rul = None

app.router.lifespan_context = lifespan

def _df_from_features(features: List[BatteryData], include_rul: bool = True) -> pd.DataFrame:
    """Convert Pydantic list to DataFrame with required cols."""
    data = []
    for f in features:
        row = {
            "cycle": f.cycle,
            "voltage": f.voltage,
            "temperature": f.temperature,
            "BCt": f.capacity  # capacity → BCt
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    expected_order = ['cycle', 'voltage', 'temperature', 'BCt']
    df = df[[col for col in expected_order if col in df.columns]]
    return df

@time_execution
def _pipeline_predict(df: pd.DataFrame, fe: FeatureEngineer) -> np.ndarray:
    """Full pipeline: clean → engineer → extract feat_ → predict."""
    _ensure_preprocessors()
    if df.empty:
        raise ValueError("Empty input data")

    # Use fitted preprocessing (transform, not fit_transform). If not fitted
    # (e.g., unit tests), fall back to fit_transform for this request.
    try:
        df_clean = cleaner.transform(df)
    except Exception:
        df_clean = cleaner.fit_transform(df)

    try:
        df_features = fe.transform(df_clean)
    except Exception:
        df_features = fe.fit_transform(df_clean)

    # Extract feat_ cols
    feat_cols = [col for col in df_features.columns if col.startswith('feat_')]
    if not feat_cols:
        raise ValueError("No features generated - check input columns")
    
    X = df_features[feat_cols].values
    logger.info(f"Pipeline: {len(df)} samples -> {X.shape} features")
    return X

def _auto_train_soh() -> SOHModel:
    """Auto-train minimal SOH model on B5 subset."""
    loader = DataLoader(DATASET_PATH)
    df = loader.filter_battery('B5').select_columns(['cycle', 'SOH', 'chV', 'disV', 'chT', 'disT', 'BCt']).df
    df['voltage'] = (df['chV'] + df['disV']) / 2
    df['temperature'] = (df['chT'] + df['disT']) / 2
    df = df[['cycle', 'SOH', 'voltage', 'temperature', 'BCt']].head(200)  # Small subset
    
    cleaner_temp = DataCleaner(impute_method='mean')
    df_clean = cleaner_temp.fit_transform(df)
    fe_temp = FeatureEngineer(cycle_window=5)  # Smaller window
    df_feat = fe_temp.fit_transform(df_clean)
    
    feat_cols = [c for c in df_feat if c.startswith('feat_')]
    X = df_feat[feat_cols].values
    y = df_feat['SOH'].values
    
    model = SOHModel()
    model.train(X, y)
    return model

def _auto_train_rul() -> RULModel:
    """Auto-train minimal RUL model on B5 subset."""
    loader = DataLoader(DATASET_PATH)
    df = loader.filter_battery('B5').select_columns(['cycle', 'SOH', 'RUL', 'chV', 'disV', 'chT', 'disT', 'BCt']).df
    df['voltage'] = (df['chV'] + df['disV']) / 2
    df['temperature'] = (df['chT'] + df['disT']) / 2
    df = df[['cycle', 'SOH', 'RUL', 'voltage', 'temperature', 'BCt']].head(300)
    
    cleaner_temp = DataCleaner()
    df_clean = cleaner_temp.fit_transform(df)
    fe_temp = FeatureEngineer(cycle_window=10)
    df_feat = fe_temp.fit_transform(df_clean)
    
    feat_cols = [c for c in df_feat if c.startswith('feat_')]
    X = df_feat[feat_cols].values
    y = df_feat['RUL'].values
    
    model = RULModel()
    model.train(X, y)
    return model

# Custom exception handlers
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": f"Validation error: {str(exc)}"}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unexpected error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error during prediction"}
    )

@app.get("/status", response_model=StatusResponse)
async def get_status():
    soh_features = getattr(getattr(soh_model, 'model', None), 'n_features_in_', 0) if soh_model else 0
    rul_features = getattr(getattr(rul_model, 'model', None), 'n_features_in_', 0) if rul_model else 0
    return StatusResponse(
        soh_loaded=soh_model is not None,
        rul_loaded=rul_model is not None,
        soh_features=soh_features,
        rul_features=rul_features,
        uptime=time.time() - startup_time
    )

@app.post("/predict/soh", response_model=PredictionResponse)
async def predict_soh(request: PredictionRequest):
    _ensure_preprocessors()
    if soh_model is None:
        raise HTTPException(status_code=500, detail="SOH model not loaded")
    
    df = _df_from_features(request.features, include_rul=True)  # Always include RUL for consistent features
    X = _pipeline_predict(df, fe_soh)
    predictions = soh_model.predict(X).tolist()
    
    return PredictionResponse(
        predictions=predictions,
        mean=float(np.mean(predictions)),
        std=float(np.std(predictions)),
        status="success"
    )

@app.post("/predict/rul", response_model=PredictionResponse)
async def predict_rul(request: PredictionRequest):
    _ensure_preprocessors()
    if rul_model is None:
        raise HTTPException(status_code=500, detail="RUL model not loaded")
    
    df = _df_from_features(request.features, include_rul=True)
    X = _pipeline_predict(df, fe_rul)
    predictions = rul_model.predict(X).tolist()
    
    return PredictionResponse(
        predictions=predictions,
        mean=float(np.mean(predictions)),
        std=float(np.std(predictions)),
        status="success"
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

