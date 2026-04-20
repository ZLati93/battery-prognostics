import logging
import os
import joblib
import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional, Any, Tuple
from pathlib import Path
from sklearn.exceptions import NotFittedError
import warnings

# Local imports
from data_loader import DataLoader
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from logger import get_logger
from soh_model import SOHModel
from rul_model import RULModel
from schemas import PredictionRequest, CombinedResponse, BatteryType
from model_utils import rmse, mae, time_execution

class PredictionPipeline:
    """
    PredictionPipeline integrates the full ML workflow:
    DataLoader → DataCleaner → FeatureEngineer → Models (SOH/RUL) → API.
    
    Features:
    - Modular components with configurable params
    - Stage-by-stage validation and logging
    - Reproducibility (seeds, param logging, save/load)
    - API-ready prediction (single row or full battery)
    
    Usage:
        pipe = PredictionPipeline('Battery_dataset.csv', model_dir='models/')
        preds = pipe.run_full_pipeline('B0005')
        resp = pipe.predict_api(PredictionRequest(battery_id='B0005', cycle=100, voltage=3.8, temperature=25.0))
    """
    
    def __init__(
        self,
        file_path: str,
        model_dir: str = 'models/',
        cleaner_params: Optional[Dict[str, Any]] = None,
        fe_params: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        log_file: str = 'pipeline.log'
    ):
        """
        Initialize pipeline, load components and models.
        
        Args:
            file_path: Dataset CSV path.
            model_dir: Dir for SOH/RUL models (load if exist).
            cleaner_params: Dict for DataCleaner (e.g., {'impute_method': 'mean'}).
            fe_params: Dict for FeatureEngineer (e.g., {'cycle_window': 10}).
            seed: Random seed for repro.
            log_file: Pipeline log.
        """
        # Reproducibility
        np.random.seed(seed)
        
        # Setup central logger
        self._setup_logging(log_file)
        self.logger = logging.getLogger('PredictionPipeline')
        self.seed = seed
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        # Log config
        self.logger.info(f"Pipeline init: seed={seed}, data={file_path}, models={model_dir}")
        self.logger.info(f"Cleaner params: {cleaner_params or {}}")
        self.logger.info(f"FE params: {fe_params or {}}")
        
        # Components
        self.file_path = file_path
        cleaner_params = cleaner_params or {'impute_method': 'mean', 'outlier_threshold': 3.0}
        fe_params = fe_params or {'cycle_window': 10, 'voltage_window': 5}
        
        self._loader = DataLoader(file_path)
        self._cleaner = DataCleaner(**cleaner_params)
        self._fe = FeatureEngineer(**fe_params)
        self._soh_model = SOHModel(str(self.model_dir / 'soh_model.joblib'))
        self._rul_model = RULModel(str(self.model_dir / 'rul_model.joblib'))
        
        # Load models if available
        self._try_load_models()
        
        self.fitted_features_ = None  # Track feat cols from fit
    
    def _setup_logging(self, log_file: str):
        """Setup central pipeline logger."""
        logger = logging.getLogger('PredictionPipeline')
        if not logger.handlers:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
    
    def _try_load_models(self):
        """Load pre-trained models, warn if missing."""
        soh_path = self.model_dir / 'soh_model.joblib'
        rul_path = self.model_dir / 'rul_model.joblib'
        
        if soh_path.exists():
            self._soh_model.load(str(soh_path))
            self.logger.info("SOH model loaded")
        else:
            warnings.warn(f"SOH model not found: {soh_path}. Train first.")
        
        if rul_path.exists():
            self._rul_model.load(str(rul_path))
            self.logger.info("RUL model loaded")
        else:
            warnings.warn(f"RUL model not found: {rul_path}. Train first.")
    
    def _validate_stage(self, stage_name: str, data_in: Any, data_out: Any) -> None:
        """Validate stage: shapes, NaNs, infs - HARDENED for production."""
        self.logger.info(f"{stage_name}: in_shape={getattr(data_in, 'shape', 'N/A')}, "
                        f"out_shape={getattr(data_out, 'shape', 'N/A')}")
        
        if hasattr(data_out, 'isnull'):
            nans = data_out.isnull().sum().sum()
            infs = np.isinf(data_out.select_dtypes(include=[np.number])).sum().sum()
            if nans > 0 or infs > 0:
                self.logger.error(f"{stage_name} FAILED: {nans} NaNs, {infs} Infs detected!")
                raise ValueError(f"Pipeline validation failed at {stage_name}: NaN/inf values present")
            else:
                self.logger.info(f"{stage_name}: Validation PASS")
    
    @time_execution
    def run_full_pipeline(self, battery_id: str) -> Dict[str, Any]:
        """
        Run complete pipeline for battery.
        
        Returns:
            {'soh': float, 'rul': float, 'features_shape': tuple, 'logs': str}
        """
        try:
            # Stage 1: Load
            df_raw = self._loader.filter_battery(battery_id).select_columns(
                ['cycle', 'SOH', 'RUL', 'chV', 'disV', 'chT', 'disT', 'BCt']
            ).df
            self._validate_stage('LOAD', None, df_raw)
            
            # Stage 2: Clean
            df_clean = self._cleaner.fit_transform(df_raw)
            self._validate_stage('CLEAN', df_raw, df_clean)
            
            # Stage 3: Features - now sanitized
            df_features = self._fe.fit_transform(df_clean)
            self._validate_stage('FE', df_clean, df_features)
            self.fitted_features_ = [col for col in df_features.columns if col.startswith('feat_')]
            
            # Final X validation before model
            X = df_features[self.fitted_features_].values
            if np.isinf(X).any() or np.isnan(X).any():
                raise ValueError("Features contain inf/NaN after sanitization")
            if not self.fitted_features_:
                raise ValueError("No features generated")
            
            # Stage 5: Predict (check fitted)
            if not self._soh_model.is_fitted:
                raise NotFittedError("SOH model not fitted")
            if not self._rul_model.is_fitted:
                raise NotFittedError("RUL model not fitted")
            
            soh_pred = self._soh_model.predict(X)
            rul_pred = self._rul_model.predict(X)
            
            self._validate_stage('PREDICT', X, {'soh': soh_pred, 'rul': rul_pred})
            
            result = {
                'battery_id': battery_id,
                'soh_mean': float(np.mean(soh_pred)),
                'rul_mean': int(np.mean(rul_pred)),
                'soh_std': float(np.std(soh_pred)),
                'rul_std': float(np.std(rul_pred)),
                'features_shape': X.shape,
                'n_cycles': len(X)
            }
            self.logger.info(f"Pipeline complete for {battery_id}: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Pipeline failed for {battery_id}: {str(e)}")
            raise
    
    def predict_api(self, request: PredictionRequest) -> CombinedResponse:
        """
        API prediction for single cycle data point.
        Builds minimal df, engineers features (uses fitted or fits).
        
        Args:
            request: Pydantic PredictionRequest.
        """
        # Build single row df with only predictor fields
        df_single = pd.DataFrame([{
            'battery_id': getattr(request.battery_id, 'value', str(request.battery_id)),
            'cycle': request.cycle,
            'voltage': request.voltage,
            'temperature': request.temperature,
            'chV': request.voltage,
            'disV': request.voltage * 0.95,
            'chT': request.temperature,
            'disT': request.temperature + 2,
            'BCt': 2.0    # Mock capacity
        }])
        
        # Pipeline (will fit if needed)
        df_clean = self._cleaner.fit_transform(df_single)
        df_features = self._fe.fit_transform(df_clean)
        
        feat_cols = [col for col in df_features.columns if col.startswith('feat_')]
        if not feat_cols:
            raise ValueError("No features for prediction")
        X = df_features[feat_cols].values
        
        # Predict
        soh = float(self._soh_model.predict(X)[0])
        rul = int(self._rul_model.predict(X)[0])
        
        self.logger.info(f"API pred: {request.battery_id} cycle={request.cycle} -> SOH={soh:.2f}, RUL={rul}")
        return CombinedResponse(soh=soh, rul=rul)
    
    def save(self, path: str):
        """Save pipeline state (models, fitted params)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            'cleaner': self._cleaner,
            'fe': self._fe,
            'soh_model': self._soh_model.model,
            'rul_model': self._rul_model.model,
            'fitted_features_': self.fitted_features_,
            'config': {
                'file_path': self.file_path,
                'seed': self.seed,
                'model_dir': str(self.model_dir)
            }
        }
        joblib.dump(state, path)
        self.logger.info(f"Pipeline saved: {path}")
    
    def load(self, path: str):
        """Load pipeline state."""
        state = joblib.load(path)
        self._cleaner = state['cleaner']
        self._fe = state['fe']
        self._soh_model.model = state['soh_model']
        self._rul_model.model = state['rul_model']
        self.fitted_features_ = state['fitted_features_']
        self.logger.info(f"Pipeline loaded: {path}")

# Demo
if __name__ == "__main__":
    try:
        print("Testing PredictionPipeline...")
        pipe = PredictionPipeline('Battery_dataset.csv', model_dir='models/')
        
        # Full battery pred (requires trained models)
        print("\n=== Full Pipeline ===")
        result = pipe.run_full_pipeline('B0005')
        print(result)
        
        # API single pred
        print("\n=== API Prediction ===")
        req = PredictionRequest(battery_id='B0005', cycle=100, voltage=3.8, temperature=25.0)
        resp = pipe.predict_api(req)
        print(resp)
        
        print("Pipeline test complete!")
    except Exception as e:
        print(f"Demo error (expected if models missing): {e}")

