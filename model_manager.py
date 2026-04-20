import os
import joblib
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
from soh_model import SOHModel
from rul_model import RULModel
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from logger import get_logger

class ModelManager:
    """
    Centralized model management for loading, checking, and predicting with trained models.

    Handles:
    - Loading SOH and RUL models from disk
    - Checking model availability
    - Providing prediction methods
    - Error handling for missing models
    """

    def __init__(self, models_dir: str = 'models', log_category: str = 'ModelManager'):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.logger = get_logger(log_category)

        # Model instances
        self.soh_model: Optional[SOHModel] = None
        self.rul_model: Optional[RULModel] = None
        
        # Preprocessing pipeline
        self.cleaner: Optional[DataCleaner] = None
        self.fe: Optional[FeatureEngineer] = None

        # Load models on initialization
        self.load_models()
        self.load_preprocessing()

    def load_models(self) -> bool:
        """
        Load trained SOH and RUL models from disk.

        Returns:
            bool: True if both models loaded successfully, False otherwise
        """
        soh_loaded = self._load_soh_model()
        rul_loaded = self._load_rul_model()

        if soh_loaded and rul_loaded:
            self.logger.info("Both SOH and RUL models loaded successfully")
            return True
        else:
            self.logger.warning("Some models failed to load")
            return False

    def _load_soh_model(self) -> bool:
        """Load SOH model, trying multiple naming conventions."""
        model_paths = [
            self.models_dir / 'soh_model.joblib',  # Generic name
            self.models_dir / 'soh_B5.joblib',     # Battery-specific fallback
        ]

        for path in model_paths:
            if path.exists():
                try:
                    self.soh_model = SOHModel()
                    self.soh_model.load(str(path))
                    self.logger.info(f"SOH model loaded from {path}")
                    return True
                except Exception as e:
                    self.logger.error(f"Failed to load SOH model from {path}: {e}")
                    continue

        self.logger.warning("SOH model not found in any expected location")
        return False

    def _load_rul_model(self) -> bool:
        """Load RUL model, trying multiple naming conventions."""
        model_paths = [
            self.models_dir / 'rul_model.joblib',  # Generic name
            self.models_dir / 'rul_B5.joblib',     # Battery-specific fallback
        ]

        for path in model_paths:
            if path.exists():
                try:
                    self.rul_model = RULModel()
                    self.rul_model.load(str(path))
                    self.logger.info(f"RUL model loaded from {path}")
                    return True
                except Exception as e:
                    self.logger.error(f"Failed to load RUL model from {path}: {e}")
                    continue

        self.logger.warning("RUL model not found in any expected location")
        return False

    def load_preprocessing(self) -> bool:
        """
        Load fitted preprocessing pipeline (DataCleaner and FeatureEngineer).
        
        Returns:
            bool: True if both loaded successfully
        """
        cleaner_path = self.models_dir / "data_cleaner.joblib"
        fe_path = self.models_dir / "feature_engineer.joblib"
        
        try:
            if cleaner_path.exists():
                self.cleaner = joblib.load(cleaner_path)
                self.logger.info(f"DataCleaner loaded from {cleaner_path}")
            else:
                self.logger.warning(f"DataCleaner not found at {cleaner_path}")
                return False
                
            if fe_path.exists():
                self.fe = joblib.load(fe_path)
                self.logger.info(f"FeatureEngineer loaded from {fe_path}")
            else:
                self.logger.warning(f"FeatureEngineer not found at {fe_path}")
                return False
                
            return True
        except Exception as e:
            self.logger.error(f"Failed to load preprocessing pipeline: {e}")
            return False

    def is_ready(self) -> bool:
        """
        Check if both models and preprocessing are loaded and ready for prediction.

        Returns:
            bool: True if both models and preprocessing are available
        """
        return (self.soh_model is not None and 
                self.rul_model is not None and
                self.cleaner is not None and
                self.fe is not None)

    def predict_soh(self, X) -> float:
        """
        Predict SOH using loaded model.

        Args:
            X: Feature array for prediction

        Returns:
            float: Predicted SOH value

        Raises:
            RuntimeError: If SOH model not loaded
        """
        if self.soh_model is None:
            raise RuntimeError("SOH model not loaded. Train models first using trainer.py")

        prediction = self.soh_model.predict(X)
        return float(prediction[0]) if hasattr(prediction, '__len__') else float(prediction)

    def predict_rul(self, X) -> int:
        """
        Predict RUL using loaded model.

        Args:
            X: Feature array for prediction

        Returns:
            int: Predicted RUL value (cycles)

        Raises:
            RuntimeError: If RUL model not loaded
        """
        if self.rul_model is None:
            raise RuntimeError("RUL model not loaded. Train models first using trainer.py")

        prediction = self.rul_model.predict(X)
        return int(prediction[0]) if hasattr(prediction, '__len__') else int(prediction)

    def preprocess_and_predict(self, df_input: pd.DataFrame) -> Dict[str, float]:
        """
        Preprocess input data and make predictions for both SOH and RUL.
        
        Args:
            df_input: Raw input DataFrame with required columns
            
        Returns:
            Dict with 'soh' and 'rul' predictions
            
        Raises:
            RuntimeError: If preprocessing or models not ready
        """
        if not self.is_ready():
            raise RuntimeError("Models and preprocessing pipeline not loaded")
            
        try:
            # Aggregate voltage/temp same as training
            df_processed = df_input.copy()
            if 'chV' in df_processed and 'disV' in df_processed:
                df_processed['voltage'] = (df_processed['chV'] + df_processed['disV']) / 2
            if 'chT' in df_processed and 'disT' in df_processed:
                df_processed['temperature'] = (df_processed['chT'] + df_processed['disT']) / 2

            expected_cols = ['cycle', 'voltage', 'temperature', 'BCt']
            available_cols = [col for col in expected_cols if col in df_processed.columns]
            df_processed = df_processed[available_cols]

            # Preprocess using fitted pipeline
            df_clean = self.cleaner.transform(df_processed)
            df_feat = self.fe.transform(df_clean)

            # Extract features
            feat_cols = [c for c in df_feat.columns if c.startswith('feat_')]
            if not feat_cols:
                raise RuntimeError("No features generated from input data")

            X = df_feat[feat_cols].values

            # Log feature info for debugging
            self.logger.info(f"Input shape: {df_input.shape}, Features shape: {X.shape}")
            self.logger.info(f"Feature columns: {feat_cols}")
            self.logger.info(f"Feature stats - mean: {X.mean():.4f}, std: {X.std():.4f}, min: {X.min():.4f}, max: {X.max():.4f}")

            # Predict
            soh_real = float(self.predict_soh(X))
            rul_real = float(self.predict_rul(X))
            rul_real = float(np.clip(rul_real, 0.0, 1000.0))

            self.logger.info(f"Predictions - SOH: {soh_real:.4f}%, RUL: {rul_real:.0f} cycles")

            return {'soh': soh_real, 'rul': rul_real}
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            raise RuntimeError(f"Prediction failed: {e}")

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models.

        Returns:
            Dict with model status and metadata
        """
        info = {
            'soh_model_loaded': self.soh_model is not None,
            'rul_model_loaded': self.rul_model is not None,
            'models_ready': self.is_ready(),
        }

        if self.soh_model and hasattr(self.soh_model, 'model'):
            info['soh_features'] = getattr(self.soh_model.model, 'n_features_in_', 'unknown')

        if self.rul_model and hasattr(self.rul_model, 'model'):
            info['rul_features'] = getattr(self.rul_model.model, 'n_features_in_', 'unknown')

        return info

    def save_generic_models(self) -> bool:
        """
        Save currently loaded models with generic names for dashboard compatibility.

        This is a utility method to copy battery-specific models to generic names.
        """
        success = True

        if self.soh_model:
            try:
                generic_path = self.models_dir / 'soh_model.joblib'
                # Save with generic name
                joblib.dump(self.soh_model.model, generic_path)
                self.logger.info(f"Saved SOH model as {generic_path}")
            except Exception as e:
                self.logger.error(f"Failed to save generic SOH model: {e}")
                success = False

        if self.rul_model:
            try:
                generic_path = self.models_dir / 'rul_model.joblib'
                # Save with generic name
                joblib.dump(self.rul_model.model, generic_path)
                self.logger.info(f"Saved RUL model as {generic_path}")
            except Exception as e:
                self.logger.error(f"Failed to save generic RUL model: {e}")
                success = False

        return success