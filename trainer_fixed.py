import os
import logging
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from pathlib import Path

# Project imports
from data_loader import DataLoader
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from soh_model import SOHModel
from rul_model import RULModel
from sklearn.metrics import mean_squared_error, r2_score

class DatasetError(Exception):
    """
    Raised when dataset is missing or corrupted.
    """
    pass

class ModelTrainer:
    def __init__(
        self, 
        dataset_path: str, 
        batteries: List[str] = ['B5'], 
        test_size: float = 0.2,
        log_dir: str = 'logs',
        models_dir: str = 'models'
    ):
        self.dataset_path = dataset_path
        self.batteries = batteries
        self.test_size = test_size
        self.log_dir = Path(log_dir)
        self.models_dir = Path(models_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        
        # Setup logger
        log_file = self.log_dir / 'trainer.log'
        self.logger = logging.getLogger('ModelTrainer')
        if not self.logger.handlers:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        
        self.logger.info(f"ModelTrainer initialized: dataset={dataset_path}, batteries={batteries}")
        
        # Pipeline components
        self.cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
        self.fe = FeatureEngineer(cycle_window=10, voltage_window=5)
    
    def _validate_dataset(self) -> None:
        """
        Validate dataset exists and has required structure. Raises DatasetError if invalid.
        """
        self.logger.info("Validating dataset...")
        if not os.path.exists(self.dataset_path):
            raise DatasetError(f"Dataset missing: {self.dataset_path}")
        
        loader = DataLoader(self.dataset_path)
        if loader.df.empty:
            raise DatasetError("Dataset is empty")
        
        if 'battery_id' not in loader.df.columns:
            raise DatasetError("Dataset missing 'battery_id' column")
        
        valid_batteries = loader.df['battery_id'].unique()
        missing_bats = [b for b in self.batteries if b not in valid_batteries]
        if missing_bats:
            raise DatasetError(f"Missing batteries in dataset: {missing_bats}")
        
        self.logger.info(f"Dataset valid: shape={loader.df.shape}, batteries={list(valid_batteries)}")
    
    def _preprocess_battery(self, battery_id: str) -> Dict[str, np.ndarray]:
        """
        Preprocess single battery: load->clean->engineer->split->X/y for SOH/RUL.
        """
        self.logger.info(f"Preprocessing battery {battery_id}...")
        
        # Load and prepare raw data
        loader = DataLoader(self.dataset_path)
        df_raw = loader.filter_battery(battery_id).select_columns(
            ['cycle', 'SOH', 'RUL', 'chV', 'disV', 'chT', 'disT', 'BCt']
        ).df
        
        # Aggregate voltage/temp
        df_raw['voltage'] = (df_raw['chV'] + df_raw['disV']) / 2
        df_raw['temperature'] = (df_raw['chT'] + df_raw['disT']) / 2
        df_raw = df_raw[['cycle', 'SOH', 'RUL', 'voltage', 'temperature', 'BCt']]
        
        if len(df_raw) < 10:
            raise DatasetError(f"Insufficient data for {battery_id}: {len(df_raw)} rows")
        
        # Pipeline
        df_clean = self.cleaner.fit_transform(df_raw)
        df_features = self.fe.fit_transform(df_clean)
        
        # Extract feat_ cols
        feat_cols = [col for col in df_features.columns if col.startswith('feat_')]
        if not feat_cols:
            raise DatasetError(f"No features generated for {battery_id}")
        
        X = df_features[feat_cols].values
        y_soh = df_features['SOH'].values
        y_rul = df_features['RUL'].values
        
        # Split (time-ordered)
        split_idx = int(len(X) * (1 - self.test_size))
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_soh_train = y_soh[:split_idx]
        y_soh_test = y_soh[split_idx:]
        y_rul_train = y_rul[:split_idx]
        y_rul_test = y_rul[split_idx:]
        
        self.logger.info(f"{battery_id} preprocessed: X.shape={X.shape}, train/test={len(X_train)}/{len(X_test)}")
        
        return {
            'X_train': X_train, 'X_test': X_test,
            'y_soh_train': y_soh_train, 'y_soh_test': y_soh_test,
            'y_rul_train': y_rul_train, 'y_rul_test': y_rul_test
        }
    
    def _train_and_evaluate(self, X_train, X_test, y_train, y_test, model_cls, model_name, battery_id):
        """
        Train model, evaluate, log metrics, save.
        """
        model = model_cls()
        model.train(X_train, y_train)
        
        # Predict and metrics
        y_pred_test = model.predict(X_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_r2 = r2_score(y_test, y_pred_test)
        
        self.logger.info(f"{battery_id} {model_name}: test_rmse={test_rmse:.4f}, test_r2={test_r2:.4f}")
        
        # Save
        model_path = self.models_dir / f"{model_name.lower()}_{battery_id}.joblib"
        model.save(str(model_path))
        self.logger.info(f"Saved {model_name} model: {model_path}")
        
        return {'test_rmse': test_rmse, 'test_r2': test_r2}
    
    def train_all(self) -> Dict[str, Dict]:
        """
        Train SOH and RUL models for all batteries. Returns metrics.
        """
        self._validate_dataset()
        
        all_metrics = {}
        for battery_id in self.batteries:
            data = self._preprocess_battery(battery_id)
            
            # Train SOH
            soh_metrics = self._train_and_evaluate(
                data['X_train'], data['X_test'],
                data['y_soh_train'], data['y_soh_test'],
                SOHModel, 'SOH', battery_id
            )
            
            # Train RUL
            rul_metrics = self._train_and_evaluate(
                data['X_train'], data['X_test'],
                data['y_rul_train'], data['y_rul_test'],
                RULModel, 'RUL', battery_id
            )
            
            all_metrics[battery_id] = {'SOH': soh_metrics, 'RUL': rul_metrics}
        
        self.logger.info("All training complete.")
        return all_metrics

if __name__ == "__main__":
    trainer = ModelTrainer('Battery_dataset.csv', batteries=['B0005'])
    metrics = trainer.train_all()
    print("Training completed. Metrics:", metrics)

