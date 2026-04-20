import os
import logging
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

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
batteries: List[str] = ['B5', 'B6', 'B7'],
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
        
        # NOTE: cleaner and fe are created per-battery in _preprocess_battery()
        # to avoid data leakage (fit only on train, not global data)
    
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
        Preprocess single battery with PROPER ORDERING to avoid data leakage:
        1. Load raw data
        2. Clean (impute/remove outliers on entire dataset - acceptable for data quality)
        3. Keep SOH/RUL targets UNSCALED 
        4. Engineer features on entire dataset (to avoid out-of-distribution test data)
        5. Split chronologically
        6. Extract fit models on train, but use same scalers for both
        
        CRITICAL: Use StandardScaler (more robust than MinMaxScaler to range differences)
        """
        self.logger.info(f"Preprocessing battery {battery_id}...")
        
        # Step 1: Load raw data
        loader = DataLoader(self.dataset_path)
        df_raw = loader.filter_battery(battery_id).select_columns(
            ['cycle', 'SOH', 'RUL', 'chV', 'chT', 'disV', 'disT', 'BCt']
        ).df
        df_raw['voltage'] = (df_raw['chV'] + df_raw['disV']) / 2
        df_raw['temperature'] = (df_raw['chT'] + df_raw['disT']) / 2
        df_raw = df_raw[['cycle', 'SOH', 'RUL', 'voltage', 'temperature', 'BCt']]
        
        if len(df_raw) < 20:
            raise DatasetError(f"Insufficient data for {battery_id}: {len(df_raw)} rows")
        
        self.logger.info(f"  Raw data: {df_raw.shape}")
        self.logger.info(f"  SOH range: {df_raw['SOH'].min():.2f} - {df_raw['SOH'].max():.2f}")
        
        # Step 2: Split chronologically before any fitted transformations to avoid leakage.
        split_idx = int(len(df_raw) * (1 - self.test_size))
        df_train_raw = df_raw.iloc[:split_idx].copy()
        df_test_raw = df_raw.iloc[split_idx:].copy()
        
        # Step 3: Fit cleaner on train data only, then apply to test.
        cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
        df_train_clean = cleaner.fit_transform(df_train_raw)
        df_test_clean = cleaner.transform(df_test_raw)
        
        self.logger.info(f"  Train after cleaning: {df_train_clean.shape}")
        self.logger.info(f"  Test after cleaning: {df_test_clean.shape}")
        
        # Step 4: Fit feature engineer on train data and transform test data.
        fe = FeatureEngineer(cycle_window=10, voltage_window=5)
        df_train_feat = fe.fit_transform(df_train_clean)
        df_test_feat = fe.transform(df_test_clean)
        
        # Explicitly remove target columns from feature matrix to prevent data leakage.
        X_train_df = df_train_feat.drop(columns=['SOH', 'RUL'], errors='ignore')
        X_test_df = df_test_feat.drop(columns=['SOH', 'RUL'], errors='ignore')
        
        feat_cols = [col for col in X_train_df.columns if col.startswith('feat_')]
        if not feat_cols:
            raise DatasetError(f"No features generated for {battery_id}")
        
        if any(col not in X_test_df.columns for col in feat_cols):
            raise DatasetError(f"Feature mismatch between train/test for {battery_id}")
        
        if any(col in ['SOH', 'RUL'] for col in X_train_df.columns):
            raise DatasetError(f"Target columns still present in training feature matrix for {battery_id}")
        if any(col in ['SOH', 'RUL'] for col in X_test_df.columns):
            raise DatasetError(f"Target columns still present in test feature matrix for {battery_id}")
        
        self.logger.info(f"  Generated {len(feat_cols)} features")
        
        X_train = X_train_df[feat_cols].values
        X_test = X_test_df[feat_cols].values
        y_soh_train = df_train_feat['SOH'].values
        y_soh_test = df_test_feat['SOH'].values
        y_rul_train = df_train_feat['RUL'].values
        y_rul_test = df_test_feat['RUL'].values
        
        self.logger.info(f"  Train: {X_train.shape}, SOH={y_soh_train.min():.2f}-{y_soh_train.max():.2f}")
        self.logger.info(f"  Test: {X_test.shape}, SOH={y_soh_test.min():.2f}-{y_soh_test.max():.2f}")
        
        # Persist preprocessing for generic inference later
        self.cleaner = cleaner
        self.fe = fe
        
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
        
        # Save with battery-specific name
        model_path = self.models_dir / f"{model_name.lower()}_{battery_id}.joblib"
        model.save(str(model_path))
        self.logger.info(f"Saved {model_name} model: {model_path}")
        
        # Also save with generic name for dashboard compatibility (use first battery as default)
        if battery_id == self.batteries[0]:  # Only save generic for first battery
            generic_path = self.models_dir / f"{model_name.lower()}_model.joblib"
            model.save(str(generic_path))
            self.logger.info(f"Saved {model_name} model (generic): {generic_path}")
            
            # Save preprocessing pipeline for prediction consistency
            if model_name == 'SOH':  # Save once per battery
                cleaner_path = self.models_dir / "data_cleaner.joblib"
                fe_path = self.models_dir / "feature_engineer.joblib"
                joblib.dump(self.cleaner, cleaner_path)
                joblib.dump(self.fe, fe_path)
                self.logger.info(f"Saved preprocessing pipeline: {cleaner_path}, {fe_path}")
        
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
    trainer = ModelTrainer('Battery_dataset.csv', batteries=['B5', 'B6', 'B7'])
    metrics = trainer.train_all()
    print("Training completed. Metrics:", metrics)

