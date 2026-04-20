import pandas as pd
import numpy as np
from typing import Optional, List
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from logger import get_logger
from functools import wraps
import time
import warnings
from data_loader import DataLoader
from data_cleaner import DataCleaner

def log_execution_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        logger = get_logger('preprocessing')
        logger.info(f"Starting {func.__name__}")
        
        result = func(*args, **kwargs)
        
        end_time = time.time()
        duration = end_time - start_time
        logger.info(f"Finished {func.__name__} in {duration:.4f}s")
        return result
    return wrapper

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    FeatureEngineer for battery degradation analysis.
    
    Generates derived features from battery cycle data:
    - Cycle trends (rolling means, lags)
    - Degradation rates (SOH pct_change, capacity fade)
    - Voltage/Temp deltas (delta_v, delta_t for discharge patterns)
    - Capacity ratio (capacity/initial for fade tracking)
    - Normalizes new features with StandardScaler for ML.
    
    Expects cleaned data from DataLoader + DataCleaner (numerical cols, no extreme outliers).
    Handles optional cols: 'voltage', 'temperature', 'capacity', 'current'.
    
    Pipeline integration example:
        loader = DataLoader('Battery_dataset.csv')
        df_raw = loader.filter_battery('B5').select_columns(['cycle', 'SOH', 'voltage', 'temperature']).df
        cleaner = DataCleaner(impute_method='mean')
        cleaned = cleaner.fit_transform(df_raw)
        fe = FeatureEngineer(cycle_window=10, voltage_window=5)
        features_df = fe.fit_transform(cleaned)
        # New feats: feat_cycle_trend, feat_soh_degradation_rate, feat_delta_v, feat_capacity_ratio_norm, etc.
    
    Logs to feature_engineering.log.
    """
    
    def __init__(
        self,
        cycle_window: int = 10,
        voltage_window: int = 5,
        log_file: str = 'feature_engineering.log',
        required_columns: List[str] = ['cycle']
    ):
        self.cycle_window = cycle_window
        self.voltage_window = voltage_window
        self.log_file = log_file  # Kept for compat
        self.required_columns = required_columns
        self.logger = get_logger('preprocessing')
        self.logger.info(f"FeatureEngineer initialized: cycle_win={self.cycle_window}, "
                        f"volt_win={self.voltage_window}")
        self._is_fitted = False
        self.scaler = None
        self.feat_cols_ = None
    
    def safe_pct_change(self, series: pd.Series, clip_range: tuple = (-10, 10)) -> pd.Series:
        """
        Safe pct_change that prevents inf from divide-by-zero.
        
        Args:
            series: Input pandas Series
            clip_range: Tuple of (min, max) values to clip the result
            
        Returns:
            Series with safe percentage changes
        """
        diff = series.diff()
        denom = series.shift(1).replace(0, np.nan).fillna(1e-8)
        pct = diff / denom
        pct = np.clip(pct, clip_range[0], clip_range[1])
        return pct.fillna(0).bfill()
    

    @log_execution_time
    def validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate input schema, data quality (dups, NaNs), and log summary.
        
        Enhanced for robustness: checks dups/NaNs, basic stats.
        
        Args:
            df: Input pandas DataFrame (from DataLoader/Cleaner).
            
        Returns:
            Validated DataFrame.
            
        Raises:
            ValueError: Missing required columns or invalid data.
        """
        # Check required columns
        missing = [col for col in self.required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Log schema
        available = df.columns.tolist()
        shape = df.shape
        dtypes = df.dtypes.to_dict()
        self.logger.info(f"Schema validated: shape={shape}, columns={available}, dtypes={dtypes}")
        
        # Check duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_rows:
            self.logger.warning(f"Removed {initial_rows - len(df)} duplicate rows")
        
        # Check and handle NaNs + Infs (enhanced)
        nan_pct = df.isnull().mean() * 100
        inf_mask = np.isinf(df.select_dtypes(include=[np.number]))
        inf_count = inf_mask.sum().sum()
        if nan_pct.sum() > 0 or inf_count > 0:
            self.logger.info(f"NaN %: {nan_pct[nan_pct > 0].to_dict()}, Infs: {inf_count}")
            num_cols = df.select_dtypes(include=[np.number]).columns
            # Replace inf first
            df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
            # Fillna
            df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
            self.logger.info("Input sanitized: inf/NaN → mean")
        
        # Basic stats
        stats = df.describe()
        self.logger.info(f"Data stats:\\n{stats.round(3)}")
        
        # Optional columns warning
        optionals = ['voltage', 'current', 'temperature', 'capacity', 'RUL']
        missing_opt = [col for col in optionals if col not in available]
        if missing_opt:
            self.logger.warning(f"Optional columns missing: {missing_opt}. Some features skipped.")
        
        return df
    
    def _generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate battery-specific features with domain logic.
        
        Core features:
        - feat_cycle_trend: Rolling avg cycles (smooth trend)
        - feat_cycle_delta: Cycle increment per row
        - feat_delta_v: Voltage diff (discharge curve shape)
        - feat_delta_t: Temp diff (thermal runaway proxy)
        - feat_capacity_ratio: Capacity/initial (Q fade indicator)
        
        Handles optionals, fills NaN, normalizes new feats (fit or transform mode).
        
        Args:
            df: Validated DataFrame.
            
        Returns:
            DataFrame with prefixed 'feat_' columns (normalized).
        """
        try:
            df_out = df.copy()
            
            # Always required: cycle-based features
            df_out['feat_cycle_trend'] = df_out['cycle'].rolling(window=self.cycle_window, min_periods=1).mean().bfill().fillna(0)
            df_out['feat_cycle_lag'] = df_out['cycle'].diff().fillna(0)
            df_out['feat_cycle_delta'] = df_out['cycle'].diff().fillna(0)
            
            # Optional voltage features
            if 'voltage' in df_out.columns:
                df_out['feat_voltage_avg'] = df_out['voltage'].rolling(window=self.voltage_window, min_periods=1).mean().bfill().fillna(0)
                df_out['feat_voltage_std'] = df_out['voltage'].rolling(window=self.voltage_window, min_periods=1).std().fillna(0)
                df_out['feat_delta_v'] = df_out['voltage'].diff().fillna(0)  # delta_v: voltage change indicator
                df_out['feat_voltage_trend'] = df_out['voltage'].rolling(window=self.voltage_window, min_periods=1).mean().bfill().fillna(0)
            
            # Optional temperature features
            if 'temperature' in df_out.columns:
                df_out['feat_temperature_avg'] = df_out['temperature'].rolling(window=self.voltage_window, min_periods=1).mean().bfill().fillna(0)
                df_out['feat_delta_t'] = df_out['temperature'].diff().fillna(0)  # thermal stress proxy
                df_out['feat_temperature_trend'] = df_out['temperature'].rolling(window=self.voltage_window, min_periods=1).mean().bfill().fillna(0)
            
            # Capacity ratio/fade with guard using actual capacity features only
            capacity_cols = ['capacity', 'BCt']
            cap_col = next((col for col in capacity_cols if col in df_out.columns), None)
            if cap_col:
                initial_cap = df_out[cap_col].iloc[0]
                if initial_cap > 0:
                    df_out['feat_capacity_ratio'] = df_out[cap_col] / initial_cap
                    df_out['feat_capacity_fade'] = 1 - df_out['feat_capacity_ratio']
                else:
                    self.logger.warning(f"Initial {cap_col}=0, setting capacity_ratio=1.0")
                    df_out['feat_capacity_ratio'] = 1.0
                    df_out['feat_capacity_fade'] = 0.0
            
            # SANITIZATION LAYER - Critical fix for inf/NaN/extremes
            def sanitize_features(df: pd.DataFrame) -> pd.DataFrame:
                feat_cols = [col for col in df.columns if col.startswith('feat_')]
                if feat_cols:
                    # Replace inf/-inf with NaN, then fillna(0)
                    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)
                    df[feat_cols] = df[feat_cols].fillna(0)
                    # Clip extreme values (safe for scaler)
                    lower, upper = -10, 10
                    df[feat_cols] = np.clip(df[feat_cols], lower, upper)
                    # Final inf check
                    if np.isinf(df[feat_cols]).any().any():
                        raise ValueError("Sanitization failed: inf values remain")
                self.logger.info(f"Sanitized {len(feat_cols)} features: inf/NaN clipped")
                return df
            
            df_out = sanitize_features(df_out)
            
            # Normalize feat columns (fit if self.scaler None else transform) - NOW SAFE
            feat_cols = [col for col in df_out.columns if col.startswith('feat_')]
            if feat_cols:
                if np.isinf(df_out[feat_cols]).any().any():
                    raise RuntimeError("Inf detected pre-scaler - sanitization failed")
                if hasattr(self, 'scaler') and self.scaler is not None:
                    # Transform mode
                    df_out[feat_cols] = self.scaler.transform(df_out[feat_cols])
                else:
                    # Fit mode
                    scaler = StandardScaler()
                    df_out[feat_cols] = scaler.fit_transform(df_out[feat_cols])
                    self.scaler = scaler
                    self.feat_cols_ = feat_cols
            
            self.logger.info(f"Generated/normalized {len(feat_cols)} features")
            return df_out
        except Exception as e:
            self.logger.error(f"Feature generation failed: {str(e)}")
            raise RuntimeError(f"Feature generation error: {str(e)}") from e
    
    @log_execution_time
    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        """
        Full pipeline: validate → generate → normalize.
        
        Fits scalers on data, transforms.
        
        Args:
            X: Input DataFrame.
            y: Ignored (sklearn compat).
            
        Returns:
            Enhanced features DataFrame.
            
        Raises:
            RuntimeError: Pipeline failure.
        """
        try:
            df = X.copy()
            self.logger.info("="*50)
            self.logger.info("Starting FeatureEngineer pipeline")
            initial_shape = df.shape
            
            df = self.validate_schema(df)
            df = self._generate_features(df)
            
            final_shape = df.shape
            feat_cols = getattr(self, 'feat_cols_', [])
            self.logger.info(f"Generated {len(feat_cols)} normalized features")
            self.logger.info(f"Shape: {initial_shape} -> {final_shape}")
            self.logger.info("Pipeline complete")
            self.logger.info("="*50)
            
            self._is_fitted = True
            return df
        except (ValueError, RuntimeError) as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise RuntimeError(f"Feature engineering failed: {str(e)}") from e
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply transformation using fitted parameters (pure transform).
        
        Uses fitted scaler/windows on feat_cols_.
        
        Args:
            X: Input DataFrame (same schema as fit).
            
        Returns:
            Transformed DataFrame.
            
        Raises:
            ValueError: If not fitted or schema mismatch.
        """
        if not self._is_fitted:
            raise ValueError("Must fit before transform")
        
        X_valid = self.validate_schema(X)
        
        # Generate raw feats (will use self.scaler for transform)
        feats = self._generate_features(X_valid)
        
        return feats

# Integration note: Works after DataLoader/DataCleaner

if __name__ == "__main__":
    """
    Test block: Load B5 data, clean, engineer, validate output.
    Saves sample to features_sample.csv.
    """
    try:
        print("Testing FeatureEngineer pipeline...")
        loader = DataLoader('Battery_dataset.csv')
        print("Loaded dataset")
        
        # Load B5 with key columns (voltage/temp optional)
        df_raw = loader.filter_battery('B5').select_columns(['cycle', 'SOH', 'RUL', 'chV', 'disV', 'chT', 'disT', 'BCt']).df
        # Rename for simplicity
        df_raw['voltage'] = (df_raw['chV'] + df_raw['disV']) / 2
        df_raw['temperature'] = (df_raw['chT'] + df_raw['disT']) / 2
        df_raw = df_raw[['cycle', 'SOH', 'RUL', 'voltage', 'temperature', 'BCt']]
        print(f"Raw B5 data shape: {df_raw.shape}")
        print(df_raw.head())
        
        cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
        df_clean = cleaner.fit_transform(df_raw)
        print(f"Cleaned shape: {df_clean.shape}")
        
        fe = FeatureEngineer(cycle_window=10, voltage_window=5)
        df_features = fe.fit_transform(df_clean)
        print(f"Features shape: {df_features.shape}")
        
        # Validation report
        print("\\n=== VALIDATION REPORT ===")
        print("New features:", [col for col in df_features.columns if col.startswith('feat_')])
        print("\\nShape change: raw", df_raw.shape, "→ features", df_features.shape)
        print("\\nFeature stats:")
        feat_cols = [col for col in df_features.columns if col.startswith('feat_')]
        print(df_features[feat_cols].describe().round(3))
        
        nulls = df_features.isnull().sum()
        infs = np.isinf(df_features.select_dtypes(np.number)).sum()
        print("\\nNulls:", nulls[nulls > 0].to_dict())
        print("Infs:", infs[infs > 0].to_dict())
        
        # Sample save
        df_features.head(20).to_csv('features_sample.csv', index=False)
        print("\\nSample saved to features_sample.csv")
        print("Test complete - no errors!")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
