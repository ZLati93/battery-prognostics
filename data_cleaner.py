import pandas as pd
import numpy as np
from typing import Optional, Union, List
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
from logger import get_logger

class DataCleaner(BaseEstimator, TransformerMixin):
    """
    DataCleaner for handling missing values, outliers, and normalization.
    
    Configurable pipeline: impute/drop missing -> remove z-score outliers -> MinMax normalize.
    Logs all steps to file for reproducibility. Works with pandas DataFrame.
    
    Example:
        loader = DataLoader('Battery_dataset.csv')
        df = loader.filter_battery('B5').select_columns(['cycle', 'SOH', 'RUL']).df
        cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
        cleaned_df = cleaner.fit_transform(df)
    """
    
    def __init__(
        self,
        impute_method: str = 'mean',  # 'drop', 'mean', 'median'
        outlier_threshold: float = 3.0,
        log_file: str = 'data_cleaning.log',
        random_state: Optional[int] = None,
        numerical_columns: Optional[List[str]] = None
    ):
        self.impute_method = impute_method
        self.outlier_threshold = outlier_threshold
        self.random_state = random_state
        self.numerical_columns = numerical_columns
        self.logger = get_logger('preprocessing')
        self.logger.info(f"DataCleaner initialized: impute={self.impute_method}, "
                        f"outlier_thresh={self.outlier_threshold}")
        self.scaler = MinMaxScaler()
        self._is_fitted = False
    

    
    def _get_numerical_columns(self, df: pd.DataFrame) -> List[str]:
        """Identify numerical columns, exclude battery_id if present."""
        if self.numerical_columns:
            return [col for col in self.numerical_columns if col in df.columns]
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'battery_id' in cols:
            cols.remove('battery_id')
        return cols

    def sanitize_numerics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Global sanitization: replace inf/NaN, clip extremes.
        """
        num_cols = self._get_numerical_columns(df)
        if num_cols:
            # Replace inf/-inf → NaN
            df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
            # Fill NaN
            df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
            # Clip extremes (safe range for FE + scaler)
            df[num_cols] = np.clip(df[num_cols], -1e6, 1e6)
            self.logger.info(f"Sanitized {len(num_cols)} columns: inf/NaN/extremes handled")
        return df
    
    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values based on config."""
        initial_shape = df.shape
        missing_pct = (df.isnull().sum() / len(df) * 100).sum()
        df = self.sanitize_numerics(df)
        self.logger.info(f"Missing values: {missing_pct:.2f}% total. Shape: {initial_shape}")
        
        num_cols = self._get_numerical_columns(df)
        
        if self.impute_method == 'drop':
            df = df.dropna(subset=num_cols)
        elif self.impute_method in ['mean', 'median']:
            method_func = df[num_cols].mean() if self.impute_method == 'mean' else df[num_cols].median()
            df[num_cols] = df[num_cols].fillna(method_func)
        else:
            raise ValueError(f"Invalid impute_method: {self.impute_method}")
        
        final_shape = df.shape
        self.logger.info(f"After handle_missing ({self.impute_method}): Shape {final_shape}")
        return df
    
    def remove_outliers(self, df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
        """Remove outliers using z-score on numerical columns."""
        if threshold is None:
            threshold = self.outlier_threshold
        
        initial_shape = df.shape
        num_cols = self._get_numerical_columns(df)
        self.logger.info(f"Removing outliers (z > {threshold}) on cols: {num_cols}. Shape: {initial_shape}")
        
        if not num_cols:
            return df
        
        z_scores = np.abs((df[num_cols] - df[num_cols].mean()) / df[num_cols].std())
        mask = ~(z_scores > threshold).any(axis=1)
        df = df[mask]
        
        final_shape = df.shape
        removed_pct = (1 - len(df) / initial_shape[0]) * 100
        self.logger.info(f"After remove_outliers: {removed_pct:.2f}% rows removed. Shape: {final_shape}")
        return df
    
    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize numerical features with MinMaxScaler (0-1), excluding target variables."""
        initial_shape = df.shape
        num_cols = self._get_numerical_columns(df)
        
        # EXCLUDE target variables from scaling (keep in original range for ML)
        target_vars = ['SOH', 'RUL']
        feature_cols = [col for col in num_cols if col not in target_vars]
        
        self.logger.info(f"Normalizing feature cols: {feature_cols} (excluding targets: {target_vars}). Shape: {initial_shape}")
        
        if feature_cols:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
            self.logger.info(f"MinMaxScaler range: 0-{self.scaler.scale_} "
                           f"(min={self.scaler.min_}, feature_range={self.scaler.feature_range})")
        
        final_shape = df.shape
        self.logger.info(f"After normalize: Shape {final_shape}")
        return df
    
    def fit_transform(self, X: pd.DataFrame, **fit_params) -> pd.DataFrame:
        """Full cleaning pipeline: missing -> outliers -> normalize."""
        df = X.copy()
        self.logger.info("="*50)
        self.logger.info("Starting full DataCleaner pipeline")
        
        df = self.sanitize_numerics(df)
        df = self.handle_missing(df)
        df = self.remove_outliers(df)
        df = self.normalize(df)
        df = self.sanitize_numerics(df)  # Final safety pass
        
        self._is_fitted = True
        self.logger.info("Pipeline complete")
        self.logger.info("="*50)
        return df
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations without re-fitting."""
        if not self._is_fitted:
            raise ValueError("DataCleaner must be fitted before transform")
        
        df = X.copy()
        self.logger.info("Starting DataCleaner transform")
        
        df = self.sanitize_numerics(df)
        df = self.handle_missing(df)
        df = self.remove_outliers(df)
        
        # Apply fitted normalization (excluding target variables)
        num_cols = self._get_numerical_columns(df)
        target_vars = ['SOH', 'RUL']
        feature_cols = [col for col in num_cols if col not in target_vars]
        
        if feature_cols:
            df[feature_cols] = self.scaler.transform(df[feature_cols])
            self.logger.info(f"Applied fitted MinMaxScaler to {len(feature_cols)} feature columns")
        
        df = self.sanitize_numerics(df)  # Final safety pass
        
        self.logger.info("DataCleaner transform complete")
        return df

# Note: Requires 'from data_loader import DataLoader' for DataLoader integration
