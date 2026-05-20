import pandas as pd
import numpy as np
from typing import Optional, Union, List
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
from logger import get_logger

class DataCleaner(BaseEstimator, TransformerMixin):
    # handles missing/outliers/normalization for numeric columns

    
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
        self.logger.info(f"cleaner: init impute={self.impute_method} thr={self.outlier_threshold}")
        self.scaler = MinMaxScaler()
        self._is_fitted = False
    

    
    def _get_numerical_columns(self, df: pd.DataFrame) -> List[str]:
        # figure out which columns to treat as numeric
        if self.numerical_columns:
            return [col for col in self.numerical_columns if col in df.columns]
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'battery_id' in cols:
            cols.remove('battery_id')
        return cols

    def sanitize_numerics(self, df: pd.DataFrame) -> pd.DataFrame:
        # sanitize inf/NaN and clip extreme values
        num_cols = self._get_numerical_columns(df)
        if num_cols:
            # Replace inf/-inf → NaN
            df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
            # Fill NaN
            df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
            # Clip extremes (safe range for FE + scaler)
            df[num_cols] = np.clip(df[num_cols], -1e6, 1e6)
            self.logger.info(f"cleaner: sanitized {len(num_cols)} cols")
        return df
    
    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        # impute/drop depending on self.impute_method
        initial_shape = df.shape
        missing_pct = (df.isnull().sum() / len(df) * 100).sum()
        df = self.sanitize_numerics(df)
        self.logger.info(f"missing: {missing_pct:.2f}% total, shape={initial_shape}")
        
        num_cols = self._get_numerical_columns(df)
        
        if self.impute_method == 'drop':
            df = df.dropna(subset=num_cols)
        elif self.impute_method in ['mean', 'median']:
            method_func = df[num_cols].mean() if self.impute_method == 'mean' else df[num_cols].median()
            df[num_cols] = df[num_cols].fillna(method_func)
        else:
            raise ValueError(f"Invalid impute_method: {self.impute_method}")
        
        final_shape = df.shape
        self.logger.info(f"missing handled ({self.impute_method}): shape={final_shape}")
        return df
    
    def remove_outliers(self, df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
        # drop rows with z-score outliers
        if threshold is None:
            threshold = self.outlier_threshold
        
        initial_shape = df.shape
        num_cols = self._get_numerical_columns(df)
        self.logger.info(f"outliers: z>{threshold}, shape={initial_shape}")
        
        if not num_cols:
            return df
        
        z_scores = np.abs((df[num_cols] - df[num_cols].mean()) / df[num_cols].std())
        mask = ~(z_scores > threshold).any(axis=1)
        df = df[mask]
        
        final_shape = df.shape
        removed_pct = (1 - len(df) / initial_shape[0]) * 100
        self.logger.info(f"outliers removed: {removed_pct:.2f}%, shape now={final_shape}")
        return df
    
    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        # minmax scale features, leave targets alone
        initial_shape = df.shape
        num_cols = self._get_numerical_columns(df)
        
        # EXCLUDE target variables from scaling (keep in original range for ML)
        target_vars = ['SOH', 'RUL']
        feature_cols = [col for col in num_cols if col not in target_vars]
        
        self.logger.info(f"normalize: shape={initial_shape}, n_feat={len(feature_cols)}")

        if feature_cols:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
            df[feature_cols] = df[feature_cols].astype(float)
            # Numerical safety: clip to [0, 1]
            df[feature_cols] = np.clip(df[feature_cols], 0.0, 1.0)
            self.logger.info("normalize: done")

        final_shape = df.shape
        self.logger.info(f"normalize: shape={final_shape}")
        return df
    
    def fit_transform(self, X: pd.DataFrame, **fit_params) -> pd.DataFrame:
        # fit + clean
        df = X.copy()
        self.logger.info("cleaner: starting")
        
        df = self.sanitize_numerics(df)
        df = self.handle_missing(df)
        df = self.remove_outliers(df)
        df = self.normalize(df)
        
        self._is_fitted = True
        self.logger.info("cleaner: done")
        return df
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # clean with fitted params
        if not self._is_fitted:
            raise ValueError("DataCleaner must be fitted before transform")
        
        df = X.copy()
        self.logger.info("cleaner: transform")
        
        df = self.sanitize_numerics(df)
        df = self.handle_missing(df)
        df = self.remove_outliers(df)
        
        # Apply fitted normalization (excluding target variables)
        num_cols = self._get_numerical_columns(df)
        target_vars = ['SOH', 'RUL']
        feature_cols = [col for col in num_cols if col not in target_vars]
        
        if feature_cols:
            df[feature_cols] = self.scaler.transform(df[feature_cols])
            self.logger.info(f"normalize: applied to {len(feature_cols)} cols")
        
        df = self.sanitize_numerics(df)
        self.logger.info("cleaner: transform done")
        return df

# Note: Requires 'from data_loader import DataLoader' for DataLoader integration
