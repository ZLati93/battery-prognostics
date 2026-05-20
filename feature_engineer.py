import pandas as pd
import numpy as np
from typing import List
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from logger import get_logger
from functools import wraps
import time


def log_execution_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        logger = get_logger('preprocessing')
        logger.info(f"timing: {func.__name__} start")
        result = func(*args, **kwargs)
        duration = time.time() - start_time
        logger.info(f"timing: {func.__name__} done ({duration:.4f}s)")
        return result

    return wrapper


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Generate rolling / delta features and normalize feat_* columns."""

    def __init__(
        self,
        cycle_window: int = 10,
        voltage_window: int = 5,
        log_file: str = 'feature_engineering.log',
        required_columns: List[str] = None,
    ):
        self.cycle_window = cycle_window
        self.voltage_window = voltage_window
        self.log_file = log_file
        self.required_columns = required_columns or ['cycle']
        self.logger = get_logger('preprocessing')
        self.logger.info(
            f"FeatureEngineer initialized: cycle_win={self.cycle_window}, "
            f"volt_win={self.voltage_window}"
        )

        self._is_fitted = False
        self.scaler = None
        self.feat_cols_ = None

    def safe_pct_change(self, series: pd.Series, clip_range: tuple = (-10, 10)) -> pd.Series:
        diff = series.diff()
        denom = series.shift(1).replace(0, np.nan).fillna(1e-8)
        pct = diff / denom
        pct = np.clip(pct, clip_range[0], clip_range[1])
        return pct.fillna(0).bfill()

    @log_execution_time
    def validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [col for col in self.required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        available = df.columns.tolist()
        shape = df.shape
        dtypes = df.dtypes.to_dict()
        self.logger.info(
            f"Schema validated: shape={shape}, columns={available}, dtypes={dtypes}"
        )

        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_rows:
            self.logger.warning(f"Removed {initial_rows - len(df)} duplicate rows")

        # Sanitize NaN/Inf in numeric columns
        nan_pct = df.isnull().mean() * 100
        inf_mask = np.isinf(df.select_dtypes(include=[np.number]))
        inf_count = int(inf_mask.sum().sum())
        if nan_pct.sum() > 0 or inf_count > 0:
            self.logger.info(
                f"NaN %: {nan_pct[nan_pct > 0].to_dict()}, Infs: {inf_count}"
            )
            num_cols = df.select_dtypes(include=[np.number]).columns
            df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
            df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
            self.logger.info("Input sanitized: inf/NaN → mean")

        # Optional columns warning
        optionals = ['voltage', 'current', 'temperature', 'capacity', 'RUL', 'BCt']
        missing_opt = [col for col in optionals if col not in available]
        if missing_opt:
            self.logger.warning(
                f"Optional columns missing: {missing_opt}. Some features skipped."
            )

        return df

    def _generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            df_out = df.copy()

            # Cycle-based features
            df_out['feat_cycle_trend'] = (
                df_out['cycle']
                .rolling(window=self.cycle_window, min_periods=1)
                .mean()
                .bfill()
                .fillna(0)
            )
            df_out['feat_cycle_lag'] = df_out['cycle'].diff().fillna(0)
            df_out['feat_cycle_delta'] = df_out['cycle'].diff().fillna(0)

            # Voltage features
            if 'voltage' in df_out.columns:
                df_out['feat_voltage_avg'] = (
                    df_out['voltage']
                    .rolling(window=self.voltage_window, min_periods=1)
                    .mean()
                    .bfill()
                    .fillna(0)
                )
                df_out['feat_voltage_std'] = (
                    df_out['voltage']
                    .rolling(window=self.voltage_window, min_periods=1)
                    .std()
                    .fillna(0)
                )
                df_out['feat_delta_v'] = df_out['voltage'].diff().fillna(0)
                df_out['feat_voltage_trend'] = (
                    df_out['voltage']
                    .rolling(window=self.voltage_window, min_periods=1)
                    .mean()
                    .bfill()
                    .fillna(0)
                )

            # Temperature features
            if 'temperature' in df_out.columns:
                df_out['feat_temperature_avg'] = (
                    df_out['temperature']
                    .rolling(window=self.voltage_window, min_periods=1)
                    .mean()
                    .bfill()
                    .fillna(0)
                )
                df_out['feat_delta_t'] = df_out['temperature'].diff().fillna(0)
                df_out['feat_temperature_trend'] = (
                    df_out['temperature']
                    .rolling(window=self.voltage_window, min_periods=1)
                    .mean()
                    .bfill()
                    .fillna(0)
                )

            # Capacity ratio / fade
            capacity_cols = ['capacity', 'BCt']
            cap_col = next((col for col in capacity_cols if col in df_out.columns), None)
            if cap_col:
                initial_cap = df_out[cap_col].iloc[0]
                if initial_cap > 0:
                    df_out['feat_capacity_ratio'] = df_out[cap_col] / initial_cap
                    df_out['feat_capacity_fade'] = 1 - df_out['feat_capacity_ratio']
                else:
                    self.logger.warning(
                        f"Initial {cap_col}=0, setting capacity_ratio=1.0"
                    )
                    df_out['feat_capacity_ratio'] = 1.0
                    df_out['feat_capacity_fade'] = 0.0

            # Sanitize feature columns
            feat_cols = [c for c in df_out.columns if c.startswith('feat_')]
            if feat_cols:
                df_out[feat_cols] = df_out[feat_cols].replace([np.inf, -np.inf], np.nan)
                df_out[feat_cols] = df_out[feat_cols].fillna(0)
                df_out[feat_cols] = np.clip(df_out[feat_cols], -10, 10)
                if np.isinf(df_out[feat_cols]).any().any():
                    raise ValueError("Sanitization failed: inf values remain")

            # Normalize
            feat_cols = [c for c in df_out.columns if c.startswith('feat_')]
            if feat_cols:
                if self.scaler is not None:
                    df_out[feat_cols] = self.scaler.transform(df_out[feat_cols])
                else:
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
        try:
            df = X.copy()
            self.logger.info("fe: start")
            initial_shape = df.shape

            df = self.validate_schema(df)
            df = self._generate_features(df)

            final_shape = df.shape
            feat_cols = getattr(self, 'feat_cols_', [])
            self.logger.info(f"Generated {len(feat_cols)} normalized features")
            self.logger.info(f"Shape: {initial_shape} -> {final_shape}")
            self.logger.info("pipeline: done")

            self._is_fitted = True
            return df
        except (ValueError, RuntimeError) as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise RuntimeError(f"Feature engineering failed: {str(e)}") from e

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise ValueError("Must fit before transform")

        X_valid = self.validate_schema(X)
        feats = self._generate_features(X_valid)
        return feats


if __name__ == "__main__":
    # Basic smoke test
    from data_loader import DataLoader
    from data_cleaner import DataCleaner

    loader = DataLoader('Battery_dataset.csv')
    df_raw = loader.filter_battery('B5').select_columns(
        ['cycle', 'SOH', 'RUL', 'chV', 'disV', 'chT', 'disT', 'BCt']
    ).df
    df_raw['voltage'] = (df_raw['chV'] + df_raw['disV']) / 2
    df_raw['temperature'] = (df_raw['chT'] + df_raw['disT']) / 2
    df_raw = df_raw[['cycle', 'SOH', 'RUL', 'voltage', 'temperature', 'BCt']]

    cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
    df_clean = cleaner.fit_transform(df_raw)

    fe = FeatureEngineer(cycle_window=10, voltage_window=5)
    out = fe.fit_transform(df_clean)
    feat_cols = [c for c in out.columns if c.startswith('feat_')]
    print(out.shape, len(feat_cols))
    print("Test complete - no errors!")

