#!/usr/bin/env python3
"""Debug script: Analyze SOH predictions and features."""

import pandas as pd
import numpy as np
import joblib
from data_loader import DataLoader
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from soh_model import SOHModel

# Load and preprocess one battery
print("="*60)
print("STEP 1: DATA LOADING & CLEANING")
print("="*60)

loader = DataLoader('Battery_dataset.csv')
df_raw = loader.filter_battery('B5').df
print(f'Raw data shape: {df_raw.shape}')
print(f'Raw SOH: min={df_raw["SOH"].min():.2f}, max={df_raw["SOH"].max():.2f}, std={df_raw["SOH"].std():.2f}')
print()

# Clean
cleaner = DataCleaner(impute_method='mean')
df_clean = cleaner.fit_transform(df_raw)
print(f'After cleaning shape: {df_clean.shape}')
print(f'Clean SOH: min={df_clean["SOH"].min():.4f}, max={df_clean["SOH"].max():.4f}')
print()

# Engineer features
print("="*60)
print("STEP 2: FEATURE ENGINEERING")
print("="*60)
fe = FeatureEngineer(cycle_window=10, voltage_window=5)
df_feat = fe.fit_transform(df_clean)
print(f'After feature engineering shape: {df_feat.shape}')
feat_cols = [c for c in df_feat.columns if c.startswith('feat_')]
print(f'Feature columns ({len(feat_cols)}): {feat_cols}')
print()

# Check correlation
print("="*60)
print("STEP 3: FEATURE-SOH CORRELATION")
print("="*60)
correlations = {}
for col in feat_cols:
    corr = df_feat[col].corr(df_feat['SOH'])
    correlations[col] = corr
    print(f'{col:35s}: {corr:7.4f}')

print()
print(f'Max correlation: {max(abs(v) for v in correlations.values()):.4f}')
print(f'Mean abs correlation: {np.mean([abs(v) for v in correlations.values()]):.4f}')
print()

# Check target distribution
print("="*60)
print("STEP 4: TARGET (SOH) DISTRIBUTION")
print("="*60)
print(f'Min: {df_feat["SOH"].min():.4f}')
print(f'Max: {df_feat["SOH"].max():.4f}')
print(f'Mean: {df_feat["SOH"].mean():.4f}')
print(f'Std: {df_feat["SOH"].std():.4f}')
print(f'Unique: {df_feat["SOH"].nunique()}')
print()

# Train/test split and train model
print("="*60)
print("STEP 5: MODEL TRAINING")
print("="*60)
X = df_feat[feat_cols].values
y = df_feat['SOH'].values

split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f'Train set: {X_train.shape}')
print(f'Test set: {X_test.shape}')
print(f'Train SOH: min={y_train.min():.2f}, max={y_train.max():.2f}, mean={y_train.mean():.2f}')
print(f'Test SOH: min={y_test.min():.2f}, max={y_test.max():.2f}, mean={y_test.mean():.2f}')
print()

# Train model
model = SOHModel()
model.train(X_train, y_train)
print(f'✅ Model trained')
print()

# Check predictions
print("="*60)
print("STEP 6: MODEL PREDICTIONS ANALYSIS")
print("="*60)
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

print(f'Train predictions: min={y_pred_train.min():.2f}, max={y_pred_train.max():.2f}, mean={y_pred_train.mean():.2f}')
print(f'Test predictions: min={y_pred_test.min():.2f}, max={y_pred_test.max():.2f}, mean={y_pred_test.mean():.2f}')
print()

# Check if constant
if y_pred_test.std() < 0.1:
    print("⚠️ WARNING: Predictions are nearly constant!")
    print(f"   Std dev: {y_pred_test.std():.6f}")
else:
    print(f"✅ Predictions vary (std={y_pred_test.std():.2f})")
print()

# Check metrics
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
mse = mean_squared_error(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)
rmse = np.sqrt(mse)

print(f'Test Metrics:')
print(f'  RMSE: {rmse:.4f}')
print(f'  MAE: {mae:.4f}')
print(f'  R²: {r2:.4f}')
print()

# Sample predictions
print("="*60)
print("STEP 7: SAMPLE PREDICTIONS")
print("="*60)
for i in range(min(5, len(X_test))):
    actual = y_test[i]
    pred = y_pred_test[i]
    error = abs(actual - pred)
    print(f'Sample {i}: Actual={actual:.2f}%, Pred={pred:.2f}%, Error={error:.2f}%')
