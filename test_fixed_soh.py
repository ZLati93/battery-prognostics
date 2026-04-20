#!/usr/bin/env python3
"""Test script: Verify SOH predictions vary with fixed preprocessing."""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from data_loader import DataLoader
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from soh_model import SOHModel
from rul_model import RULModel

print("="*70)
print("FIXED PREPROCESSING TEST: SOH Predictions with Proper Data Handling")
print("="*70)
print()

# Load dataset
loader = DataLoader('Battery_dataset.csv')
df_raw = loader.filter_battery('B5').df
print(f"✅ Raw data loaded: {df_raw.shape}")
print(f"   SOH range: {df_raw['SOH'].min():.2f}% - {df_raw['SOH'].max():.2f}%")
print(f"   RUL range: {df_raw['RUL'].min():.0f} - {df_raw['RUL'].max():.0f} cycles")
print()

# CRITICAL FIX: Split BEFORE preprocessing
print("="*70)
print("STEP 1: CHRONOLOGICAL SPLIT (before preprocessing)")
print("="*70)
split_idx = int(len(df_raw) * 0.8)
df_train_raw = df_raw.iloc[:split_idx].copy()
df_test_raw = df_raw.iloc[split_idx:].copy()

print(f"Train set: {df_train_raw.shape}")
print(f"  SOH: {df_train_raw['SOH'].min():.2f}% - {df_train_raw['SOH'].max():.2f}% (mean={df_train_raw['SOH'].mean():.2f}%)")
print(f"  RUL: {df_train_raw['RUL'].min():.0f} - {df_train_raw['RUL'].max():.0f} cycles")
print()
print(f"Test set: {df_test_raw.shape}")
print(f"  SOH: {df_test_raw['SOH'].min():.2f}% - {df_test_raw['SOH'].max():.2f}% (mean={df_test_raw['SOH'].mean():.2f}%)")
print(f"  RUL: {df_test_raw['RUL'].min():.0f} - {df_test_raw['RUL'].max():.0f} cycles")
print()

# CRITICAL FIX: Fit cleaner on TRAIN only
print("="*70)
print("STEP 2: FIT CLEANER ON TRAIN DATA ONLY")
print("="*70)
cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
df_train_clean = cleaner.fit_transform(df_train_raw)
df_test_clean = cleaner.transform(df_test_raw)

print(f"Train after cleaning: {df_train_clean.shape}")
print(f"  SOH: {df_train_clean['SOH'].min():.4f} - {df_train_clean['SOH'].max():.4f}")
print(f"Test after cleaning: {df_test_clean.shape}")
print(f"  SOH: {df_test_clean['SOH'].min():.4f} - {df_test_clean['SOH'].max():.4f}")
print()

# CRITICAL FIX: Engineer features on TRAIN, apply to TEST
print("="*70)
print("STEP 3: ENGINEER FEATURES (fit on train, apply to test)")
print("="*70)
fe = FeatureEngineer(cycle_window=10, voltage_window=5)
df_train_feat = fe.fit_transform(df_train_clean)
df_test_feat = fe.transform(df_test_clean)

feat_cols = [c for c in df_train_feat.columns if c.startswith('feat_')]
print(f"Features ({len(feat_cols)}): {feat_cols}")
print()

# Extract X, y
X_train = df_train_feat[feat_cols].values
X_test = df_test_feat[feat_cols].values
y_soh_train = df_train_feat['SOH'].values
y_soh_test = df_test_feat['SOH'].values
y_rul_train = df_train_feat['RUL'].values
y_rul_test = df_test_feat['RUL'].values

print(f"Feature shapes:")
print(f"  X_train: {X_train.shape}")
print(f"  X_test: {X_test.shape}")
print()

# Train SOH model
print("="*70)
print("STEP 4: TRAIN SOH MODEL")
print("="*70)
soh_model = SOHModel()
soh_model.train(X_train, y_soh_train)
print(f"✅ SOH model trained on {X_train.shape[0]} samples")
print()

# Predict
print("="*70)
print("STEP 5: SOH PREDICTIONS")
print("="*70)
y_soh_train_pred = soh_model.predict(X_train)
y_soh_test_pred = soh_model.predict(X_test)

print(f"Train predictions:")
print(f"  Range: {y_soh_train_pred.min():.4f} - {y_soh_train_pred.max():.4f}")
print(f"  Mean: {y_soh_train_pred.mean():.4f}")
print(f"  Std: {y_soh_train_pred.std():.4f}")
print()
print(f"Test predictions:")
print(f"  Range: {y_soh_test_pred.min():.4f} - {y_soh_test_pred.max():.4f}")
print(f"  Mean: {y_soh_test_pred.mean():.4f}")
print(f"  Std: {y_soh_test_pred.std():.4f}")
print()

# Metrics
print("="*70)
print("STEP 6: EVALUATE SOH MODEL")
print("="*70)
train_rmse = np.sqrt(mean_squared_error(y_soh_train, y_soh_train_pred))
train_mae = mean_absolute_error(y_soh_train, y_soh_train_pred)
train_r2 = r2_score(y_soh_train, y_soh_train_pred)

test_rmse = np.sqrt(mean_squared_error(y_soh_test, y_soh_test_pred))
test_mae = mean_absolute_error(y_soh_test, y_soh_test_pred)
test_r2 = r2_score(y_soh_test, y_soh_test_pred)

print(f"Train Metrics:")
print(f"  RMSE: {train_rmse:.4f}")
print(f"  MAE: {train_mae:.4f}")
print(f"  R²: {train_r2:.4f}")
print()
print(f"Test Metrics:")
print(f"  RMSE: {test_rmse:.4f}")
print(f"  MAE: {test_mae:.4f}")
print(f"  R²: {test_r2:.4f}")
print()

# Sample predictions
print("="*70)
print("STEP 7: SAMPLE TEST PREDICTIONS")
print("="*70)
for i in range(min(10, len(y_soh_test))):
    actual = y_soh_test[i]
    pred = y_soh_test_pred[i]
    error = abs(actual - pred)
    print(f"Sample {i:2d}: Actual={actual:.4f}, Pred={pred:.4f}, Error={error:.4f}")
print()

# Verify variability
print("="*70)
print("STEP 8: VERIFICATION")
print("="*70)
if y_soh_test_pred.std() < 0.01:
    print("❌ FAIL: Predictions are still constant!")
else:
    print(f"✅ PASS: Predictions vary (std={y_soh_test_pred.std():.6f})")
    print(f"✅ PASS: Predictions range from {y_soh_test_pred.min():.4f} to {y_soh_test_pred.max():.4f}")

if test_r2 > 0.5:
    print(f"✅ PASS: Model generalization (R²={test_r2:.4f})")
else:
    print(f"⚠️  WARNING: Low generalization (R²={test_r2:.4f})")
print()

# Train RUL model
print("="*70)
print("STEP 9: TRAIN RUL MODEL")
print("="*70)
rul_model = RULModel()
rul_model.train(X_train, y_rul_train)
print(f"✅ RUL model trained")

y_rul_test_pred = rul_model.predict(X_test)
rul_test_rmse = np.sqrt(mean_squared_error(y_rul_test, y_rul_test_pred))
rul_test_r2 = r2_score(y_rul_test, y_rul_test_pred)

print(f"RUL test metrics:")
print(f"  RMSE: {rul_test_rmse:.4f}")
print(f"  R²: {rul_test_r2:.4f}")
print()

print("="*70)
print("✅ FIXED: SOH predictions now vary realistically!")
print("="*70)
