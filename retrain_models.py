#!/usr/bin/env python3
"""Retrain SOH/RUL models with complete dataset for better generalization."""

from data_loader import DataLoader
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from soh_model import SOHModel
from rul_model import RULModel
import numpy as np
import os
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

print("="*70)
print("RETRAIN MODELS: Using complete dataset for better generalization")
print("="*70)
print()

# Load all batteries and aggregate
loader = DataLoader('Battery_dataset.csv')
batteries_to_train = ['B5', 'B6', 'B7']
models_dir = 'models'
os.makedirs(models_dir, exist_ok=True)

# Combine raw data across all batteries for one consistent preprocessing pipeline
raw_batches = []
for battery_id in batteries_to_train:
    print(f"Loading battery {battery_id}...")
    df_raw = loader.filter_battery(battery_id).select_columns(
        ['cycle', 'SOH', 'RUL', 'chV', 'chT', 'disV', 'disT', 'BCt']
    ).df
    df_raw['voltage'] = (df_raw['chV'] + df_raw['disV']) / 2
    df_raw['temperature'] = (df_raw['chT'] + df_raw['disT']) / 2
    df_raw = df_raw[['cycle', 'SOH', 'RUL', 'voltage', 'temperature', 'BCt']]
    print(f"  Raw: shape={df_raw.shape}, SOH={df_raw['SOH'].min():.1f}-{df_raw['SOH'].max():.1f}%")
    raw_batches.append(df_raw)

if not raw_batches:
    raise RuntimeError("No battery data found for retraining")

raw_df = pd.concat(raw_batches, ignore_index=True)
print(f"Combined raw data shape: {raw_df.shape}")

# Fit preprocessing once on the combined raw dataset
cleaner = DataCleaner(impute_method='mean', outlier_threshold=3.0)
df_clean = cleaner.fit_transform(raw_df)
fe = FeatureEngineer(cycle_window=10, voltage_window=5)
df_features = fe.fit_transform(df_clean)

# Persist preprocessing pipeline for dashboard and API usage
joblib.dump(cleaner, os.path.join(models_dir, 'data_cleaner.joblib'))
joblib.dump(fe, os.path.join(models_dir, 'feature_engineer.joblib'))
print(f"Saved preprocessing pipeline: {models_dir}/data_cleaner.joblib, {models_dir}/feature_engineer.joblib")

# Extract features, explicitly removing target leakage
feature_df = df_features.drop(columns=['SOH', 'RUL'], errors='ignore')
feat_cols = [c for c in feature_df.columns if c.startswith('feat_')]
if not feat_cols:
    raise RuntimeError("No feature columns generated after feature engineering")
if any(col in ['SOH', 'RUL'] for col in feature_df.columns):
    raise RuntimeError("Target columns still present in X after dropping SOH/RUL")

X_combined = feature_df[feat_cols].values
y_soh_combined = df_features['SOH'].values
y_rul_combined = df_features['RUL'].values

print(f"Feature columns used for training: {feat_cols}")
print(f"Combined training data: X shape={X_combined.shape}, SOH range={y_soh_combined.min():.1f}-{y_soh_combined.max():.1f}, RUL range={y_rul_combined.min():.0f}-{y_rul_combined.max():.0f}")

print(f"Combined training data:")
print(f"  X: {X_combined.shape}")
print(f"  SOH: {y_soh_combined.min():.1f}% - {y_soh_combined.max():.1f}% (mean={y_soh_combined.mean():.1f}%)")
print(f"  RUL: {y_rul_combined.min():.0f} - {y_rul_combined.max():.0f} cycles")
print()

# Train SOH model
print("="*70)
print("Training SOH Model")
print("="*70)
soh_model = SOHModel()
soh_model.train(X_combined, y_soh_combined)

y_soh_pred = soh_model.predict(X_combined)
soh_rmse = np.sqrt(mean_squared_error(y_soh_combined, y_soh_pred))
soh_mae = mean_absolute_error(y_soh_combined, y_soh_pred)
soh_r2 = r2_score(y_soh_combined, y_soh_pred)

print(f"SOH Model Trained:")
print(f"  Samples: {X_combined.shape[0]}")
print(f"  Predictions: {y_soh_pred.min():.1f}% - {y_soh_pred.max():.1f}%")
print(f"  RMSE: {soh_rmse:.4f}")
print(f"  MAE: {soh_mae:.4f}")
print(f"  R²: {soh_r2:.4f}")
print()

# Save SOH model
soh_model.save(f'{models_dir}/soh_model.joblib')
print(f"Saved: {models_dir}/soh_model.joblib")
print()

# Train RUL model
print("="*70)
print("Training RUL Model")
print("="*70)
rul_model = RULModel()
rul_model.train(X_combined, y_rul_combined)

y_rul_pred = rul_model.predict(X_combined)
rul_rmse = np.sqrt(mean_squared_error(y_rul_combined, y_rul_pred))
rul_mae = mean_absolute_error(y_rul_combined, y_rul_pred)
rul_r2 = r2_score(y_rul_combined, y_rul_pred)

print(f"RUL Model Trained:")
print(f"  Samples: {X_combined.shape[0]}")
print(f"  Predictions: {y_rul_pred.min():.0f} - {y_rul_pred.max():.0f} cycles")
print(f"  RMSE: {rul_rmse:.4f} cycles")
print(f"  MAE: {rul_mae:.4f} cycles")
print(f"  R²: {rul_r2:.4f}")
print()

# Save RUL model
rul_model.save(f'{models_dir}/rul_model.joblib')
print(f"Saved: {models_dir}/rul_model.joblib")
print()
# Verify variable predictions
print("="*70)
print("VERIFICATION: Predictions vary")
print("="*70)
print(f"SOH predictions std: {y_soh_pred.std():.4f}")
print(f"RUL predictions std: {y_rul_pred.std():.4f}")
print()

if y_soh_pred.std() > 1.0:
    print("SUCCESS: SOH predictions vary significantly!")
else:
    print("FAIL: SOH predictions are constant")

print()
print("="*70)
print("MODELS RETRAINED AND SAVED")
print("="*70)
