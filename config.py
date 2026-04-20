#!/usr/bin/env python3
"""Centralized project configuration with Pydantic and .env support."""

import os
from pathlib import Path
from typing import Dict, Any
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Paths
    data_path: str = "Battery_dataset.csv"
    models_dir: str = "models"
    logs_dir: str = "logs"
    
    # ML Hyperparams
    test_size: float = 0.2
    random_state: int = 42
    cycle_window: int = 10
    voltage_window: int = 5
    outlier_threshold: float = 3.0
    impute_method: str = "mean"
    
    # Model files
    soh_model_path: Path = Path("models/soh_model.joblib")
    rul_model_path: Path = Path("models/rul_model.joblib")
    
    # Logging
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

# Singleton
config = Settings()

# Dict access for legacy
CONFIG = {
    "data_path": str(config.data_path),
    "models_dir": str(config.models_dir),
    "logs_dir": str(config.logs_dir),
    "soh_model_path": str(config.soh_model_path),
    "rul_model_path": str(config.rul_model_path),
    "test_size": config.test_size,
    "random_state": config.random_state,
}

if __name__ == "__main__":
    print("Config loaded:")
    print(config.model_dump_json(indent=2))

