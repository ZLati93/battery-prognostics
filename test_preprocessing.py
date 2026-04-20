import pytest
import pandas as pd
import numpy as np
import os
from unittest.mock import Mock, patch
from data_loader import DataLoader
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from logger import get_logger

@pytest.fixture
def tmp_path(tmp_path):
    return tmp_path

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'cycle': [1,2,3,4,5],
        'SOH': [1.0, 0.99, 0.98, 0.97, 0.96],
        'voltage': [3.7, 3.69, 3.68, 3.67, 3.66],
        'temperature': [25, 25.1, 25.2, 25.3, 25.4]
    })

@pytest.fixture
def mock_logger(monkeypatch):
    mock_log = Mock()
    monkeypatch.setattr('data_cleaner.get_logger', lambda *a: mock_log)
    monkeypatch.setattr('feature_engineer.get_logger', lambda *a: mock_log)
    monkeypatch.setattr('logger.get_logger', lambda *a: mock_log)
    return mock_log

@pytest.fixture
def tmp_csv_file(tmp_path):
    df = pd.DataFrame({
        'battery_id': ['B5'] * 100 + ['B6'] * 50,
        'cycle': list(range(1, 151)),
        'SOH': np.linspace(1.0, 0.8, 150),
        'voltage': np.random.normal(3.7, 0.1, 150),
        'temperature': np.random.normal(25, 5, 150),
        'capacity': np.linspace(2.0, 1.6, 150)
    })
    file_path = tmp_path / 'battery_data.csv'
    df.to_csv(file_path, index=False)
    return str(file_path)

class TestDataLoader:
    def test_init_success(self, tmp_csv_file):
        loader = DataLoader(tmp_csv_file)
        assert len(loader) == 150
        assert 'battery_id' in loader.df.columns

    def test_init_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match=r'File not found'):
            DataLoader(str(tmp_path / 'nonexistent.csv'))

    def test_init_empty_csv(self, tmp_path):
        empty_path = tmp_path / 'empty.csv'
        pd.DataFrame().to_csv(empty_path, index=False)
        with pytest.raises(ValueError, match='CSV file is empty'):
            DataLoader(str(empty_path))

    def test_init_no_battery_id(self, tmp_csv_file):
        df_no_id = pd.read_csv(tmp_csv_file)
        df_no_id = df_no_id.drop('battery_id', axis=1)
        new_path = tmp_csv_file.replace('.csv', '_no_id.csv')
        df_no_id.to_csv(new_path, index=False)
        with pytest.raises(ValueError, match="'battery_id' column"):
            DataLoader(new_path)

    def test_filter_battery(self, tmp_csv_file):
        loader = DataLoader(tmp_csv_file)
        b5 = loader.filter_battery('B5')
        assert len(b5) == 100

    def test_select_columns(self, tmp_csv_file):
        loader = DataLoader(tmp_csv_file)
        sub = loader.select_columns(['cycle', 'SOH'])
        assert sub.df.shape[1] == 2

    def test_split_train_test(self, tmp_csv_file):
        loader = DataLoader(tmp_csv_file)
        train, test = loader.split_train_test(0.2)
        assert len(train) + len(test) == 150

class TestDataCleaner:
    def test_init(self):
        cleaner = DataCleaner()
        assert cleaner.impute_method == 'mean'

    def test_fit_transform(self, sample_df):
        cleaner = DataCleaner()
        result = cleaner.fit_transform(sample_df)
        assert not result.isnull().any().any()

    def test_normalize(self, sample_df):
        cleaner = DataCleaner()
        result = cleaner.normalize(sample_df)
        assert (0 <= result[['cycle', 'SOH', 'voltage', 'temperature']] <= 1).all().all()

class TestFeatureEngineer:
    def test_fit_transform(self, sample_df, mock_logger):
        fe = FeatureEngineer()
        result = fe.fit_transform(sample_df)
        feat_cols = [col for col in result.columns if col.startswith('feat_')]
        assert len(feat_cols) > 0
        assert mock_logger.info.called

def test_integration(tmp_csv_file, mock_logger):
    loader = DataLoader(tmp_csv_file)
    df = loader.filter_battery('B5').df
    cleaner = DataCleaner()
    cleaned = cleaner.fit_transform(df)
    fe = FeatureEngineer()
    features = fe.fit_transform(cleaned)
    feat_cols = [col for col in features.columns if col.startswith('feat_')]
    assert len(feat_cols) >= 5
