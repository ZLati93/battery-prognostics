import pytest
import numpy as np
import os
import joblib
from unittest.mock import Mock, patch, MagicMock
import logging
from soh_model import SOHModel
from rul_model import RULModel
from sklearn.exceptions import NotFittedError

@pytest.fixture
def sample_X():
    """Valid 2D feature matrix (5 samples, 3 features)."""
    return np.array([[1.0, 2.0, 3.0],
                     [2.0, 4.0, 6.0],
                     [3.0, 6.0, 9.0],
                     [4.0, 8.0, 12.0],
                     [5.0, 10.0, 15.0]], dtype=np.float32)

@pytest.fixture
def sample_y():
    """Valid target vector matching sample_X shape."""
    return np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)

@pytest.fixture
def empty_X():
    """Empty 2D array."""
    return np.array([], dtype=np.float32).reshape(0, 3)

@pytest.fixture
def tmp_model_path(tmp_path):
    """Temporary path for model save/load."""
    return str(tmp_path / "test_model.joblib")

class TestSOHModel:
    def test_init_success(self, tmp_model_path):
        model = SOHModel()
        assert not model.is_fitted
        assert model.model_path is None

    def test_train_success(self, sample_X, sample_y):
        model = SOHModel()
        with patch.object(model.model, 'fit') as mock_fit:
            model.train(sample_X, sample_y)
            mock_fit.assert_called_once_with(sample_X, sample_y)
            assert model.is_fitted is True

    def test_train_empty_X(self, sample_y, empty_X):
        model = SOHModel()
        with pytest.raises(ValueError, match="Training data cannot be empty"):
            model.train(empty_X, sample_y)

    def test_train_empty_y(self, sample_X):
        model = SOHModel()
        empty_y = np.array([])
        with pytest.raises(ValueError, match="Training data cannot be empty"):
            model.train(sample_X, empty_y)

    def test_train_shape_mismatch(self, sample_X):
        model = SOHModel()
        y_mismatch = np.array([1.0, 2.0])  # len != 5
        with pytest.raises(ValueError, match="Number of samples"):
            model.train(sample_X, y_mismatch)

    def test_train_1d_X(self, sample_y):
        model = SOHModel()
        x_1d = np.array([1,2,3,4,5])
        with pytest.raises(ValueError, match="X must be 2D"):
            model.train(x_1d, sample_y)

    def test_predict_success(self, sample_X, sample_y, tmp_model_path):
        model = SOHModel()
        model.train(sample_X, sample_y)  # fits via mock in train test, but here real
        with patch.object(model.model, 'predict', return_value=np.array([1.1, 2.1, 3.1, 4.1, 5.1])):
            preds = model.predict(sample_X)
            assert len(preds) == 5

    def test_predict_not_fitted(self, sample_X):
        model = SOHModel()
        with pytest.raises(NotFittedError, match="Model has not been trained"):
            model.predict(sample_X)

    def test_predict_empty_X(self, sample_y):
        model = SOHModel()
        model.model.fit(np.array([[1]]), sample_y[:1])  # mock fitted
        model.is_fitted = True
        with pytest.raises(ValueError, match="Input X cannot be empty"):
            model.predict(empty_X)

    def test_predict_1d_X(self, sample_y):
        model = SOHModel()
        model.model.fit(np.array([[1]]), sample_y[:1])
        model.is_fitted = True
        x_1d = np.array([1.0])
        with pytest.raises(ValueError, match="X must be 2D"):
            model.predict(x_1d)

    def test_save_load_roundtrip(self, sample_X, sample_y, tmp_model_path):
        # Train and save
        model1 = SOHModel()
        model1.train(sample_X, sample_y)
        model1.save(tmp_model_path)
        
        # Load new instance
        model2 = SOHModel(model_path=tmp_model_path)
        assert model2.is_fitted is True
        
        # Predict should work
        preds2 = model2.predict(sample_X)
        assert len(preds2) == 5

class TestRULModel:
    def test_init_success(self, tmp_model_path):
        model = RULModel()
        assert not model.is_fitted
        assert model.model_path is None

    @patch('rul_model.logging.getLogger')
    def test_train_success(self, mock_get_logger, sample_X, sample_y):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        
        with patch.object(model.model, 'fit') as mock_fit:
            model.train(sample_X, sample_y)
            mock_fit.assert_called()
            assert model.is_fitted is True
            assert len(model.feature_names_) == sample_X.shape[1]
            mock_logger.info.assert_called()  # Logs called

    @patch('rul_model.logging.getLogger')
    def test_train_empty_X(self, mock_get_logger, sample_y, empty_X):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        with pytest.raises(ValueError, match="Training data cannot be empty"):
            model.train(empty_X, sample_y)

    @patch('rul_model.logging.getLogger')
    def test_train_empty_y(self, mock_get_logger, sample_X):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        empty_y = np.array([])
        with pytest.raises(ValueError, match="Training data cannot be empty"):
            model.train(sample_X, empty_y)

    @patch('rul_model.logging.getLogger')
    def test_train_shape_mismatch(self, mock_get_logger, sample_X):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        y_mismatch = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="X has"):
            model.train(sample_X, y_mismatch)

    @patch('rul_model.logging.getLogger')
    def test_train_1d_X(self, mock_get_logger, sample_y):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        x_1d = np.array([1,2,3,4,5])
        with pytest.raises(ValueError, match="X must be 2D"):
            model.train(x_1d, sample_y)

    @patch('rul_model.logging.getLogger')
    def test_predict_success(self, mock_get_logger, sample_X, sample_y):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        model.is_fitted = True
        model.feature_names_ = ['f0', 'f1', 'f2']
        
        with patch.object(model.model, 'predict', return_value=np.array([10.0, 20.0])):
            preds = model.predict(sample_X[:2])
            assert len(preds) == 2
            mock_logger.info.assert_called()

    @patch('rul_model.logging.getLogger')
    def test_predict_not_fitted(self, mock_get_logger, sample_X):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        with pytest.raises(NotFittedError, match="Model not trained"):
            model.predict(sample_X)

    @patch('rul_model.logging.getLogger')
    def test_predict_empty_X(self, mock_get_logger):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        model.is_fitted = True
        with pytest.raises(ValueError, match="Input X cannot be empty"):
            model.predict(empty_X)

    @patch('rul_model.logging.getLogger')
    def test_predict_feature_mismatch_warning(self, mock_get_logger, sample_X):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        model.is_fitted = True
        model.feature_names_ = ['f0']  # mismatch
        
        with patch.object(model.model, 'predict'):
            model.predict(sample_X[:1])  # triggers warning
            mock_logger.warning.assert_called()

    @patch('rul_model.logging.getLogger')
    def test_evaluate_success(self, mock_get_logger, sample_X, sample_y):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        model = RULModel()
        model.is_fitted = True
        
        with patch.object(model.model, 'predict', return_value=sample_y):
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            metrics = model.evaluate(sample_X, sample_y)
            assert 'mse' in metrics
            assert 'mae' in metrics
            assert 'r2' in metrics
            mock_logger.info.assert_called()

    @patch('rul_model.logging.getLogger')
    def test_save_load_roundtrip(self, mock_get_logger, sample_X, sample_y, tmp_model_path):
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger
        
        # Train and save
        model1 = RULModel()
        with patch.object(model1.model, 'fit'):
            model1.train(sample_X, sample_y)
        model1.save(tmp_model_path)
        
        # Load
        model2 = RULModel(model_path=tmp_model_path)
        assert model2.is_fitted is True
        
        # Predict
        with patch.object(model2.model, 'predict', return_value=np.array([10.0]*5)):
            preds = model2.predict(sample_X)
            assert len(preds) == 5

