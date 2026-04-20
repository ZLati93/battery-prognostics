import numpy as np
import functools
import time
import warnings
from typing import Optional, Union, Callable, Any
from sklearn.metrics import mean_squared_error, mean_absolute_error

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error.
    
    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.
    
    Returns:
        RMSE score.
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.
    
    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.
    
    Returns:
        MAE score.
    """
    return mean_absolute_error(y_true, y_pred)

def accuracy(y_true: Union[np.ndarray, list], y_pred: Union[np.ndarray, list]) -> float:
    """
    Accuracy for classification (fraction of correct predictions).
    Assumes y_true/y_pred are class labels.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
    
    Returns:
        Accuracy score.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(y_true == y_pred)

def cache_predictions(maxsize: int = 128) -> Callable:
    """
    Decorator for caching predictions on repeated inputs.
    Hashes flattened X (assumes deterministic for same X).
    
    Args:
        maxsize: Max cache size (LRU).
    
    Usage:
        @cache_predictions()
        def predict(self, X): ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.lru_cache(maxsize=maxsize)
        def wrapper(self, X_tuple: tuple):
            X_array = np.array(X_tuple)
            orig_shape = getattr(X, 'shape', (len(X_tuple), ))
            X = X_array.reshape(orig_shape)
            return func(self, X)
        def cached_predict(self, X: np.ndarray) -> np.ndarray:
            X_tuple = tuple(X.flatten())
            return wrapper(self, X_tuple)
        return cached_predict
    return decorator

def time_execution(func: Callable) -> Callable:
    """
    Decorator to time function execution and print/log duration.
    
    Usage:
        @time_execution
        def train(self, X, y): ...
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        duration = time.time() - start
        print(f"{func.__name__} took {duration:.4f}s")
        return result
    return wrapper

def check_metrics(rmse_threshold: float = 0.05, mae_threshold: float = 0.03, 
                  raise_warning: bool = True) -> Callable:
    """
    Decorator for model predict/train: checks metrics vs y_true, warns if poor.
    Expects func to accept y_true=None kwarg.
    
    Args:
        rmse_threshold: Fail if RMSE > this.
        mae_threshold: Fail if MAE > this.
        raise_warning: Raise Warning if fail.
    
    Usage:
        @check_metrics()
        def predict(self, X, y_true=None): ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, y_true: Optional[np.ndarray] = None, **kwargs):
            result = func(*args, y_true=y_true, **kwargs)
            if y_true is not None:
                y_pred = result  # Assume predict returns y_pred
                rmse_val = rmse(y_true, y_pred)
                mae_val = mae(y_true, y_pred)
                if rmse_val > rmse_threshold or mae_val > mae_threshold:
                    msg = f"Poor metrics: RMSE={rmse_val:.4f} > {rmse_threshold}, MAE={mae_val:.4f} > {mae_threshold}"
                    if raise_warning:
                        warnings.warn(msg, UserWarning)
                    else:
                        print(msg)
            return result
        return wrapper
    return decorator


# Example usage / demo
if __name__ == "__main__":
    # Dummy model class for testing
    class DummyModel:
        @time_execution
        @check_metrics()
        def predict(self, X, y_true=None):
            return X.mean(axis=1)  # Dummy pred
    
    model = DummyModel()
    X = np.random.rand(5, 3)
    y = np.random.rand(5)
    preds = model.predict(X, y_true=y)
    print("Demo complete.")

