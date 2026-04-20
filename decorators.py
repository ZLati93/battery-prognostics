#!/usr/bin/env python3
"""Decorators for timing, caching, input validation, and logging.
Integrates with project's logger.py via get_logger(category).

Usage examples at bottom.
"""

import functools
import time
import logging
from typing import Callable, Any, Dict, Union, Optional, Type
from logger import get_logger  # Project logger utility
import json
import numpy as np  # Already used, ensure

__all__ = ['timing', 'cache_results', 'validate_inputs', 'log_calls']

def timing(category: str = 'general') -> Callable:
    """Time function execution, log duration via get_logger(category).

    Args:
        category: Logger category (e.g., 'training', 'preprocessing').

    Example:
        @timing('training')
        def train_model(X, y):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            logger = get_logger(category)
            logger.info(f'Starting {func.__name__}')
            start = time.time()
            result = func(*args, **kwargs)
            duration = time.time() - start
            logger.info(f'{func.__name__} completed in {duration:.4f}s')
            return result
        return wrapper
    return decorator

def cache_results(maxsize: int = 128, typed: bool = False) -> Callable:
    """Cache function results using LRU cache on *args/**kwargs hash.
    Hashes args/kwargs to tuple for lru_cache.

    Args:
        maxsize: Maximum cache size.
        typed: Cache on type as well.

    Example:
        @cache_results(maxsize=256)
        def compute_features(df):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def make_hashable(x: Any) -> Any:
            if isinstance(x, dict):
                return tuple(sorted((k, make_hashable(v)) for k, v in x.items()))
            if isinstance(x, (list, tuple)):
                return tuple(make_hashable(i) for i in x)
            if isinstance(x, np.ndarray):
                return tuple(x.flatten())
            return x

        @functools.lru_cache(maxsize=maxsize, typed=typed)
        def wrapper(cached_args: str, cached_kwargs: str):
            args = json.loads(cached_args)
            kwargs = json.loads(cached_kwargs)
            return func(*args, **kwargs)

        def cached_func(*args, **kwargs):
            # Hashable versions
            hash_args = tuple(make_hashable(a) for a in args)
            hash_kwargs = make_hashable(kwargs)
            cached_args_str = json.dumps(hash_args)
            cached_kwargs_str = json.dumps(hash_kwargs)
            return wrapper(cached_args_str, cached_kwargs_str)

        return cached_func
    return decorator

def validate_inputs(schema: Dict[str, Dict[str, Any]]) -> Callable:
    """Validate *args/**kwargs against schema (type, min, max, etc.).

    Schema format:
        {'arg_name': {'type': int/float/str/list, 'min': 0, 'max': 100, ...}}

    Supports positional args via indices.

    Example:
        schema = {'cycle': {'type': int, 'min': 1},
                  'X': {'type': 'pd.DataFrame', 'shape_min': (1,3)}}
        @validate_inputs(schema)
        def predict(cycle: int, X: pd.DataFrame):
            ...

    Raises ValueError on failure.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Bind args/kwargs to func params
            import inspect
            sig = inspect.signature(func)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()

            for name, value in bound.arguments.items():
                if name not in schema:
                    continue
                spec = schema[name]

                # Type check
                if 'type' in spec:
                    if not isinstance(value, spec['type']):
                        raise ValueError(f"{func.__name__}: '{name}' must be {spec['type']}, got {type(value)}")

                # Min/max numeric
                if isinstance(value, (int, float)) and 'min' in spec and value < spec['min']:
                    raise ValueError(f"{func.__name__}: '{name}'={value} < min {spec['min']}")
                if isinstance(value, (int, float)) and 'max' in spec and value > spec['max']:
                    raise ValueError(f"{func.__name__}: '{name}'={value} > max {spec['max']}")

                # Pandas DataFrame shape
                if 'pd.DataFrame' == str(spec.get('type', '')):
                    if 'shape_min' in spec:
                        if value.shape[0] < spec['shape_min'][0] or value.shape[1] < spec['shape_min'][1]:
                            raise ValueError(f"{func.__name__}: '{name}' shape {value.shape} too small, min {spec['shape_min']}")

            return func(*args, **kwargs)
        return wrapper
    return decorator

def log_calls(category: str = 'general', log_args: bool = True, log_result: bool = False) -> Callable:
    """Log function calls: entry, exit, optional args/kwargs/result.

    Args:
        category: Logger category.
        log_args: Log input args/kwargs.
        log_result: Log return value (careful with large objects).

    Example:
        @log_calls('api', log_args=True)
        def predict_soh(request):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            logger = get_logger(category)
            logger.info(f'Calling {func.__name__}')
            if log_args:
                logger.debug(f'{func.__name__} args: {args}, kwargs: {kwargs}')

            result = func(*args, **kwargs)

            logger.info(f'{func.__name__} completed')
            if log_result:
                logger.debug(f'{func.__name__} result: {result}')
            return result
        return wrapper
    return decorator

if __name__ == '__main__':
    """Demo compatible with project types."""
    import pandas as pd
    import numpy as np
    from logger import get_logger  # Assume available

    # Mock class like SOHModel
    class MockModel:
        @timing('demo')
        @log_calls('demo')
        @validate_inputs({'X': {'type': 'pd.DataFrame', 'shape_min': (1,2)},
                          'cycle': {'type': int, 'min': 1}})
        @cache_results()
        def predict(self, cycle: int, X: pd.DataFrame):
            """Mock predict."""
            return np.mean(X.values) * (100 - cycle * 0.1)  # Dummy SOH

    # Test
    model = MockModel()
    df = pd.DataFrame(np.random.rand(5,3), columns=['feat1','feat2','feat3'])
    print(model.predict(50, df))
    print(model.predict(50, df))  # Cached hit
    # model.predict(0, df)  # Validation error
    print('Demo complete. Check logs/demo.log')
