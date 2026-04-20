import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional
import sys

class LoggingUtility:
    _instance: Optional['LoggingUtility'] = None
    _loggers = {}

    def __new__(cls, log_dir: str = 'logs'):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.log_dir = Path(log_dir)
            cls._instance.log_dir.mkdir(exist_ok=True)
        return cls._instance

    def get_logger(self, category: str) -> logging.Logger:
        if category not in self._loggers:
            logger = logging.getLogger(category)
            logger.setLevel(logging.INFO)

            # File handler with rotation
            log_file = self.log_dir / f'{category}.log'
            file_handler = RotatingFileHandler(
                log_file, maxBytes=10*1024*1024, backupCount=5
            )
            file_handler.setLevel(logging.INFO)

            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)

            # Set UTF-8 encoding for console output
            if hasattr(console_handler.stream, 'reconfigure'):
                console_handler.stream.reconfigure(encoding='utf-8')

            # Formatter
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)

            # Avoid duplicate handlers
            if not logger.handlers:
                logger.addHandler(file_handler)
                logger.addHandler(console_handler)

            self._loggers[category] = logger
        return self._loggers[category]

# Convenience functions
def get_logger(category: str) -> logging.Logger:
    logger_util = LoggingUtility()
    return logger_util.get_logger(category)

# Predefined categories
def log_preprocessing(msg: str, level: str = 'INFO'):
    logger = get_logger('preprocessing')
    getattr(logger, level.lower())(msg)

def log_training(msg: str, level: str = 'INFO'):
    logger = get_logger('training')
    getattr(logger, level.lower())(msg)

def log_api(msg: str, level: str = 'INFO'):
    logger = get_logger('api')
    getattr(logger, level.lower())(msg)

if __name__ == '__main__':
    # Test
    log_preprocessing('Test preprocessing log')
    log_training('Test training log', 'WARNING')
    log_api('Test API log', 'ERROR')
    print('Logger test complete. Check logs/')
