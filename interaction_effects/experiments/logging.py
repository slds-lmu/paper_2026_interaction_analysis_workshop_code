"""
This module provides functions to set up logging for experiments and worker processes.
"""

import logging
import multiprocessing
import sys
import warnings
from logging.handlers import QueueHandler, QueueListener
from pathlib import Path


def _warning_to_logger(message, category, filename, lineno, file=None, line=None):
    """
    Convert warnings to log messages.
    """
    logging.warning(f"{category.__name__} at {filename} - {lineno}: {message}")


def setup_logger(log_file: Path, log_level=logging.INFO):
    """
    Configure a logger that writes to both file and console.

    Parameters:
    -----------
    log_file : Path
        The file path where logs will be saved.
    log_level : int, optional
        The logging level (default is logging.INFO).

    Returns:
    --------
    logging.Logger
        Configured logger instance that logs to both file and console.
    """
    # Create a queue for passing logging messages between processes
    queue = multiprocessing.Queue()

    # Create file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(processName)s - %(levelname)s - %(message)s")
    )

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(processName)s - %(levelname)s - %(message)s")
    )

    # Configure root logger
    logging.basicConfig(level=log_level, handlers=[file_handler, console_handler])

    # Create a listener that will handle logs from the queue
    listener = QueueListener(queue, file_handler, console_handler)
    listener.start()

    # Redirect warnings to logging
    warnings.showwarning = _warning_to_logger

    return queue, listener


def configure_worker_logger(queue):
    """
    Configure logging for worker processes.
    """
    logger = logging.getLogger()
    logger.handlers = []  # Remove any existing handlers
    logger.addHandler(QueueHandler(queue))
    logger.setLevel(logging.INFO)
    warnings.showwarning = _warning_to_logger
