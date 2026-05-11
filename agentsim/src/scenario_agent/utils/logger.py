"""Centralized logging configuration for the scenario simulator app.

This module provides a standardized logging setup for the entire application.
All modules should use get_logger(__name__) to obtain a configured logger.
"""
import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


# Default log format with timestamp, level, module, and message
DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Detailed format for debugging
DETAILED_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(funcName)s() - %(message)s"

# Simple format for production
SIMPLE_LOG_FORMAT = "%(levelname)s - %(name)s - %(message)s"


def setup_logging(
    level: str = "INFO",
    log_format: Optional[str] = None,
    date_format: Optional[str] = None,
    log_file: Optional[Path] = None,
    enable_detailed: bool = False
) -> None:
    """Setup centralized logging configuration for the application.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Custom log format string (uses DEFAULT_LOG_FORMAT if None)
        date_format: Custom date format string (uses DEFAULT_DATE_FORMAT if None)
        log_file: Optional path to log file (logs to console only if None)
        enable_detailed: If True, use detailed format with file/line info
        
    Example:
        >>> setup_logging(level="DEBUG", enable_detailed=True)
        >>> logger = get_logger(__name__)
        >>> logger.info("Application started")
    """
    # Determine format
    if log_format is None:
        if enable_detailed:
            log_format = DETAILED_LOG_FORMAT
        else:
            log_format = DEFAULT_LOG_FORMAT
    
    if date_format is None:
        date_format = DEFAULT_DATE_FORMAT
    
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(log_format, datefmt=date_format)
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Remove existing handlers to avoid duplicates
    root_logger.handlers.clear()
    
    # Console handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        # Ensure log directory exists
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        
        root_logger.info(f"Logging to file: {log_file}")
    
    root_logger.info(f"Logging initialized at {level} level")


def get_logger(name: str) -> logging.Logger:
    """Get a configured logger for a module.
    
    This function should be called at the module level:
    logger = get_logger(__name__)
    
    Args:
        name: Logger name (typically __name__ of the calling module)
        
    Returns:
        Configured logger instance
        
    Example:
        >>> # In your module
        >>> from scenario_agent.utils import get_logger
        >>> 
        >>> logger = get_logger(__name__)
        >>> logger.info("Module initialized")
        >>> logger.debug("Debug information")
        >>> logger.error("An error occurred")
    """
    return logging.getLogger(name)


def configure_logger_from_env() -> None:
    """Configure logging based on environment variables.
    
    This function reads LOG_LEVEL and ENABLE_DETAILED_LOGGING from
    environment configuration and sets up logging accordingly.
    
    Should be called once at application startup.
    """
    try:
        from env_config import LOG_LEVEL, ENABLE_DETAILED_LOGGING
        
        setup_logging(
            level=LOG_LEVEL,
            enable_detailed=ENABLE_DETAILED_LOGGING
        )
        
        # Now that logging is configured, log the configuration
        logger = logging.getLogger(__name__)
        logger.info(f"Logging configured from environment: level={LOG_LEVEL}, detailed={ENABLE_DETAILED_LOGGING}")
        
    except ImportError as e:
        # Fallback if env_config not available
        setup_logging(level="INFO", enable_detailed=False)
        logger = logging.getLogger(__name__)
        logger.warning(f"Could not import env_config ({e}), using fallback: level=INFO, detailed=False")


# Convenience functions for common logging patterns

def log_function_call(logger: logging.Logger, func_name: str, **kwargs) -> None:
    """Log a function call with its parameters.
    
    Args:
        logger: Logger instance
        func_name: Name of the function being called
        **kwargs: Function parameters to log
        
    Example:
        >>> logger = get_logger(__name__)
        >>> log_function_call(logger, "process_data", file="data.csv", rows=100)
        # Logs: "Calling process_data with: file=data.csv, rows=100"
    """
    params = ", ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.debug(f"Calling {func_name} with: {params}")


def log_execution_time(logger: logging.Logger, func_name: str, duration: float) -> None:
    """Log function execution time.
    
    Args:
        logger: Logger instance
        func_name: Name of the function
        duration: Execution time in seconds
        
    Example:
        >>> import time
        >>> logger = get_logger(__name__)
        >>> start = time.time()
        >>> # ... do work ...
        >>> log_execution_time(logger, "process_data", time.time() - start)
    """
    logger.info(f"{func_name} completed in {duration:.3f}s")


def log_error_with_context(
    logger: logging.Logger,
    error: Exception,
    context: Optional[dict] = None
) -> None:
    """Log an error with additional context information.
    
    Args:
        logger: Logger instance
        error: Exception that occurred
        context: Optional dictionary with context information
        
    Example:
        >>> logger = get_logger(__name__)
        >>> try:
        ...     risky_operation()
        ... except Exception as e:
        ...     log_error_with_context(logger, e, {"user_id": 123, "action": "upload"})
    """
    error_msg = f"Error: {type(error).__name__}: {str(error)}"
    
    if context:
        context_str = ", ".join(f"{k}={v}" for k, v in context.items())
        error_msg += f" | Context: {context_str}"
    
    logger.error(error_msg, exc_info=True)


# Module-level initialization
# This ensures logging is configured when the module is imported
_logging_initialized = False

def _ensure_logging_initialized():
    """Ensure logging is initialized exactly once."""
    global _logging_initialized
    if not _logging_initialized:
        try:
            configure_logger_from_env()
        except Exception:
            # Fallback to basic configuration
            setup_logging(level="INFO", enable_detailed=False)
        _logging_initialized = True


# Initialize on import
_ensure_logging_initialized()
