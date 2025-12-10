"""Logging and structured logging utilities."""

import logging
import sys
from typing import Any, Callable, Dict, MutableMapping, Optional

import structlog


def setup_logging(
    level: str = "INFO",
    format_type: str = "json",
    service_name: str = "audio-ml",
) -> None:
    """Set up structured logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_type: Log format type ('json' or 'plain')
        service_name: Name of the service for log context
    """
    # Configure structlog
    if format_type == "json":
        processors: list[Callable[[Any, str, MutableMapping[str, Any]], Any]] = [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ]
        formatter_processors: list[Callable[[Any, str, MutableMapping[str, Any]], Any]] = [
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:
        processors = [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ]
        formatter_processors = [
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.dev.ConsoleRenderer(),
        ]

    structlog.configure(
        processors=processors,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure standard logging with structlog formatter
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            processors=formatter_processors,
            foreign_pre_chain=[
                structlog.stdlib.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
            ],
        )
    )

    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, level.upper()))


def get_logger(name: str) -> Any:
    """Get a structured logger instance.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Structured logger instance
    """
    return structlog.get_logger(name)


class StructuredLoggerAdapter:
    """Adapter for structured logging with context."""

    def __init__(self, logger: structlog.BoundLogger, context: Optional[Dict[str, Any]] = None):
        """Initialize logger adapter.

        Args:
            logger: Structured logger instance
            context: Initial context dictionary
        """
        self.logger = logger
        self.context = context or {}

    def bind(self, **kwargs: Any) -> "StructuredLoggerAdapter":
        """Bind context variables.

        Args:
            **kwargs: Context variables

        Returns:
            New adapter with updated context
        """
        new_context = {**self.context, **kwargs}
        return StructuredLoggerAdapter(self.logger, new_context)

    def debug(self, message: str, **kwargs: Any) -> None:
        """Log debug message."""
        self.logger.debug(message, **{**self.context, **kwargs})

    def info(self, message: str, **kwargs: Any) -> None:
        """Log info message."""
        self.logger.info(message, **{**self.context, **kwargs})

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log warning message."""
        self.logger.warning(message, **{**self.context, **kwargs})

    def error(self, message: str, **kwargs: Any) -> None:
        """Log error message."""
        self.logger.error(message, **{**self.context, **kwargs})

    def critical(self, message: str, **kwargs: Any) -> None:
        """Log critical message."""
        self.logger.critical(message, **{**self.context, **kwargs})
