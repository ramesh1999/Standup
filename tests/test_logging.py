"""Tests for logging utilities."""

import logging

import pytest

from utils.logging import StructuredLoggerAdapter, get_logger, setup_logging


def test_setup_logging_json(caplog: pytest.LogCaptureFixture) -> None:
    """Test logging setup with JSON format."""
    with caplog.at_level(logging.INFO):
        setup_logging(level="INFO", format_type="json")
        logger = get_logger(__name__)
        logger.info("Test message")


def test_setup_logging_plain(caplog: pytest.LogCaptureFixture) -> None:
    """Test logging setup with plain format."""
    with caplog.at_level(logging.INFO):
        setup_logging(level="INFO", format_type="plain")
        logger = get_logger(__name__)
        logger.info("Test message")


def test_get_logger() -> None:
    """Test getting a logger."""
    logger = get_logger("test_module")
    assert logger is not None


def test_structured_logger_adapter() -> None:
    """Test structured logger adapter."""
    logger = get_logger("test_adapter")
    adapter = StructuredLoggerAdapter(logger, context={"request_id": "123"})

    # Test binding
    bound_adapter = adapter.bind(user_id="456")
    assert bound_adapter.context["request_id"] == "123"
    assert bound_adapter.context["user_id"] == "456"

    # Original context should be unchanged
    assert "user_id" not in adapter.context


def test_structured_logger_adapter_logging() -> None:
    """Test structured logger adapter logging methods."""
    logger = get_logger("test_adapter_logging")
    adapter = StructuredLoggerAdapter(logger)

    # These should not raise exceptions
    adapter.debug("Debug message")
    adapter.info("Info message")
    adapter.warning("Warning message")
    adapter.error("Error message")
    adapter.critical("Critical message")
