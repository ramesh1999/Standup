"""Tests for observability module."""

from app.config import Settings
from app.observability import (
    initialize_observability,
    setup_instrumentations,
    setup_logging,
    setup_metrics,
    setup_tracing,
)


def test_setup_logging_default():
    """Test logging setup with default settings."""
    settings = Settings(structured_logging=False)
    setup_logging(settings)


def test_setup_logging_structured():
    """Test logging setup with structured logging."""
    settings = Settings(structured_logging=True)
    setup_logging(settings)


def test_setup_tracing_enabled():
    """Test tracing setup when enabled."""
    settings = Settings(otel_enabled=True)
    tracer_provider = setup_tracing(settings)
    assert tracer_provider is not None


def test_setup_tracing_disabled():
    """Test tracing setup when disabled."""
    settings = Settings(otel_enabled=False)
    tracer_provider = setup_tracing(settings)
    assert tracer_provider is None


def test_setup_metrics_enabled():
    """Test metrics setup when enabled."""
    settings = Settings(prometheus_enabled=True)
    meter_provider = setup_metrics(settings)
    assert meter_provider is not None


def test_setup_metrics_disabled():
    """Test metrics setup when disabled."""
    settings = Settings(prometheus_enabled=False)
    meter_provider = setup_metrics(settings)
    assert meter_provider is None


def test_setup_metrics_port():
    """Test metrics port configuration."""
    settings = Settings(prometheus_enabled=True, metrics_port=8001)
    assert settings.metrics_port == 8001


def test_setup_instrumentations():
    """Test instrumentations setup."""
    setup_instrumentations()


def test_initialize_observability_full():
    """Test full observability initialization."""
    settings = Settings(
        otel_enabled=True,
        prometheus_enabled=True,
        structured_logging=True,
    )
    initialize_observability(settings)


def test_initialize_observability_minimal():
    """Test minimal observability initialization."""
    settings = Settings(
        otel_enabled=False,
        prometheus_enabled=False,
        structured_logging=False,
    )
    initialize_observability(settings)


def test_jaeger_configuration():
    """Test Jaeger configuration."""
    settings = Settings(
        otel_enabled=True,
        otel_jaeger_agent_host="jaeger-host",
        otel_jaeger_agent_port=6831,
    )
    assert settings.otel_jaeger_agent_host == "jaeger-host"
    assert settings.otel_jaeger_agent_port == 6831


def test_service_name_configuration():
    """Test service name configuration."""
    settings = Settings(
        otel_service_name="my-service",
    )
    assert settings.otel_service_name == "my-service"
    tracer_provider = setup_tracing(settings)
    assert tracer_provider is not None
