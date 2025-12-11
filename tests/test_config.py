"""Tests for configuration module."""

from app.config import Settings, get_settings


def test_default_settings():
    """Test default settings."""
    settings = Settings()
    assert settings.app_name == "app"
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.otel_enabled is True
    assert settings.prometheus_enabled is True


def test_custom_settings():
    """Test custom settings."""
    settings = Settings(
        app_name="test-app",
        debug=True,
        log_level="DEBUG",
    )
    assert settings.app_name == "test-app"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"


def test_database_url():
    """Test database URL configuration."""
    settings = Settings(
        database_url="postgresql://localhost/testdb",
    )
    assert "postgresql" in settings.database_url
    assert "localhost" in settings.database_url


def test_redis_url():
    """Test Redis URL configuration."""
    settings = Settings(
        redis_url="redis://localhost:6379/0",
    )
    assert "redis" in settings.redis_url
    assert "6379" in settings.redis_url


def test_opentelemetry_configuration():
    """Test OpenTelemetry configuration."""
    settings = Settings(
        otel_enabled=True,
        otel_jaeger_agent_host="jaeger.example.com",
        otel_jaeger_agent_port=6831,
        otel_service_name="test-service",
    )
    assert settings.otel_enabled is True
    assert settings.otel_jaeger_agent_host == "jaeger.example.com"
    assert settings.otel_jaeger_agent_port == 6831
    assert settings.otel_service_name == "test-service"


def test_logging_configuration():
    """Test logging configuration."""
    settings = Settings(
        log_level="WARNING",
        structured_logging=True,
    )
    assert settings.log_level == "WARNING"
    assert settings.structured_logging is True


def test_prometheus_configuration():
    """Test Prometheus configuration."""
    settings = Settings(
        prometheus_enabled=True,
        metrics_port=9090,
    )
    assert settings.prometheus_enabled is True
    assert settings.metrics_port == 9090


def test_get_settings():
    """Test get_settings factory function."""
    settings = get_settings()
    assert isinstance(settings, Settings)


def test_settings_case_insensitive():
    """Test case insensitive settings."""
    settings = Settings(log_level="DEBUG")
    assert settings.log_level == "DEBUG"


def test_otel_disabled():
    """Test OpenTelemetry disabled."""
    settings = Settings(otel_enabled=False)
    assert settings.otel_enabled is False


def test_structured_logging_disabled():
    """Test structured logging disabled."""
    settings = Settings(structured_logging=False)
    assert settings.structured_logging is False
