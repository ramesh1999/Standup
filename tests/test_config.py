"""Tests for configuration module."""


from infra.config import Settings, get_settings, load_settings


def test_settings_defaults() -> None:
    """Test that settings have sensible defaults."""
    settings = Settings()
    assert settings.environment == "development"
    assert settings.api_port == 8000
    assert settings.log_level == "INFO"
    assert settings.redis_port == 6379


def test_get_redis_url() -> None:
    """Test Redis URL generation."""
    settings = Settings(redis_host="testhost", redis_port=6379, redis_db=1)
    assert settings.get_redis_url() == "redis://testhost:6379/1"


def test_get_redis_url_override() -> None:
    """Test Redis URL override."""
    settings = Settings(redis_url="redis://custom:6380/2")
    assert settings.get_redis_url() == "redis://custom:6380/2"


def test_load_settings() -> None:
    """Test loading settings."""
    settings = load_settings()
    assert isinstance(settings, Settings)
    assert settings.environment is not None


def test_get_settings_singleton() -> None:
    """Test that get_settings returns singleton."""
    settings1 = get_settings()
    settings2 = get_settings()
    assert settings1 is settings2
