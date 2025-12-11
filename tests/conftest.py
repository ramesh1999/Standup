"""Test configuration and fixtures."""

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings."""
    return Settings(
        app_name="test-app",
        debug=True,
        database_url="sqlite:///:memory:",
        redis_url="redis://localhost:6379/1",
        otel_enabled=False,
        prometheus_enabled=True,
        structured_logging=False,
    )


@pytest.fixture
def app(test_settings: Settings):
    """Create test app."""
    return create_app(test_settings)


@pytest.fixture
def client(app):
    """Create test client."""
    return TestClient(app)
