"""Tests for main application module."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_create_app():
    """Test app creation."""
    app = create_app()
    assert app is not None
    assert app.title == "app"


def test_health_endpoint(client: TestClient):
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "test-app"


def test_readiness_endpoint(client: TestClient):
    """Test readiness probe endpoint."""
    response = client.get("/readiness")
    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is True


def test_liveness_endpoint(client: TestClient):
    """Test liveness probe endpoint."""
    response = client.get("/liveness")
    assert response.status_code == 200
    data = response.json()
    assert data["alive"] is True


def test_metrics_endpoint(client: TestClient):
    """Test Prometheus metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]


def test_status_endpoint(client: TestClient):
    """Test status endpoint."""
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "test-app"
    assert data["version"] == "0.1.0"
    assert data["status"] == "operational"


def test_app_with_custom_settings():
    """Test app creation with custom settings."""
    settings = Settings(
        app_name="custom-app",
        debug=True,
    )
    app = create_app(settings)
    assert app.title == "custom-app"


def test_app_debug_mode(test_settings: Settings):
    """Test app debug mode."""
    test_settings.debug = True
    app = create_app(test_settings)
    assert app.debug is True


def test_app_production_mode(test_settings: Settings):
    """Test app production mode."""
    test_settings.debug = False
    app = create_app(test_settings)
    assert app.debug is False


def test_health_metric_incremented(client: TestClient):
    """Test that health endpoint increments metrics."""
    client.get("/health")

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "app_requests_total" in response.text


def test_multiple_endpoints_sequential(client: TestClient):
    """Test calling multiple endpoints sequentially."""
    endpoints = ["/health", "/readiness", "/liveness", "/api/v1/status"]
    for endpoint in endpoints:
        response = client.get(endpoint)
        assert response.status_code == 200


def test_metrics_format(client: TestClient):
    """Test Prometheus metrics format."""
    response = client.get("/metrics")
    assert response.status_code == 200
    content = response.text
    assert "# HELP" in content or "# TYPE" in content or "app_requests_total" in content
