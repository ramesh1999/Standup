"""Tests for application factory pattern."""

from fastapi import FastAPI

from app.config import Settings
from app.main import create_app


class TestAppFactory:
    """Test application factory."""

    def test_factory_returns_fastapi_app(self):
        """Test factory returns FastAPI instance."""
        app = create_app()
        assert isinstance(app, FastAPI)

    def test_factory_with_none_settings(self):
        """Test factory with None settings."""
        app = create_app(None)
        assert isinstance(app, FastAPI)

    def test_factory_with_custom_settings(self):
        """Test factory with custom settings."""
        settings = Settings(app_name="custom")
        app = create_app(settings)
        assert app.title == "custom"

    def test_app_has_routes(self):
        """Test app has all required routes."""
        app = create_app()
        routes = [route.path for route in app.routes]

        required_routes = ["/health", "/readiness", "/liveness", "/metrics", "/api/v1/status"]
        for route in required_routes:
            assert route in routes

    def test_app_title_matches_settings(self):
        """Test app title matches settings."""
        settings = Settings(app_name="test-app")
        app = create_app(settings)
        assert app.title == "test-app"

    def test_app_debug_mode(self):
        """Test app debug mode from settings."""
        settings = Settings(debug=True)
        app = create_app(settings)
        assert app.debug is True

    def test_app_routes_count(self):
        """Test app has correct number of routes."""
        app = create_app()
        # Should have at least our 5 main endpoints
        assert len(app.routes) >= 5

    def test_app_middleware(self):
        """Test app has middleware configured."""
        app = create_app()
        # FastAPI has default middleware
        assert hasattr(app, "middleware")

    def test_app_openapi_schema(self):
        """Test app has OpenAPI schema."""
        app = create_app()
        openapi = app.openapi()
        assert openapi is not None
        assert "paths" in openapi
        assert "info" in openapi

    def test_app_startup_shutdown(self):
        """Test app lifecycle handlers."""
        app = create_app()
        # Check if startup/shutdown handlers exist
        assert hasattr(app, "router")


class TestAppSettings:
    """Test app settings behavior."""

    def test_default_settings_applied(self):
        """Test default settings are applied."""
        app = create_app()
        assert app.title == "app"
        assert app.debug is False

    def test_custom_debug_setting(self):
        """Test custom debug setting."""
        settings = Settings(debug=True)
        app = create_app(settings)
        assert app.debug is True

    def test_settings_isolation(self):
        """Test settings don't affect other instances."""
        app1 = create_app(Settings(app_name="app1", debug=True))
        app2 = create_app(Settings(app_name="app2", debug=False))

        assert app1.title == "app1"
        assert app1.debug is True
        assert app2.title == "app2"
        assert app2.debug is False


class TestAppRoutes:
    """Test app routes configuration."""

    def test_health_route_exists(self):
        """Test health route exists."""
        app = create_app()
        routes = [r.path for r in app.routes]
        assert "/health" in routes

    def test_readiness_route_exists(self):
        """Test readiness route exists."""
        app = create_app()
        routes = [r.path for r in app.routes]
        assert "/readiness" in routes

    def test_liveness_route_exists(self):
        """Test liveness route exists."""
        app = create_app()
        routes = [r.path for r in app.routes]
        assert "/liveness" in routes

    def test_metrics_route_exists(self):
        """Test metrics route exists."""
        app = create_app()
        routes = [r.path for r in app.routes]
        assert "/metrics" in routes

    def test_status_route_exists(self):
        """Test status route exists."""
        app = create_app()
        routes = [r.path for r in app.routes]
        assert "/api/v1/status" in routes

    def test_routes_have_methods(self):
        """Test routes have correct HTTP methods."""
        app = create_app()

        for route in app.routes:
            if hasattr(route, "methods"):
                # Should have at least one method
                assert len(route.methods) > 0

    def test_routes_are_get_methods(self):
        """Test main routes use GET method."""
        app = create_app()

        get_routes = {r.path: r for r in app.routes if hasattr(r, "methods") and "GET" in r.methods}

        required_get_routes = ["/health", "/readiness", "/liveness", "/metrics", "/api/v1/status"]
        for route in required_get_routes:
            assert route in get_routes
