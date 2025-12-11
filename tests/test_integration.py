"""Integration tests for the application."""

from fastapi.testclient import TestClient


class TestHealthCheckIntegration:
    """Test health check integration."""

    def test_health_flow(self, client: TestClient):
        """Test complete health check flow."""
        # Initial health check
        response = client.get("/health")
        assert response.status_code == 200

        # Readiness check
        readiness = client.get("/readiness")
        assert readiness.status_code == 200

        # Liveness check
        liveness = client.get("/liveness")
        assert liveness.status_code == 200

    def test_sequential_requests(self, client: TestClient):
        """Test multiple sequential requests."""
        for _ in range(5):
            response = client.get("/health")
            assert response.status_code == 200


class TestMetricsIntegration:
    """Test metrics collection integration."""

    def test_metrics_after_requests(self, client: TestClient):
        """Test metrics are recorded after requests."""
        # Make requests
        client.get("/health")
        client.get("/api/v1/status")

        # Check metrics
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "app_requests_total" in metrics.text

    def test_metrics_content_type(self, client: TestClient):
        """Test metrics response content type."""
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]


class TestAPIEndpoints:
    """Test all API endpoints."""

    def test_all_endpoints_accessible(self, client: TestClient):
        """Test all endpoints are accessible."""
        endpoints = [
            "/health",
            "/readiness",
            "/liveness",
            "/api/v1/status",
            "/metrics",
        ]

        for endpoint in endpoints:
            response = client.get(endpoint)
            assert response.status_code == 200, f"Failed: {endpoint}"

    def test_json_response_endpoints(self, client: TestClient):
        """Test endpoints return valid JSON."""
        json_endpoints = [
            "/health",
            "/readiness",
            "/liveness",
            "/api/v1/status",
        ]

        for endpoint in json_endpoints:
            response = client.get(endpoint)
            assert response.status_code == 200
            # Should not raise
            response.json()

    def test_response_structure(self, client: TestClient):
        """Test response structure consistency."""
        # Health response
        health = client.get("/health").json()
        assert "status" in health
        assert "service" in health

        # Status response
        status = client.get("/api/v1/status").json()
        assert "service" in status
        assert "version" in status
        assert "status" in status

    def test_readiness_response(self, client: TestClient):
        """Test readiness response structure."""
        response = client.get("/readiness")
        data = response.json()
        assert data.get("ready") is True

    def test_liveness_response(self, client: TestClient):
        """Test liveness response structure."""
        response = client.get("/liveness")
        data = response.json()
        assert data.get("alive") is True


class TestErrorHandling:
    """Test error handling."""

    def test_nonexistent_endpoint(self, client: TestClient):
        """Test 404 for nonexistent endpoint."""
        response = client.get("/nonexistent")
        assert response.status_code == 404

    def test_invalid_method(self, client: TestClient):
        """Test 405 for invalid method."""
        response = client.post("/health")
        assert response.status_code == 405

    def test_malformed_url(self, client: TestClient):
        """Test handling of malformed URLs."""
        response = client.get("/api/v1/status/extra/path")
        assert response.status_code == 404


class TestConcurrency:
    """Test concurrent request handling."""

    def test_parallel_requests(self, client: TestClient):
        """Test handling multiple concurrent-like requests."""
        responses = []
        for _ in range(10):
            response = client.get("/health")
            responses.append(response)

        assert all(r.status_code == 200 for r in responses)

    def test_mixed_endpoint_requests(self, client: TestClient):
        """Test requests to mixed endpoints."""
        endpoints = ["/health", "/api/v1/status", "/metrics", "/readiness"]

        for endpoint in endpoints * 2:
            response = client.get(endpoint)
            assert response.status_code == 200


class TestResponseValidation:
    """Test response validation."""

    def test_status_endpoint_version(self, client: TestClient):
        """Test status endpoint returns version."""
        response = client.get("/api/v1/status")
        data = response.json()
        assert data["version"] == "0.1.0"

    def test_health_endpoint_service_name(self, client: TestClient):
        """Test health endpoint includes service name."""
        response = client.get("/health")
        data = response.json()
        assert data["service"] == "test-app"

    def test_status_operational(self, client: TestClient):
        """Test status is operational."""
        response = client.get("/api/v1/status")
        data = response.json()
        assert data["status"] == "operational"
