"""Main FastAPI application."""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from app.config import Settings, get_settings
from app.observability import initialize_observability

logger = logging.getLogger(__name__)

# Prometheus metrics
request_count = Counter(
    "app_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

request_duration = Histogram(
    "app_request_duration_seconds",
    "HTTP request duration",
    ["method", "endpoint"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager."""
    logger.info("Application startup")
    yield
    logger.info("Application shutdown")


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure FastAPI application."""
    if settings is None:
        settings = get_settings()

    initialize_observability(settings)

    app = FastAPI(
        title=settings.app_name,
        debug=settings.debug,
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health():
        """Health check endpoint."""
        request_count.labels(method="GET", endpoint="/health", status=200).inc()
        return {
            "status": "healthy",
            "service": settings.app_name,
        }

    @app.get("/readiness")
    async def readiness():
        """Readiness probe endpoint."""
        request_count.labels(method="GET", endpoint="/readiness", status=200).inc()
        return {"ready": True}

    @app.get("/liveness")
    async def liveness():
        """Liveness probe endpoint."""
        request_count.labels(method="GET", endpoint="/liveness", status=200).inc()
        return {"alive": True}

    @app.get("/metrics")
    async def metrics():
        """Prometheus metrics endpoint."""
        return Response(
            content=generate_latest(),
            media_type="text/plain; charset=utf-8",
        )

    @app.get("/api/v1/status")
    async def status():
        """Get application status."""
        request_count.labels(method="GET", endpoint="/api/v1/status", status=200).inc()
        return {
            "service": settings.app_name,
            "version": "0.1.0",
            "status": "operational",
        }

    return app


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    app = create_app(settings)
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level=settings.log_level.lower(),
    )
