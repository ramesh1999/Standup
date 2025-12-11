"""Observability setup for OpenTelemetry and logging."""

import logging
import logging.config
from typing import Optional

import structlog
from opentelemetry import trace
from opentelemetry.exporter.jaeger.thrift import JaegerExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from app.config import Settings


def setup_tracing(settings: Settings) -> Optional[TracerProvider]:
    """Setup OpenTelemetry tracing."""
    if not settings.otel_enabled:
        return None

    resource = Resource.create(
        {
            SERVICE_NAME: settings.otel_service_name,
            "environment": "development" if settings.debug else "production",
        }
    )

    jaeger_exporter = JaegerExporter(
        agent_host_name=settings.otel_jaeger_agent_host,
        agent_port=settings.otel_jaeger_agent_port,
    )

    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(SimpleSpanProcessor(jaeger_exporter))
    trace.set_tracer_provider(tracer_provider)

    return tracer_provider


def setup_metrics(settings: Settings) -> Optional[bool]:
    """Setup OpenTelemetry metrics."""
    if not settings.prometheus_enabled:
        return None

    return True


def setup_logging(settings: Settings) -> None:
    """Setup structured logging."""
    if settings.structured_logging:
        structlog.configure(
            processors=[
                structlog.stdlib.filter_by_level,
                structlog.stdlib.add_logger_name,
                structlog.stdlib.add_log_level,
                structlog.stdlib.PositionalArgumentsFormatter(),
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.UnicodeDecoder(),
                structlog.processors.JSONRenderer(),
            ],
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )
    else:
        logging.basicConfig(
            level=settings.log_level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )


def setup_instrumentations() -> None:
    """Setup automatic instrumentations for libraries."""
    FastAPIInstrumentor().instrument()
    SQLAlchemyInstrumentor().instrument()
    RedisInstrumentor().instrument()


def initialize_observability(settings: Settings) -> None:
    """Initialize all observability components."""
    setup_logging(settings)
    setup_tracing(settings)
    setup_metrics(settings)
    setup_instrumentations()
