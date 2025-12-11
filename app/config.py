"""Application configuration."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    app_name: str = "app"
    debug: bool = False

    # Database
    database_url: str = "postgresql://user:password@db:5432/app"
    database_echo: bool = False

    # Redis
    redis_url: str = "redis://redis:6379/0"

    # OpenTelemetry
    otel_enabled: bool = True
    otel_jaeger_agent_host: str = "localhost"
    otel_jaeger_agent_port: int = 6831
    otel_service_name: str = "app"

    # Logging
    log_level: str = "INFO"
    structured_logging: bool = True

    # Prometheus
    prometheus_enabled: bool = True
    metrics_port: int = 8001


def get_settings() -> Settings:
    """Get application settings."""
    return Settings()
