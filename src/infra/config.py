"""Centralized configuration management using Pydantic settings.

Supports environment-based configuration with .env file overrides and secrets.
"""

from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment-based configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    # Environment
    environment: str = Field(default="development", description="Environment name")
    debug: bool = Field(default=False, description="Debug mode")

    # API Settings
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_title: str = Field(default="Audio ML API", description="API title")
    api_version: str = Field(default="0.1.0", description="API version")

    # Database Settings
    database_url: Optional[str] = Field(default=None, description="PostgreSQL connection URL")
    database_pool_size: int = Field(default=10, description="Database connection pool size")
    database_max_overflow: int = Field(default=20, description="Database max overflow connections")

    # Redis Settings
    redis_url: Optional[str] = Field(default=None, description="Redis connection URL")
    redis_host: str = Field(default="localhost", description="Redis host")
    redis_port: int = Field(default=6379, description="Redis port")
    redis_db: int = Field(default=0, description="Redis database number")

    # Logging Settings
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(
        default="json", description="Log format: json or plain", pattern="^(json|plain)$"
    )

    # Tracing Settings
    tracing_enabled: bool = Field(default=False, description="Enable distributed tracing")
    tracing_sample_rate: float = Field(default=1.0, description="Tracing sample rate")

    # Model Settings
    model_cache_dir: str = Field(default="./models", description="Model cache directory")
    model_device: str = Field(default="cpu", description="Device for model inference")

    def get_redis_url(self) -> str:
        """Get Redis connection URL."""
        if self.redis_url:
            return self.redis_url
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get or create global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def load_settings() -> Settings:
    """Explicitly load and return settings."""
    return Settings()
