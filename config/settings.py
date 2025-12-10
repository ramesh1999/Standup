"""Configuration settings for the streaming service."""

import os
from typing import Optional
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Server Configuration
    GRPC_PORT: int = Field(default=50051, description="gRPC server port")
    HTTP_PORT: int = Field(default=8000, description="HTTP API server port")
    HOST: str = Field(default="0.0.0.0", description="Server host")
    
    # Database Configuration
    DATABASE_URL: Optional[str] = Field(
        default=None, 
        description="Database connection URL"
    )
    
    # Redis Configuration
    REDIS_URL: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL"
    )
    
    # Logging Configuration
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging level"
    )
    
    # Processing Configuration
    MAX_WORKERS: int = Field(
        default=4,
        description="Maximum number of worker processes"
    )
    
    # Audio Configuration
    AUDIO_SAMPLE_RATE: int = Field(
        default=16000,
        description="Default audio sample rate"
    )
    AUDIO_CHUNK_SIZE: int = Field(
        default=1024,
        description="Audio chunk size for streaming"
    )
    
    # Job Configuration
    JOB_TIMEOUT_SECONDS: int = Field(
        default=3600,
        description="Job timeout in seconds"
    )
    MAX_CONCURRENT_JOBS: int = Field(
        default=10,
        description="Maximum concurrent jobs"
    )
    
    # Model Configuration
    ASR_MODEL_PATH: Optional[str] = Field(
        default=None,
        description="Path to ASR model"
    )
    TRANSLATION_MODEL_PATH: Optional[str] = Field(
        default=None,
        description="Path to translation model"
    )
    TTS_MODEL_PATH: Optional[str] = Field(
        default=None,
        description="Path to TTS model"
    )
    
    # File Storage Configuration
    UPLOAD_DIR: str = Field(
        default="./uploads",
        description="Directory for uploaded files"
    )
    RESULTS_DIR: str = Field(
        default="./results",
        description="Directory for result files"
    )
    
    # Security Configuration
    API_KEY: Optional[str] = Field(
        default=None,
        description="API key for authentication"
    )
    ALLOWED_HOSTS: list = Field(
        default=["*"],
        description="Allowed hosts for CORS"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()


def get_database_url() -> str:
    """Get database URL with fallback to SQLite for development."""
    if settings.DATABASE_URL:
        return settings.DATABASE_URL
    
    # Default to SQLite for development
    return "sqlite+aiosqlite:///./streaming_service.db"


def create_directories():
    """Create necessary directories if they don't exist."""
    import os
    
    directories = [
        settings.UPLOAD_DIR,
        settings.RESULTS_DIR,
        "./logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")