"""Configuration management for voice cloning system."""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Base configuration."""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    MODELS_DIR = PROJECT_ROOT / "models"
    LOGS_DIR = PROJECT_ROOT / "logs"
    
    # Database
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./voice_cloning.db")
    
    # Device
    DEVICE = os.getenv("DEVICE", "cpu")
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # ECAPA-TDNN settings
    ECAPA_TDNN_SAMPLE_RATE = 16000
    ECAPA_TDNN_NUM_LAYERS = 6
    ECAPA_TDNN_EMBEDDING_DIM = 192
    ECAPA_TDNN_CHANNELS = [1024, 1024, 1024, 1024, 1024, 2048]
    
    # Speaker detection settings
    MIN_SPEECH_DURATION = 0.5  # seconds
    MIN_SILENCE_DURATION = 0.3  # seconds
    ENERGY_THRESHOLD = -40  # dB
    
    # Voice analysis settings
    PITCH_FMIN = 50  # Hz
    PITCH_FMAX = 500  # Hz
    
    # Speaker verification settings
    SPEAKER_VERIFICATION_THRESHOLD = 0.6


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True
    TESTING = False


class TestingConfig(Config):
    """Testing configuration."""
    DEBUG = True
    TESTING = True
    DATABASE_URL = "sqlite:///:memory:"


class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False
    TESTING = False


def get_config(env: Optional[str] = None) -> Config:
    """Get configuration based on environment."""
    env = env or os.getenv("ENVIRONMENT", "development")
    
    configs = {
        "development": DevelopmentConfig,
        "testing": TestingConfig,
        "production": ProductionConfig,
    }
    
    return configs.get(env, DevelopmentConfig)()
