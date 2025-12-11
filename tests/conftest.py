"""Pytest configuration and fixtures."""

import pytest
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from voice_cloning.db import Base, SessionLocal, engine
from voice_cloning.config import get_config, TestingConfig


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    """Setup test database."""
    # Create all tables
    Base.metadata.create_all(bind=engine)
    yield
    # Cleanup
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def db_session():
    """Get test database session."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection)
    
    yield session
    
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def test_audio_file():
    """Create a temporary test audio file."""
    # Generate synthetic audio (white noise)
    sr = 16000
    duration = 2  # 2 seconds
    samples = int(sr * duration)
    
    # Generate noise
    audio = np.random.randn(samples).astype(np.float32) * 0.1
    
    # Create temporary file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio, sr)
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    Path(temp_path).unlink(missing_ok=True)


@pytest.fixture
def test_audio_files(test_audio_file):
    """Create multiple test audio files."""
    files = [test_audio_file]
    
    # Create additional test files
    for i in range(4):
        sr = 16000
        duration = 2
        samples = int(sr * duration)
        
        # Generate different noise patterns
        audio = np.random.randn(samples).astype(np.float32) * 0.1
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, sr)
            files.append(f.name)
    
    yield files
    
    # Cleanup
    for f in files:
        Path(f).unlink(missing_ok=True)
