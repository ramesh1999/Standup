"""Working synchronous database setup for development."""

import logging
from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text, Enum, JSON, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import func
import enum
import uuid
import os
from datetime import datetime

logger = logging.getLogger(__name__)

Base = declarative_base()


class JobStatus(enum.Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class JobType(enum.Enum):
    ASR = "ASR"
    TRANSLATION = "TRANSLATION"
    TTS = "TTS"
    PIPELINE = "PIPELINE"


class SpeakerType(enum.Enum):
    UNKNOWN = "UNKNOWN"
    SPEAKER_1 = "SPEAKER_1"
    SPEAKER_2 = "SPEAKER_2"
    SPEAKER_3 = "SPEAKER_3"
    SPEAKER_4 = "SPEAKER_4"
    SPEAKER_5 = "SPEAKER_5"


class Job(Base):
    __tablename__ = "jobs"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    job_type = Column(Enum(JobType), nullable=False)
    name = Column(String, nullable=False)
    status = Column(Enum(JobStatus), default=JobStatus.PENDING, nullable=False)
    job_metadata = Column(JSON, default={})
    input_file_path = Column(String, nullable=True)
    result_path = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), nullable=False)
    
    # Relationships
    sessions = None  # We'll add these later if needed
    
    def __repr__(self):
        return f"<Job(id='{self.id}', type='{self.job_type.value}', status='{self.status.value}')>"


class Session(Base):
    __tablename__ = "sessions"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String, nullable=False, unique=True)
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    participant_id = Column(String, nullable=True)
    status = Column(String, default="active", nullable=False)
    session_metadata = Column(JSON, default={})
    started_at = Column(DateTime, server_default=func.now(), nullable=False)
    ended_at = Column(DateTime, nullable=True)
    
    def __repr__(self):
        return f"<Session(id='{self.id}', session_id='{self.session_id}', job_id='{self.job_id}')>"


class Speaker(Base):
    __tablename__ = "speakers"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    speaker_id = Column(String, nullable=False)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    speaker_type = Column(Enum(SpeakerType), default=SpeakerType.UNKNOWN)
    name = Column(String, nullable=True)
    language = Column(String, nullable=True)
    attributes = Column(JSON, default={})
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<Speaker(id='{self.id}', speaker_id='{self.speaker_id}', session_id='{self.session_id}')>"


class AudioFile(Base):
    __tablename__ = "audio_files"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    file_path = Column(String, nullable=False)
    file_format = Column(String, nullable=False)
    file_size = Column(Integer, nullable=True)
    sample_rate = Column(Integer, nullable=True)
    channels = Column(Integer, nullable=True)
    duration_ms = Column(Integer, nullable=True)
    language = Column(String, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<AudioFile(id='{self.id}', job_id='{self.job_id}', file_path='{self.file_path}')>"


class JobProcessingLog(Base):
    __tablename__ = "job_processing_logs"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    level = Column(String, nullable=False)
    message = Column(Text, nullable=False)
    details = Column(JSON, nullable=True)
    timestamp = Column(DateTime, server_default=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<JobProcessingLog(id='{self.id}', job_id='{self.job_id}', level='{self.level}')>"


# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./streaming_service.db")

# Create engine with proper configuration for SQLite
if "sqlite" in DATABASE_URL:
    engine = create_engine(
        DATABASE_URL,
        echo=False,
        future=True,
        pool_pre_ping=True
    )
else:
    # PostgreSQL configuration
    engine = create_engine(
        DATABASE_URL,
        echo=False,
        future=True,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        pool_recycle=3600
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables():
    """Create all database tables."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created successfully")


def drop_tables():
    """Drop all database tables."""
    Base.metadata.drop_all(bind=engine)
    logger.info("Database tables dropped successfully")


def test_connection():
    """Test database connection."""
    from sqlalchemy import text
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        logger.info("Database connection test successful")
        return True
    except Exception as e:
        logger.error(f"Database connection test failed: {e}")
        return False
    finally:
        db.close()


if __name__ == "__main__":
    # Create tables when run directly
    create_tables()
    test_connection()