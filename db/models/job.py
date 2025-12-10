"""Database models for the streaming service."""

from sqlalchemy import Column, String, Integer, DateTime, Text, Enum, JSON, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from sqlalchemy.dialects.postgresql import UUID
import enum
import uuid

Base = declarative_base()


class JobStatus(enum.Enum):
    """Job status enumeration."""
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class JobType(enum.Enum):
    """Job type enumeration."""
    ASR = "ASR"
    TRANSLATION = "TRANSLATION"
    TTS = "TTS"
    PIPELINE = "PIPELINE"


class SpeakerType(enum.Enum):
    """Speaker type enumeration."""
    UNKNOWN = "UNKNOWN"
    SPEAKER_1 = "SPEAKER_1"
    SPEAKER_2 = "SPEAKER_2"
    SPEAKER_3 = "SPEAKER_3"
    SPEAKER_4 = "SPEAKER_4"
    SPEAKER_5 = "SPEAKER_5"


class Job(Base):
    """Job model for batch processing."""
    
    __tablename__ = "jobs"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    job_type = Column(Enum(JobType), nullable=False)
    name = Column(String, nullable=False)
    status = Column(Enum(JobStatus), default=JobStatus.PENDING, nullable=False)
    
    # Metadata stored as JSON
    job_metadata = Column(JSON, default={})
    
    # File paths
    input_file_path = Column(String, nullable=True)
    result_path = Column(String, nullable=True)
    
    # Error handling
    error_message = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), nullable=False)
    
    # Relationships
    sessions = relationship("Session", back_populates="job", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Job(id='{self.id}', type='{self.job_type.value}', status='{self.status.value}')>"


class Session(Base):
    """Session model for streaming sessions."""
    
    __tablename__ = "sessions"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String, nullable=False, unique=True)  # External session ID
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    participant_id = Column(String, nullable=True)
    
    # Session details
    status = Column(String, default="active", nullable=False)
    session_metadata = Column(JSON, default={})
    
    # Timestamps
    started_at = Column(DateTime, server_default=func.now(), nullable=False)
    ended_at = Column(DateTime, nullable=True)
    
    # Relationships
    job = relationship("Job", back_populates="sessions")
    speakers = relationship("Speaker", back_populates="session", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Session(id='{self.id}', session_id='{self.session_id}', job_id='{self.job_id}')>"


class Speaker(Base):
    """Speaker model for speaker diarization."""
    
    __tablename__ = "speakers"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    speaker_id = Column(String, nullable=False)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    
    # Speaker details
    speaker_type = Column(Enum(SpeakerType), default=SpeakerType.UNKNOWN)
    name = Column(String, nullable=True)
    language = Column(String, nullable=True)
    attributes = Column(JSON, default={})
    
    # Timestamps
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    
    # Relationships
    session = relationship("Session", back_populates="speakers")
    
    def __repr__(self):
        return f"<Speaker(id='{self.id}', speaker_id='{self.speaker_id}', session_id='{self.session_id}')>"


class AudioFile(Base):
    """Audio file model for storing file metadata."""
    
    __tablename__ = "audio_files"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    
    # File details
    file_path = Column(String, nullable=False)
    file_format = Column(String, nullable=False)
    file_size = Column(Integer, nullable=True)
    
    # Audio properties
    sample_rate = Column(Integer, nullable=True)
    channels = Column(Integer, nullable=True)
    duration_ms = Column(Integer, nullable=True)
    language = Column(String, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<AudioFile(id='{self.id}', job_id='{self.job_id}', file_path='{self.file_path}')>"


class JobProcessingLog(Base):
    """Log model for job processing events."""
    
    __tablename__ = "job_processing_logs"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    
    # Log details
    level = Column(String, nullable=False)  # INFO, WARNING, ERROR
    message = Column(Text, nullable=False)
    details = Column(JSON, nullable=True)
    
    # Timestamps
    timestamp = Column(DateTime, server_default=func.now(), nullable=False)
    
    def __repr__(self):
        return f"<JobProcessingLog(id='{self.id}', job_id='{self.job_id}', level='{self.level}')>"