"""Database models for speaker profiles and embeddings."""

from datetime import datetime
from typing import Optional
from sqlalchemy import Column, String, Float, DateTime, Integer, JSON, LargeBinary
from sqlalchemy.orm import relationship
import json
import numpy as np
from voice_cloning.db import Base


class Speaker(Base):
    """Speaker profile model."""
    
    __tablename__ = "speakers"
    
    id = Column(String, primary_key=True, index=True)
    name = Column(String, index=True, nullable=False)
    language = Column(String, default="en")
    gender = Column(String, nullable=True)
    age = Column(Optional[Integer], nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    enrollments = relationship("SpeakerEnrollment", back_populates="speaker", cascade="all, delete-orphan")
    embeddings = relationship("SpeakerEmbedding", back_populates="speaker", cascade="all, delete-orphan")
    characteristics = relationship("VoiceCharacteristic", back_populates="speaker", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Speaker(id={self.id}, name={self.name})>"


class SpeakerEnrollment(Base):
    """Speaker enrollment record."""
    
    __tablename__ = "speaker_enrollments"
    
    id = Column(String, primary_key=True, index=True)
    speaker_id = Column(String, nullable=False, index=True)
    audio_path = Column(String, nullable=False)
    duration_seconds = Column(Float)
    quality_score = Column(Float)  # 0-1 score for audio quality
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    speaker = relationship("Speaker", back_populates="enrollments")
    
    def __repr__(self):
        return f"<SpeakerEnrollment(id={self.id}, speaker_id={self.speaker_id})>"


class SpeakerEmbedding(Base):
    """Speaker embedding model for storing ECAPA-TDNN embeddings."""
    
    __tablename__ = "speaker_embeddings"
    
    id = Column(String, primary_key=True, index=True)
    speaker_id = Column(String, nullable=False, index=True)
    embedding = Column(LargeBinary, nullable=False)  # Stored as binary data
    embedding_dim = Column(Integer, default=192)
    model_name = Column(String, default="speechbrain/spkrec-ecapa-tdnn")
    enrollment_id = Column(String, nullable=True)  # Reference to enrollment
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    speaker = relationship("Speaker", back_populates="embeddings")
    
    def set_embedding(self, embedding: np.ndarray):
        """Store embedding as binary."""
        self.embedding = embedding.astype(np.float32).tobytes()
        self.embedding_dim = len(embedding)
    
    def get_embedding(self) -> np.ndarray:
        """Retrieve embedding from binary."""
        embedding = np.frombuffer(self.embedding, dtype=np.float32)
        return embedding
    
    def __repr__(self):
        return f"<SpeakerEmbedding(id={self.id}, speaker_id={self.speaker_id})>"


class VoiceCharacteristic(Base):
    """Voice characteristics model."""
    
    __tablename__ = "voice_characteristics"
    
    id = Column(String, primary_key=True, index=True)
    speaker_id = Column(String, nullable=False, index=True)
    characteristics_json = Column(String, nullable=False)  # JSON string of characteristics
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    speaker = relationship("Speaker", back_populates="characteristics")
    
    def set_characteristics(self, characteristics: dict):
        """Store characteristics as JSON."""
        self.characteristics_json = json.dumps(characteristics)
    
    def get_characteristics(self) -> dict:
        """Retrieve characteristics from JSON."""
        return json.loads(self.characteristics_json)
    
    def __repr__(self):
        return f"<VoiceCharacteristic(id={self.id}, speaker_id={self.speaker_id})>"


class SpeakerPair(Base):
    """Speaker verification pair for testing similarity."""
    
    __tablename__ = "speaker_pairs"
    
    id = Column(String, primary_key=True, index=True)
    speaker1_id = Column(String, nullable=False, index=True)
    speaker2_id = Column(String, nullable=False, index=True)
    similarity_score = Column(Float)  # Cosine similarity
    is_same_speaker = Column(Integer, default=0)  # 1 if same, 0 if different
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<SpeakerPair(id={self.id}, sim={self.similarity_score:.4f})>"
