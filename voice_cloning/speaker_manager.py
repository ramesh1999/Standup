"""Speaker profile management and enrollment."""

import logging
import uuid
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import numpy as np
from sqlalchemy.orm import Session
from voice_cloning.speaker_encoder import SpeakerEncoder
from voice_cloning.voice_analyzer import VoiceAnalyzer
from voice_cloning.models import (
    Speaker, 
    SpeakerEnrollment, 
    SpeakerEmbedding, 
    VoiceCharacteristic,
    SpeakerPair,
)
from voice_cloning.db import SessionLocal, init_db

logger = logging.getLogger(__name__)


class SpeakerManager:
    """Manage speaker profiles, enrollments, and embeddings."""
    
    def __init__(self, db_session: Optional[Session] = None):
        """
        Initialize speaker manager.
        
        Args:
            db_session: SQLAlchemy session (creates new one if not provided)
        """
        self.db = db_session or SessionLocal()
        self.encoder = SpeakerEncoder()
        self.analyzer = VoiceAnalyzer()
    
    def create_speaker(
        self,
        name: str,
        language: str = "en",
        gender: Optional[str] = None,
        age: Optional[int] = None,
    ) -> Speaker:
        """
        Create a new speaker profile.
        
        Args:
            name: Speaker name
            language: Primary language (default: English)
            gender: Speaker gender (optional)
            age: Speaker age (optional)
            
        Returns:
            Created speaker object
        """
        try:
            speaker_id = str(uuid.uuid4())
            speaker = Speaker(
                id=speaker_id,
                name=name,
                language=language,
                gender=gender,
                age=age,
            )
            
            self.db.add(speaker)
            self.db.commit()
            self.db.refresh(speaker)
            
            logger.info(f"Created speaker: {speaker.name} ({speaker.id})")
            return speaker
            
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to create speaker: {e}")
            raise
    
    def enroll_speaker(
        self,
        speaker_id: str,
        audio_path: str,
        analyze_characteristics: bool = True,
    ) -> SpeakerEnrollment:
        """
        Enroll a speaker with audio sample.
        
        Args:
            speaker_id: Speaker ID
            audio_path: Path to audio file
            analyze_characteristics: Whether to analyze voice characteristics
            
        Returns:
            SpeakerEnrollment object
        """
        try:
            # Verify speaker exists
            speaker = self.db.query(Speaker).filter(Speaker.id == speaker_id).first()
            if not speaker:
                raise ValueError(f"Speaker {speaker_id} not found")
            
            # Extract embedding
            embedding = self.encoder.extract_embedding(audio_path)
            
            # Get audio duration
            import librosa
            y, sr = librosa.load(audio_path, sr=16000)
            duration = librosa.get_duration(y=y, sr=sr)
            
            # Create enrollment record
            enrollment_id = str(uuid.uuid4())
            enrollment = SpeakerEnrollment(
                id=enrollment_id,
                speaker_id=speaker_id,
                audio_path=str(audio_path),
                duration_seconds=duration,
                quality_score=0.9,  # Default quality score
            )
            
            self.db.add(enrollment)
            self.db.flush()
            
            # Store embedding
            embedding_id = str(uuid.uuid4())
            embedding_record = SpeakerEmbedding(
                id=embedding_id,
                speaker_id=speaker_id,
                enrollment_id=enrollment_id,
            )
            embedding_record.set_embedding(embedding)
            self.db.add(embedding_record)
            
            # Analyze voice characteristics if requested
            if analyze_characteristics:
                characteristics = self.analyzer.analyze_all_characteristics(
                    audio_path, sr=16000
                )
                
                char_id = str(uuid.uuid4())
                char_record = VoiceCharacteristic(
                    id=char_id,
                    speaker_id=speaker_id,
                )
                char_record.set_characteristics(characteristics)
                self.db.add(char_record)
            
            self.db.commit()
            self.db.refresh(enrollment)
            
            logger.info(
                f"Enrolled speaker {speaker.name} with audio: {audio_path}"
            )
            return enrollment
            
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to enroll speaker: {e}")
            raise
    
    def get_speaker(self, speaker_id: str) -> Optional[Speaker]:
        """Get speaker by ID."""
        return self.db.query(Speaker).filter(Speaker.id == speaker_id).first()
    
    def get_speaker_by_name(self, name: str) -> Optional[Speaker]:
        """Get speaker by name."""
        return self.db.query(Speaker).filter(Speaker.name == name).first()
    
    def get_all_speakers(self) -> List[Speaker]:
        """Get all speakers."""
        return self.db.query(Speaker).all()
    
    def get_speaker_embeddings(self, speaker_id: str) -> List[np.ndarray]:
        """Get all embeddings for a speaker."""
        embeddings_records = self.db.query(SpeakerEmbedding).filter(
            SpeakerEmbedding.speaker_id == speaker_id
        ).all()
        
        return [record.get_embedding() for record in embeddings_records]
    
    def get_speaker_mean_embedding(self, speaker_id: str) -> np.ndarray:
        """Get mean embedding for a speaker (speaker profile)."""
        embeddings = self.get_speaker_embeddings(speaker_id)
        
        if not embeddings:
            raise ValueError(f"No embeddings found for speaker {speaker_id}")
        
        mean_embedding = np.mean(embeddings, axis=0)
        return mean_embedding / np.linalg.norm(mean_embedding)  # Normalize
    
    def get_speaker_characteristics(self, speaker_id: str) -> Dict:
        """Get voice characteristics for a speaker."""
        char_record = self.db.query(VoiceCharacteristic).filter(
            VoiceCharacteristic.speaker_id == speaker_id
        ).first()
        
        if not char_record:
            return {}
        
        return char_record.get_characteristics()
    
    def verify_speaker_pair(
        self,
        speaker1_id: str,
        speaker2_id: str,
        threshold: float = 0.6,
    ) -> Tuple[bool, float]:
        """
        Verify if two speakers are the same.
        
        Args:
            speaker1_id: First speaker ID
            speaker2_id: Second speaker ID
            threshold: Similarity threshold
            
        Returns:
            Tuple of (is_same_speaker, similarity_score)
        """
        try:
            embedding1 = self.get_speaker_mean_embedding(speaker1_id)
            embedding2 = self.get_speaker_mean_embedding(speaker2_id)
            
            similarity = self.encoder.compute_similarity(embedding1, embedding2)
            is_same_speaker = similarity >= threshold
            
            # Store comparison
            pair_id = str(uuid.uuid4())
            pair = SpeakerPair(
                id=pair_id,
                speaker1_id=speaker1_id,
                speaker2_id=speaker2_id,
                similarity_score=similarity,
                is_same_speaker=1 if is_same_speaker else 0,
            )
            self.db.add(pair)
            self.db.commit()
            
            logger.info(
                f"Speaker verification: {is_same_speaker}, "
                f"similarity: {similarity:.4f}"
            )
            
            return is_same_speaker, similarity
            
        except Exception as e:
            logger.error(f"Failed to verify speaker pair: {e}")
            raise
    
    def delete_speaker(self, speaker_id: str) -> bool:
        """Delete a speaker and all related data."""
        try:
            speaker = self.db.query(Speaker).filter(Speaker.id == speaker_id).first()
            if speaker:
                self.db.delete(speaker)
                self.db.commit()
                logger.info(f"Deleted speaker: {speaker_id}")
                return True
            return False
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to delete speaker: {e}")
            raise
    
    def close(self):
        """Close database session."""
        self.db.close()
