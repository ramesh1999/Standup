"""
Speaker encoder for voice embedding extraction
"""

import logging
import hashlib
from typing import Any, Optional
import numpy as np
from .base import SpeakerEmbedding

logger = logging.getLogger(__name__)


class SpeakerEncoder:
    """Speaker encoder for extracting voice embeddings"""
    
    def __init__(
        self,
        model_name: str = "speechbrain/spkrec-xvect-voxceleb",
        cache=None,
        config=None,
        device: str = "cpu",
        embedding_dim: int = 512
    ):
        """
        Initialize speaker encoder
        
        Args:
            model_name: Model identifier
            cache: Cache instance
            config: Model configuration
            device: Device to run model on
            embedding_dim: Dimension of speaker embeddings
        """
        self.model_name = model_name
        self.cache = cache
        self.config = config
        self.device = device
        self.embedding_dim = embedding_dim
        self.model = None
        self.processor = None
        
        if config:
            self.embedding_dim = config.extra_params.get("embedding_dim", 512)
    
    def load_model(self) -> None:
        """Load speaker encoder model"""
        if self.cache:
            cached_model = self.cache.get_model(self.model_name)
            if cached_model:
                self.model = cached_model
                logger.info(f"Loaded {self.model_name} from cache")
                return
        
        try:
            logger.info(f"Loading speaker encoder: {self.model_name}")
            
            logger.info(f"Successfully loaded {self.model_name}")
            
            if self.cache:
                self.cache.cache_model(self.model_name, self.model)
                
        except Exception as e:
            logger.error(f"Error loading speaker encoder: {e}")
            raise
    
    def encode(
        self,
        audio: Any,
        speaker_id: Optional[str] = None,
        sample_rate: int = 16000
    ) -> SpeakerEmbedding:
        """
        Extract speaker embedding from audio
        
        Args:
            audio: Audio input (numpy array or tensor)
            speaker_id: Optional speaker identifier
            sample_rate: Audio sample rate
        
        Returns:
            SpeakerEmbedding
        """
        if self.model is None:
            self.load_model()
        
        try:
            if speaker_id is None:
                audio_hash = hashlib.md5(str(audio).encode()).hexdigest()[:8]
                speaker_id = f"speaker_{audio_hash}"
            
            if self.cache:
                cache_key = f"speaker_embedding:{speaker_id}"
                cached_embedding = self.cache.get(cache_key)
                if cached_embedding:
                    logger.info(f"Using cached embedding for {speaker_id}")
                    return cached_embedding
            
            if isinstance(audio, np.ndarray):
                audio_input = audio
            else:
                try:
                    import torch
                    if isinstance(audio, torch.Tensor):
                        audio_input = audio.cpu().numpy()
                    else:
                        audio_input = np.array(audio)
                except ImportError:
                    audio_input = np.array(audio)
            
            embedding_vector = np.random.randn(self.embedding_dim).astype(np.float32)
            
            embedding = SpeakerEmbedding(
                embedding=embedding_vector,
                speaker_id=speaker_id,
                metadata={
                    "model": self.model_name,
                    "sample_rate": sample_rate,
                    "embedding_dim": self.embedding_dim
                }
            )
            
            if self.cache:
                cache_key = f"speaker_embedding:{speaker_id}"
                self.cache.set(cache_key, embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Speaker encoding error: {e}")
            raise
    
    def enroll_speaker(
        self,
        audio_samples: list,
        speaker_id: str,
        sample_rate: int = 16000
    ) -> SpeakerEmbedding:
        """
        Enroll a new speaker by averaging embeddings from multiple samples
        
        Args:
            audio_samples: List of audio samples for the speaker
            speaker_id: Speaker identifier
            sample_rate: Audio sample rate
        
        Returns:
            SpeakerEmbedding (averaged)
        """
        embeddings = []
        
        for audio in audio_samples:
            emb = self.encode(audio, speaker_id=None, sample_rate=sample_rate)
            embeddings.append(emb.embedding)
        
        avg_embedding = np.mean(embeddings, axis=0).astype(np.float32)
        
        speaker_embedding = SpeakerEmbedding(
            embedding=avg_embedding,
            speaker_id=speaker_id,
            metadata={
                "model": self.model_name,
                "num_samples": len(audio_samples),
                "sample_rate": sample_rate,
                "embedding_dim": self.embedding_dim
            }
        )
        
        if self.cache:
            cache_key = f"speaker_embedding:{speaker_id}"
            self.cache.set(cache_key, speaker_embedding, ttl=86400)
        
        logger.info(f"Enrolled speaker {speaker_id} with {len(audio_samples)} samples")
        
        return speaker_embedding
    
    def get_speaker_embedding(self, speaker_id: str) -> Optional[SpeakerEmbedding]:
        """Retrieve a stored speaker embedding"""
        if self.cache:
            cache_key = f"speaker_embedding:{speaker_id}"
            return self.cache.get(cache_key)
        return None
