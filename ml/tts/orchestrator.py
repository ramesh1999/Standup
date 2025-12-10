"""
TTS orchestrator for managing text-to-speech and speaker cloning
"""

import logging
from typing import Optional, List, Any
from ..common import RedisModelCache
from .cloning import SpeakerCloningPipeline
from .base import TTSResult, SpeakerEmbedding

logger = logging.getLogger(__name__)


class TTSOrchestrator:
    """Orchestrator for TTS and speaker cloning operations"""
    
    def __init__(
        self,
        cache: Optional[RedisModelCache] = None,
        device: str = "cpu"
    ):
        """
        Initialize TTS orchestrator
        
        Args:
            cache: Redis cache instance
            device: Device to run models on
        """
        self.cache = cache
        self.device = device
        self.pipeline = SpeakerCloningPipeline(
            cache=cache,
            device=device
        )
        self._initialized = False
    
    def initialize(self) -> None:
        """Initialize and load all models"""
        if not self._initialized:
            logger.info("Initializing TTS orchestrator...")
            self.pipeline.load_models()
            self._initialized = True
            logger.info("TTS orchestrator initialized")
    
    def enroll_speaker(
        self,
        audio_samples: List[Any],
        speaker_id: str,
        sample_rate: int = 16000
    ) -> SpeakerEmbedding:
        """
        Enroll a new speaker for voice cloning
        
        Args:
            audio_samples: List of audio samples from the target speaker
            speaker_id: Unique identifier for the speaker
            sample_rate: Audio sample rate
        
        Returns:
            SpeakerEmbedding
        """
        if not self._initialized:
            self.initialize()
        
        return self.pipeline.enroll_speaker(
            audio_samples,
            speaker_id,
            sample_rate
        )
    
    def synthesize(
        self,
        text: str,
        speaker_id: Optional[str] = None,
        **kwargs
    ) -> TTSResult:
        """
        Synthesize speech from text
        
        Args:
            text: Text to synthesize
            speaker_id: Optional speaker ID for voice cloning
            **kwargs: Additional synthesis parameters
        
        Returns:
            TTSResult with synthesized audio
        """
        if not self._initialized:
            self.initialize()
        
        return self.pipeline.synthesize(
            text,
            speaker_id=speaker_id,
            **kwargs
        )
    
    def clone_voice(
        self,
        reference_audio: Any,
        text_to_synthesize: str,
        speaker_id: Optional[str] = None,
        sample_rate: int = 16000,
        **kwargs
    ) -> TTSResult:
        """
        Clone a voice from reference audio and synthesize new text
        
        Args:
            reference_audio: Reference audio for voice cloning
            text_to_synthesize: Text to synthesize in the cloned voice
            speaker_id: Optional speaker ID for caching
            sample_rate: Audio sample rate
            **kwargs: Additional synthesis parameters
        
        Returns:
            TTSResult with cloned voice synthesis
        """
        if not self._initialized:
            self.initialize()
        
        return self.pipeline.clone_voice(
            reference_audio,
            text_to_synthesize,
            speaker_id,
            sample_rate,
            **kwargs
        )
    
    def batch_synthesize(
        self,
        texts: List[str],
        speaker_id: Optional[str] = None,
        **kwargs
    ) -> List[TTSResult]:
        """
        Synthesize multiple texts
        
        Args:
            texts: List of texts to synthesize
            speaker_id: Optional speaker ID for voice cloning
            **kwargs: Additional synthesis parameters
        
        Returns:
            List of TTSResult
        """
        if not self._initialized:
            self.initialize()
        
        return self.pipeline.batch_synthesize(
            texts,
            speaker_id=speaker_id,
            **kwargs
        )
    
    def get_speaker_embedding(self, speaker_id: str) -> Optional[SpeakerEmbedding]:
        """
        Retrieve a stored speaker embedding
        
        Args:
            speaker_id: Speaker identifier
        
        Returns:
            SpeakerEmbedding if found, None otherwise
        """
        return self.pipeline.speaker_encoder.get_speaker_embedding(speaker_id)
    
    def list_enrolled_speakers(self) -> List[str]:
        """
        List all enrolled speakers (if cache supports listing)
        
        Returns:
            List of speaker IDs
        """
        logger.warning("Listing enrolled speakers requires cache iteration support")
        return []
