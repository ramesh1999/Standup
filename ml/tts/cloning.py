"""
Speaker cloning pipeline combining encoder, Glow-TTS, and HiFi-GAN
"""

import logging
from typing import Optional, Any, List
import numpy as np
from .base import TTSResult, SpeakerEmbedding
from .speaker_encoder import SpeakerEncoder
from .glow_tts import GlowTTSModel
from .vocoder import HiFiGANVocoder

logger = logging.getLogger(__name__)


class SpeakerCloningPipeline:
    """End-to-end speaker cloning pipeline"""
    
    def __init__(
        self,
        speaker_encoder: Optional[SpeakerEncoder] = None,
        glow_tts: Optional[GlowTTSModel] = None,
        vocoder: Optional[HiFiGANVocoder] = None,
        cache=None,
        device: str = "cpu"
    ):
        """
        Initialize speaker cloning pipeline
        
        Args:
            speaker_encoder: Speaker encoder instance
            glow_tts: Glow-TTS model instance
            vocoder: HiFi-GAN vocoder instance
            cache: Cache instance
            device: Device to run models on
        """
        self.cache = cache
        self.device = device
        
        self.speaker_encoder = speaker_encoder or SpeakerEncoder(
            cache=cache,
            device=device
        )
        
        self.glow_tts = glow_tts or GlowTTSModel(
            cache=cache,
            device=device
        )
        
        self.vocoder = vocoder or HiFiGANVocoder(
            cache=cache,
            device=device
        )
    
    def load_models(self) -> None:
        """Load all models in the pipeline"""
        logger.info("Loading speaker cloning pipeline models...")
        self.speaker_encoder.load_model()
        self.glow_tts.load_model()
        self.vocoder.load_model()
        logger.info("All models loaded successfully")
    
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
        logger.info(f"Enrolling speaker: {speaker_id}")
        
        embedding = self.speaker_encoder.enroll_speaker(
            audio_samples,
            speaker_id,
            sample_rate
        )
        
        logger.info(f"Speaker {speaker_id} enrolled successfully")
        return embedding
    
    def synthesize(
        self,
        text: str,
        speaker_id: Optional[str] = None,
        speaker_embedding: Optional[SpeakerEmbedding] = None,
        **kwargs
    ) -> TTSResult:
        """
        Synthesize speech with optional speaker cloning
        
        Args:
            text: Text to synthesize
            speaker_id: Speaker ID (if enrolled)
            speaker_embedding: Direct speaker embedding (alternative to speaker_id)
            **kwargs: Additional synthesis parameters
        
        Returns:
            TTSResult with synthesized audio
        """
        if speaker_embedding is None and speaker_id is not None:
            speaker_embedding = self.speaker_encoder.get_speaker_embedding(speaker_id)
            if speaker_embedding is None:
                logger.warning(f"Speaker {speaker_id} not found, using default voice")
        
        logger.info(f"Synthesizing: '{text[:50]}...'")
        
        mel_spectrogram = self.glow_tts.synthesize(
            text,
            speaker_embedding=speaker_embedding.embedding if speaker_embedding else None,
            **kwargs
        )
        
        audio = self.vocoder.vocode(mel_spectrogram)
        
        result = TTSResult(
            audio=audio,
            sample_rate=self.vocoder.sample_rate,
            text=text,
            speaker_id=speaker_id or (speaker_embedding.speaker_id if speaker_embedding else None),
            metadata={
                "mel_shape": mel_spectrogram.shape,
                "has_speaker_embedding": speaker_embedding is not None
            }
        )
        
        return result
    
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
        logger.info("Extracting speaker embedding from reference audio...")
        
        speaker_embedding = self.speaker_encoder.encode(
            reference_audio,
            speaker_id=speaker_id,
            sample_rate=sample_rate
        )
        
        result = self.synthesize(
            text_to_synthesize,
            speaker_embedding=speaker_embedding,
            **kwargs
        )
        
        return result
    
    def batch_synthesize(
        self,
        texts: List[str],
        speaker_id: Optional[str] = None,
        speaker_embedding: Optional[SpeakerEmbedding] = None,
        **kwargs
    ) -> List[TTSResult]:
        """
        Synthesize multiple texts with the same speaker
        
        Args:
            texts: List of texts to synthesize
            speaker_id: Speaker ID (if enrolled)
            speaker_embedding: Direct speaker embedding
            **kwargs: Additional synthesis parameters
        
        Returns:
            List of TTSResult
        """
        results = []
        
        for text in texts:
            result = self.synthesize(
                text,
                speaker_id=speaker_id,
                speaker_embedding=speaker_embedding,
                **kwargs
            )
            results.append(result)
        
        return results
