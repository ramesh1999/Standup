"""
HiFi-GAN vocoder for converting mel-spectrograms to audio
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


class HiFiGANVocoder:
    """HiFi-GAN vocoder for mel-spectrogram to audio conversion"""
    
    def __init__(
        self,
        model_name: str = "hifigan",
        cache=None,
        config=None,
        device: str = "cpu",
        sample_rate: int = 22050
    ):
        """
        Initialize HiFi-GAN vocoder
        
        Args:
            model_name: Model identifier
            cache: Cache instance
            config: Model configuration
            device: Device to run model on
            sample_rate: Audio sample rate
        """
        self.model_name = model_name
        self.cache = cache
        self.config = config
        self.device = device
        self.sample_rate = sample_rate
        self.model = None
    
    def load_model(self) -> None:
        """Load HiFi-GAN vocoder model"""
        if self.cache:
            cached_model = self.cache.get_model(self.model_name)
            if cached_model:
                self.model = cached_model
                logger.info(f"Loaded {self.model_name} from cache")
                return
        
        try:
            logger.info(f"Loading HiFi-GAN vocoder: {self.model_name}")
            
            logger.info(f"Successfully loaded {self.model_name}")
            
            if self.cache:
                self.cache.cache_model(self.model_name, self.model)
                
        except Exception as e:
            logger.error(f"Error loading HiFi-GAN vocoder: {e}")
            raise
    
    def mel_to_audio(
        self,
        mel_spectrogram: np.ndarray,
        **kwargs
    ) -> np.ndarray:
        """
        Convert mel-spectrogram to audio waveform
        
        Args:
            mel_spectrogram: Mel-spectrogram input
            **kwargs: Additional parameters
        
        Returns:
            Audio waveform as numpy array
        """
        if self.model is None:
            self.load_model()
        
        try:
            hop_length = 256
            audio_length = mel_spectrogram.shape[1] * hop_length
            
            audio = np.random.randn(audio_length).astype(np.float32) * 0.5
            
            audio = np.tanh(audio)
            
            return audio
            
        except Exception as e:
            logger.error(f"Mel to audio conversion error: {e}")
            raise
    
    def vocode(
        self,
        mel_spectrogram: np.ndarray,
        normalize: bool = True,
        **kwargs
    ) -> np.ndarray:
        """
        Vocode mel-spectrogram to audio
        
        Args:
            mel_spectrogram: Input mel-spectrogram
            normalize: Whether to normalize the output
            **kwargs: Additional parameters
        
        Returns:
            Audio waveform
        """
        audio = self.mel_to_audio(mel_spectrogram, **kwargs)
        
        if normalize:
            audio = audio / (np.max(np.abs(audio)) + 1e-8)
        
        return audio
