"""
Base TTS interfaces
"""

from abc import ABC, abstractmethod
from typing import Any, Optional, Dict
from dataclasses import dataclass
import numpy as np


@dataclass
class TTSResult:
    """TTS synthesis result"""
    audio: np.ndarray
    sample_rate: int
    text: str
    speaker_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class SpeakerEmbedding:
    """Speaker embedding representation"""
    embedding: np.ndarray
    speaker_id: str
    metadata: Optional[Dict[str, Any]] = None


class BaseTTS(ABC):
    """Base class for TTS models"""
    
    def __init__(self, model_name: str, cache=None, config=None):
        self.model_name = model_name
        self.cache = cache
        self.config = config
        self.model = None
    
    @abstractmethod
    def load_model(self) -> None:
        """Load the TTS model"""
        pass
    
    @abstractmethod
    def synthesize(self, text: str, **kwargs) -> TTSResult:
        """Synthesize speech from text"""
        pass
    
    def unload_model(self) -> None:
        """Unload model from memory"""
        self.model = None
