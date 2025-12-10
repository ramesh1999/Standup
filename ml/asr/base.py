"""
Base ASR model interface
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class ASRResult:
    """ASR inference result"""
    text: str
    language: Optional[str] = None
    confidence: Optional[float] = None
    timestamps: Optional[List[Dict[str, Any]]] = None
    chunks: Optional[List[Dict[str, Any]]] = None


class BaseASR(ABC):
    """Base class for ASR models"""
    
    def __init__(self, model_name: str, cache=None, config=None):
        self.model_name = model_name
        self.cache = cache
        self.config = config
        self.model = None
        self.processor = None
    
    @abstractmethod
    def load_model(self) -> None:
        """Load the ASR model"""
        pass
    
    @abstractmethod
    def transcribe(self, audio_input: Any, **kwargs) -> ASRResult:
        """Transcribe audio to text"""
        pass
    
    @abstractmethod
    def transcribe_streaming(self, audio_stream, **kwargs):
        """Transcribe audio stream with chunked decoding"""
        pass
    
    def detect_language(self, audio_input: Any) -> str:
        """Detect the language of the audio input"""
        raise NotImplementedError("Language detection not implemented for this model")
    
    def unload_model(self) -> None:
        """Unload model from memory"""
        self.model = None
        self.processor = None
