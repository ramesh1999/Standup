"""
Base NMT model interface
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class TranslationResult:
    """Translation result"""
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    score: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


class BaseNMT(ABC):
    """Base class for NMT models"""
    
    def __init__(self, model_name: str, cache=None, config=None):
        self.model_name = model_name
        self.cache = cache
        self.config = config
        self.model = None
        self.tokenizer = None
    
    @abstractmethod
    def load_model(self) -> None:
        """Load the NMT model"""
        pass
    
    @abstractmethod
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        **kwargs
    ) -> TranslationResult:
        """Translate text from source to target language"""
        pass
    
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        **kwargs
    ) -> List[TranslationResult]:
        """Translate a batch of texts"""
        return [
            self.translate(text, source_lang, target_lang, **kwargs)
            for text in texts
        ]
    
    def unload_model(self) -> None:
        """Unload model from memory"""
        self.model = None
        self.tokenizer = None
