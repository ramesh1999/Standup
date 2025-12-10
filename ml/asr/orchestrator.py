"""
ASR orchestrator for managing multiple ASR models
"""

import logging
from typing import Optional, Dict, Any
from ..common import ModelRegistry, RedisModelCache, ModelType
from .whisper_model import WhisperASR
from .wav2vec2_model import Wav2Vec2ASR
from .base import ASRResult

logger = logging.getLogger(__name__)


class ASROrchestrator:
    """Orchestrator for ASR models"""
    
    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        cache: Optional[RedisModelCache] = None,
        default_model: str = "whisper-base"
    ):
        """
        Initialize ASR orchestrator
        
        Args:
            registry: Model registry instance
            cache: Redis cache instance
            default_model: Default model to use
        """
        from ..common.config import model_registry as default_registry
        
        self.registry = registry or default_registry
        self.cache = cache
        self.default_model = default_model
        self._models: Dict[str, Any] = {}
    
    def _get_or_create_model(self, model_name: str) -> Any:
        """Get or create an ASR model instance"""
        if model_name in self._models:
            return self._models[model_name]
        
        config = self.registry.get(model_name)
        if config is None:
            raise ValueError(f"Model {model_name} not found in registry")
        
        if config.model_type != ModelType.ASR:
            raise ValueError(f"Model {model_name} is not an ASR model")
        
        if "whisper" in model_name.lower():
            model = WhisperASR(
                model_name=config.model_path,
                cache=self.cache,
                config=config,
                device=config.device
            )
        elif "wav2vec2" in model_name.lower():
            model = Wav2Vec2ASR(
                model_name=config.model_path,
                cache=self.cache,
                config=config,
                device=config.device
            )
        else:
            raise ValueError(f"Unknown ASR model type: {model_name}")
        
        model.load_model()
        self._models[model_name] = model
        return model
    
    def transcribe(
        self,
        audio_input: Any,
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs
    ) -> ASRResult:
        """
        Transcribe audio using specified or default model
        
        Args:
            audio_input: Audio input (array, tensor, or file path)
            model_name: Model to use (defaults to default_model)
            language: Language code (None for auto-detection)
            **kwargs: Additional arguments for transcription
        
        Returns:
            ASRResult with transcription
        """
        model_name = model_name or self.default_model
        model = self._get_or_create_model(model_name)
        
        return model.transcribe(audio_input, language=language, **kwargs)
    
    def transcribe_streaming(
        self,
        audio_stream,
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs
    ):
        """
        Transcribe audio stream with chunked decoding
        
        Args:
            audio_stream: Iterator of audio chunks
            model_name: Model to use (defaults to default_model)
            language: Language code (None for auto-detection)
            **kwargs: Additional arguments for transcription
        
        Yields:
            ASRResult for each processed chunk
        """
        model_name = model_name or self.default_model
        model = self._get_or_create_model(model_name)
        
        return model.transcribe_streaming(audio_stream, language=language, **kwargs)
    
    def detect_language(
        self,
        audio_input: Any,
        model_name: Optional[str] = None
    ) -> str:
        """
        Detect language from audio input
        
        Args:
            audio_input: Audio input
            model_name: Model to use (must support language detection)
        
        Returns:
            Detected language code
        """
        model_name = model_name or self.default_model
        model = self._get_or_create_model(model_name)
        
        return model.detect_language(audio_input)
    
    def list_available_models(self) -> list:
        """List all available ASR models"""
        return self.registry.list_models(ModelType.ASR)
    
    def unload_model(self, model_name: str) -> None:
        """Unload a model from memory"""
        if model_name in self._models:
            self._models[model_name].unload_model()
            del self._models[model_name]
            logger.info(f"Unloaded model: {model_name}")
    
    def unload_all_models(self) -> None:
        """Unload all models from memory"""
        for model_name in list(self._models.keys()):
            self.unload_model(model_name)
