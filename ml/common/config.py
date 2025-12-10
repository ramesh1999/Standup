"""
Configuration-driven model registry and configuration classes
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum


class ModelType(Enum):
    ASR = "asr"
    NMT = "nmt"
    TTS = "tts"
    SPEAKER_ENCODER = "speaker_encoder"


@dataclass
class ModelConfig:
    """Configuration for ML models"""
    
    name: str
    model_type: ModelType
    model_path: str
    device: str = "cpu"
    batch_size: int = 1
    cache_enabled: bool = True
    extra_params: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "model_type": self.model_type.value,
            "model_path": self.model_path,
            "device": self.device,
            "batch_size": self.batch_size,
            "cache_enabled": self.cache_enabled,
            "extra_params": self.extra_params,
        }


class ModelRegistry:
    """Configuration-driven model registry"""
    
    def __init__(self):
        self._models: Dict[str, ModelConfig] = {}
        self._default_configs = self._initialize_defaults()
    
    def _initialize_defaults(self) -> Dict[str, ModelConfig]:
        """Initialize default model configurations"""
        return {
            # ASR Models
            "whisper-base": ModelConfig(
                name="whisper-base",
                model_type=ModelType.ASR,
                model_path="openai/whisper-base",
                extra_params={
                    "language": "auto",
                    "chunk_length_s": 30,
                    "stride_length_s": 5,
                    "return_timestamps": True,
                }
            ),
            "whisper-large": ModelConfig(
                name="whisper-large",
                model_type=ModelType.ASR,
                model_path="openai/whisper-large-v3",
                extra_params={
                    "language": "auto",
                    "chunk_length_s": 30,
                    "stride_length_s": 5,
                    "return_timestamps": True,
                }
            ),
            "wav2vec2-large": ModelConfig(
                name="wav2vec2-large",
                model_type=ModelType.ASR,
                model_path="facebook/wav2vec2-large-960h-lv60-self",
                extra_params={
                    "chunk_length_s": 20,
                    "stride_length_s": 5,
                }
            ),
            # NMT Models
            "nllb-200-distilled": ModelConfig(
                name="nllb-200-distilled",
                model_type=ModelType.NMT,
                model_path="facebook/nllb-200-distilled-600M",
                extra_params={
                    "max_length": 512,
                    "num_beams": 5,
                }
            ),
            "nllb-200-1.3B": ModelConfig(
                name="nllb-200-1.3B",
                model_type=ModelType.NMT,
                model_path="facebook/nllb-200-1.3B",
                extra_params={
                    "max_length": 512,
                    "num_beams": 5,
                }
            ),
            "marian-en-hi": ModelConfig(
                name="marian-en-hi",
                model_type=ModelType.NMT,
                model_path="Helsinki-NLP/opus-mt-en-hi",
                extra_params={
                    "max_length": 512,
                }
            ),
            "marian-hi-en": ModelConfig(
                name="marian-hi-en",
                model_type=ModelType.NMT,
                model_path="Helsinki-NLP/opus-mt-hi-en",
                extra_params={
                    "max_length": 512,
                }
            ),
            # TTS Components
            "speaker-encoder": ModelConfig(
                name="speaker-encoder",
                model_type=ModelType.SPEAKER_ENCODER,
                model_path="speechbrain/spkrec-xvect-voxceleb",
                extra_params={
                    "embedding_dim": 512,
                }
            ),
        }
    
    def register(self, config: ModelConfig) -> None:
        """Register a model configuration"""
        self._models[config.name] = config
    
    def get(self, name: str) -> Optional[ModelConfig]:
        """Get a model configuration by name"""
        if name in self._models:
            return self._models[name]
        return self._default_configs.get(name)
    
    def list_models(self, model_type: Optional[ModelType] = None) -> List[str]:
        """List all registered models, optionally filtered by type"""
        all_models = {**self._default_configs, **self._models}
        if model_type is None:
            return list(all_models.keys())
        return [
            name for name, config in all_models.items()
            if config.model_type == model_type
        ]
    
    def update(self, name: str, **kwargs) -> None:
        """Update configuration for an existing model"""
        config = self.get(name)
        if config is None:
            raise ValueError(f"Model {name} not found in registry")
        
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        self._models[name] = config


# Global model registry instance
model_registry = ModelRegistry()
