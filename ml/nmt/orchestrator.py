"""
NMT orchestrator for managing multiple translation models
"""

import logging
from typing import Optional, Dict, Any, List
from ..common import ModelRegistry, RedisModelCache, ModelType
from .nllb_model import NLLBNMT
from .marian_model import MarianNMT
from .base import TranslationResult
from .language_pairs import get_language_pair_priority, INDIAN_LANGUAGE_PAIRS

logger = logging.getLogger(__name__)


class NMTOrchestrator:
    """Orchestrator for NMT models"""
    
    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        cache: Optional[RedisModelCache] = None,
        default_model: str = "nllb-200-distilled"
    ):
        """
        Initialize NMT orchestrator
        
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
        """Get or create an NMT model instance"""
        if model_name in self._models:
            return self._models[model_name]
        
        config = self.registry.get(model_name)
        if config is None:
            raise ValueError(f"Model {model_name} not found in registry")
        
        if config.model_type != ModelType.NMT:
            raise ValueError(f"Model {model_name} is not an NMT model")
        
        if "nllb" in model_name.lower():
            model = NLLBNMT(
                model_name=config.model_path,
                cache=self.cache,
                config=config,
                device=config.device
            )
        elif "marian" in model_name.lower():
            model = MarianNMT(
                model_name=config.model_path,
                cache=self.cache,
                config=config,
                device=config.device
            )
        else:
            raise ValueError(f"Unknown NMT model type: {model_name}")
        
        model.load_model()
        self._models[model_name] = model
        return model
    
    def _select_best_model(self, source_lang: str, target_lang: str) -> str:
        """Select the best model for a language pair"""
        pair_key = f"{source_lang}-{target_lang}"
        
        if pair_key in INDIAN_LANGUAGE_PAIRS:
            priority = INDIAN_LANGUAGE_PAIRS[pair_key]["priority"]
            
            if priority == 1:
                marian_model = f"marian-{pair_key}"
                if self.registry.get(marian_model):
                    logger.info(f"Using specialized Marian model for {pair_key}")
                    return marian_model
        
        return self.default_model
    
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        model_name: Optional[str] = None,
        **kwargs
    ) -> TranslationResult:
        """
        Translate text from source to target language
        
        Args:
            text: Text to translate
            source_lang: Source language code
            target_lang: Target language code
            model_name: Model to use (auto-selected if None)
            **kwargs: Additional arguments for translation
        
        Returns:
            TranslationResult
        """
        if model_name is None:
            model_name = self._select_best_model(source_lang, target_lang)
        
        model = self._get_or_create_model(model_name)
        
        return model.translate(text, source_lang, target_lang, **kwargs)
    
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        model_name: Optional[str] = None,
        **kwargs
    ) -> List[TranslationResult]:
        """
        Translate a batch of texts
        
        Args:
            texts: List of texts to translate
            source_lang: Source language code
            target_lang: Target language code
            model_name: Model to use (auto-selected if None)
            **kwargs: Additional arguments for translation
        
        Returns:
            List of TranslationResult
        """
        if model_name is None:
            model_name = self._select_best_model(source_lang, target_lang)
        
        model = self._get_or_create_model(model_name)
        
        return model.translate_batch(texts, source_lang, target_lang, **kwargs)
    
    def get_supported_language_pairs(self) -> Dict[str, Any]:
        """Get supported language pairs with priorities"""
        return INDIAN_LANGUAGE_PAIRS.copy()
    
    def list_available_models(self) -> list:
        """List all available NMT models"""
        return self.registry.list_models(ModelType.NMT)
    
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
