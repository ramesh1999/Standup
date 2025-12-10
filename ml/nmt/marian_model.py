"""
Marian model implementation for specific language pairs
"""

import hashlib
import logging
from typing import List
from .base import BaseNMT, TranslationResult

logger = logging.getLogger(__name__)


class MarianNMT(BaseNMT):
    """Marian model for neural machine translation"""
    
    def __init__(
        self,
        model_name: str = "Helsinki-NLP/opus-mt-en-hi",
        cache=None,
        config=None,
        device: str = "cpu"
    ):
        super().__init__(model_name, cache, config)
        self.device = device
        self.max_length = 512
        
        if config:
            self.max_length = config.extra_params.get("max_length", 512)
    
    def load_model(self) -> None:
        """Load Marian model and tokenizer"""
        if self.cache:
            cached_model = self.cache.get_model(self.model_name)
            if cached_model:
                self.model, self.tokenizer = cached_model
                logger.info(f"Loaded {self.model_name} from cache")
                return
        
        try:
            from transformers import MarianMTModel, MarianTokenizer
            
            logger.info(f"Loading Marian model: {self.model_name}")
            self.tokenizer = MarianTokenizer.from_pretrained(self.model_name)
            self.model = MarianMTModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            if self.cache:
                self.cache.cache_model(self.model_name, (self.model, self.tokenizer))
            
            logger.info(f"Successfully loaded {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading Marian model: {e}")
            raise
    
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        **kwargs
    ) -> TranslationResult:
        """Translate text from source to target language"""
        if self.model is None or self.tokenizer is None:
            self.load_model()
        
        try:
            import torch
            
            input_hash = hashlib.md5(
                f"{text}:{source_lang}:{target_lang}".encode()
            ).hexdigest()
            
            if self.cache:
                cached_result = self.cache.get_inference_result(
                    self.model_name,
                    input_hash
                )
                if cached_result:
                    logger.info("Using cached translation result")
                    return cached_result
            
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            with torch.no_grad():
                generated_tokens = self.model.generate(
                    **inputs,
                    max_length=kwargs.get("max_length", self.max_length),
                )
            
            translated_text = self.tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True
            )[0]
            
            result = TranslationResult(
                source_text=text,
                translated_text=translated_text,
                source_lang=source_lang,
                target_lang=target_lang,
                metadata={"model": self.model_name}
            )
            
            if self.cache:
                self.cache.cache_inference_result(
                    self.model_name,
                    input_hash,
                    result
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Translation error: {e}")
            raise
    
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        **kwargs
    ) -> List[TranslationResult]:
        """Translate a batch of texts"""
        if self.model is None or self.tokenizer is None:
            self.load_model()
        
        try:
            import torch
            
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            with torch.no_grad():
                generated_tokens = self.model.generate(
                    **inputs,
                    max_length=kwargs.get("max_length", self.max_length),
                )
            
            translated_texts = self.tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True
            )
            
            results = [
                TranslationResult(
                    source_text=src_text,
                    translated_text=tgt_text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    metadata={"model": self.model_name}
                )
                for src_text, tgt_text in zip(texts, translated_texts)
            ]
            
            return results
            
        except Exception as e:
            logger.error(f"Batch translation error: {e}")
            raise
