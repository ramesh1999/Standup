"""
NLLB (No Language Left Behind) model implementation
"""

import hashlib
import logging
from typing import List, Optional
from .base import BaseNMT, TranslationResult
from .language_pairs import get_nllb_language_code

logger = logging.getLogger(__name__)


class NLLBNMT(BaseNMT):
    """NLLB model for neural machine translation"""
    
    def __init__(
        self,
        model_name: str = "facebook/nllb-200-distilled-600M",
        cache=None,
        config=None,
        device: str = "cpu"
    ):
        super().__init__(model_name, cache, config)
        self.device = device
        self.max_length = 512
        self.num_beams = 5
        
        if config:
            self.max_length = config.extra_params.get("max_length", 512)
            self.num_beams = config.extra_params.get("num_beams", 5)
    
    def load_model(self) -> None:
        """Load NLLB model and tokenizer"""
        if self.cache:
            cached_model = self.cache.get_model(self.model_name)
            if cached_model:
                self.model, self.tokenizer = cached_model
                logger.info(f"Loaded {self.model_name} from cache")
                return
        
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            
            logger.info(f"Loading NLLB model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            if self.cache:
                self.cache.cache_model(self.model_name, (self.model, self.tokenizer))
            
            logger.info(f"Successfully loaded {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading NLLB model: {e}")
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
            
            src_lang_code = get_nllb_language_code(source_lang)
            tgt_lang_code = get_nllb_language_code(target_lang)
            
            input_hash = hashlib.md5(
                f"{text}:{src_lang_code}:{tgt_lang_code}".encode()
            ).hexdigest()
            
            if self.cache:
                cached_result = self.cache.get_inference_result(
                    self.model_name,
                    input_hash
                )
                if cached_result:
                    logger.info("Using cached translation result")
                    return cached_result
            
            self.tokenizer.src_lang = src_lang_code
            
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang_code)
            
            with torch.no_grad():
                generated_tokens = self.model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=kwargs.get("max_length", self.max_length),
                    num_beams=kwargs.get("num_beams", self.num_beams),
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
            
            src_lang_code = get_nllb_language_code(source_lang)
            tgt_lang_code = get_nllb_language_code(target_lang)
            
            self.tokenizer.src_lang = src_lang_code
            
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang_code)
            
            with torch.no_grad():
                generated_tokens = self.model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=kwargs.get("max_length", self.max_length),
                    num_beams=kwargs.get("num_beams", self.num_beams),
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
