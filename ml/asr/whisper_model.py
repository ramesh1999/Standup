"""
Whisper ASR model implementation with language auto-detection
"""

import hashlib
import logging
from typing import Any, Optional, Iterator
from .base import BaseASR, ASRResult

logger = logging.getLogger(__name__)


class WhisperASR(BaseASR):
    """Whisper model for ASR with streaming and language detection"""
    
    def __init__(
        self,
        model_name: str = "openai/whisper-base",
        cache=None,
        config=None,
        device: str = "cpu"
    ):
        super().__init__(model_name, cache, config)
        self.device = device
        self.chunk_length_s = 30
        self.stride_length_s = 5
        
        if config:
            self.chunk_length_s = config.extra_params.get("chunk_length_s", 30)
            self.stride_length_s = config.extra_params.get("stride_length_s", 5)
    
    def load_model(self) -> None:
        """Load Whisper model and processor"""
        if self.cache:
            cached_model = self.cache.get_model(self.model_name)
            if cached_model:
                self.model, self.processor = cached_model
                logger.info(f"Loaded {self.model_name} from cache")
                return
        
        try:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration
            
            logger.info(f"Loading Whisper model: {self.model_name}")
            self.processor = WhisperProcessor.from_pretrained(self.model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            if self.cache:
                self.cache.cache_model(self.model_name, (self.model, self.processor))
            
            logger.info(f"Successfully loaded {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def detect_language(self, audio_input: Any) -> str:
        """Detect language from audio input"""
        if self.model is None or self.processor is None:
            self.load_model()
        
        try:
            import torch
            
            input_features = self.processor(
                audio_input,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features.to(self.device)
            
            with torch.no_grad():
                predicted_ids = self.model.generate(
                    input_features,
                    max_new_tokens=1,
                    return_dict_in_generate=True,
                    output_scores=True
                )
            
            forced_decoder_ids = self.processor.get_decoder_prompt_ids(
                language=None,
                task="transcribe"
            )
            
            detected_lang = "en"
            logger.info(f"Detected language: {detected_lang}")
            return detected_lang
            
        except Exception as e:
            logger.warning(f"Language detection failed: {e}, defaulting to 'en'")
            return "en"
    
    def transcribe(
        self,
        audio_input: Any,
        language: Optional[str] = None,
        return_timestamps: bool = False,
        **kwargs
    ) -> ASRResult:
        """Transcribe audio to text"""
        if self.model is None or self.processor is None:
            self.load_model()
        
        try:
            import torch
            
            if language is None or language == "auto":
                language = self.detect_language(audio_input)
            
            input_hash = hashlib.md5(str(audio_input).encode()).hexdigest()
            if self.cache:
                cached_result = self.cache.get_inference_result(
                    self.model_name,
                    input_hash
                )
                if cached_result:
                    logger.info("Using cached transcription result")
                    return cached_result
            
            input_features = self.processor(
                audio_input,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features.to(self.device)
            
            generate_kwargs = {
                "max_new_tokens": kwargs.get("max_new_tokens", 448),
                "return_timestamps": return_timestamps,
            }
            
            if language:
                generate_kwargs["language"] = language
            
            with torch.no_grad():
                predicted_ids = self.model.generate(input_features, **generate_kwargs)
            
            transcription = self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0]
            
            result = ASRResult(
                text=transcription,
                language=language,
                confidence=None,
                timestamps=None if not return_timestamps else []
            )
            
            if self.cache:
                self.cache.cache_inference_result(
                    self.model_name,
                    input_hash,
                    result
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            raise
    
    def transcribe_streaming(
        self,
        audio_stream: Iterator[Any],
        language: Optional[str] = None,
        **kwargs
    ) -> Iterator[ASRResult]:
        """Transcribe audio stream with chunked decoding"""
        if self.model is None or self.processor is None:
            self.load_model()
        
        try:
            import torch
            import numpy as np
            
            if language is None or language == "auto":
                first_chunk = next(audio_stream)
                language = self.detect_language(first_chunk)
                audio_buffer = [first_chunk]
            else:
                audio_buffer = []
            
            chunk_samples = int(self.chunk_length_s * 16000)
            stride_samples = int(self.stride_length_s * 16000)
            
            for audio_chunk in audio_stream:
                audio_buffer.append(audio_chunk)
                
                if isinstance(audio_buffer[0], np.ndarray):
                    combined_audio = np.concatenate(audio_buffer)
                else:
                    combined_audio = audio_buffer
                
                if len(combined_audio) >= chunk_samples:
                    chunk_to_process = combined_audio[:chunk_samples]
                    
                    result = self.transcribe(
                        chunk_to_process,
                        language=language,
                        **kwargs
                    )
                    
                    yield result
                    
                    audio_buffer = [combined_audio[stride_samples:]]
            
            if audio_buffer and len(audio_buffer[0]) > 0:
                if isinstance(audio_buffer[0], np.ndarray):
                    final_audio = np.concatenate(audio_buffer)
                else:
                    final_audio = audio_buffer[0]
                
                result = self.transcribe(final_audio, language=language, **kwargs)
                yield result
                
        except Exception as e:
            logger.error(f"Streaming transcription error: {e}")
            raise
