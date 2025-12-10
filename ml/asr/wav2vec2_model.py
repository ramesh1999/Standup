"""
Wav2Vec2 ASR model implementation with chunked decoding
"""

import hashlib
import logging
from typing import Any, Optional, Iterator
from .base import BaseASR, ASRResult

logger = logging.getLogger(__name__)


class Wav2Vec2ASR(BaseASR):
    """Wav2Vec2 model for ASR with streaming support"""
    
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-large-960h-lv60-self",
        cache=None,
        config=None,
        device: str = "cpu"
    ):
        super().__init__(model_name, cache, config)
        self.device = device
        self.chunk_length_s = 20
        self.stride_length_s = 5
        
        if config:
            self.chunk_length_s = config.extra_params.get("chunk_length_s", 20)
            self.stride_length_s = config.extra_params.get("stride_length_s", 5)
    
    def load_model(self) -> None:
        """Load Wav2Vec2 model and processor"""
        if self.cache:
            cached_model = self.cache.get_model(self.model_name)
            if cached_model:
                self.model, self.processor = cached_model
                logger.info(f"Loaded {self.model_name} from cache")
                return
        
        try:
            from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
            
            logger.info(f"Loading Wav2Vec2 model: {self.model_name}")
            self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
            self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            if self.cache:
                self.cache.cache_model(self.model_name, (self.model, self.processor))
            
            logger.info(f"Successfully loaded {self.model_name}")
        except Exception as e:
            logger.error(f"Error loading Wav2Vec2 model: {e}")
            raise
    
    def transcribe(
        self,
        audio_input: Any,
        return_timestamps: bool = False,
        **kwargs
    ) -> ASRResult:
        """Transcribe audio to text"""
        if self.model is None or self.processor is None:
            self.load_model()
        
        try:
            import torch
            
            input_hash = hashlib.md5(str(audio_input).encode()).hexdigest()
            if self.cache:
                cached_result = self.cache.get_inference_result(
                    self.model_name,
                    input_hash
                )
                if cached_result:
                    logger.info("Using cached transcription result")
                    return cached_result
            
            input_values = self.processor(
                audio_input,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_values.to(self.device)
            
            with torch.no_grad():
                logits = self.model(input_values).logits
            
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = self.processor.batch_decode(predicted_ids)[0]
            
            result = ASRResult(
                text=transcription,
                language="en",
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
        **kwargs
    ) -> Iterator[ASRResult]:
        """Transcribe audio stream with chunked decoding"""
        if self.model is None or self.processor is None:
            self.load_model()
        
        try:
            import numpy as np
            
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
                    
                    result = self.transcribe(chunk_to_process, **kwargs)
                    
                    yield result
                    
                    audio_buffer = [combined_audio[stride_samples:]]
            
            if audio_buffer and len(audio_buffer[0]) > 0:
                if isinstance(audio_buffer[0], np.ndarray):
                    final_audio = np.concatenate(audio_buffer)
                else:
                    final_audio = audio_buffer[0]
                
                result = self.transcribe(final_audio, **kwargs)
                yield result
                
        except Exception as e:
            logger.error(f"Streaming transcription error: {e}")
            raise
