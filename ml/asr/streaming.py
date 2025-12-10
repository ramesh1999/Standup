"""
Streaming ASR utilities with chunked decoding
"""

import logging
from typing import Iterator, Any, Optional
from .base import ASRResult

logger = logging.getLogger(__name__)


class StreamingASR:
    """Streaming ASR processor with chunked decoding"""
    
    def __init__(
        self,
        asr_model,
        chunk_length_s: float = 30.0,
        stride_length_s: float = 5.0,
        sample_rate: int = 16000
    ):
        """
        Initialize streaming ASR processor
        
        Args:
            asr_model: ASR model instance (WhisperASR or Wav2Vec2ASR)
            chunk_length_s: Length of each audio chunk in seconds
            stride_length_s: Stride between chunks in seconds
            sample_rate: Audio sample rate
        """
        self.asr_model = asr_model
        self.chunk_length_s = chunk_length_s
        self.stride_length_s = stride_length_s
        self.sample_rate = sample_rate
        self.chunk_samples = int(chunk_length_s * sample_rate)
        self.stride_samples = int(stride_length_s * sample_rate)
    
    def process_stream(
        self,
        audio_stream: Iterator[Any],
        language: Optional[str] = None,
        **kwargs
    ) -> Iterator[ASRResult]:
        """Process audio stream and yield transcription results"""
        try:
            return self.asr_model.transcribe_streaming(
                audio_stream,
                language=language,
                **kwargs
            )
        except Exception as e:
            logger.error(f"Streaming processing error: {e}")
            raise
    
    def process_with_overlap(
        self,
        audio_stream: Iterator[Any],
        overlap_ratio: float = 0.25,
        **kwargs
    ) -> Iterator[ASRResult]:
        """Process audio stream with overlapping chunks for better accuracy"""
        import numpy as np
        
        buffer = []
        overlap_samples = int(self.chunk_samples * overlap_ratio)
        
        for audio_chunk in audio_stream:
            buffer.append(audio_chunk)
            
            if isinstance(buffer[0], np.ndarray):
                combined = np.concatenate(buffer)
            else:
                combined = buffer
            
            while len(combined) >= self.chunk_samples:
                chunk = combined[:self.chunk_samples]
                
                result = self.asr_model.transcribe(chunk, **kwargs)
                yield result
                
                combined = combined[self.chunk_samples - overlap_samples:]
                buffer = [combined]
        
        if buffer and len(buffer[0]) > 0:
            if isinstance(buffer[0], np.ndarray):
                final_audio = np.concatenate(buffer)
            else:
                final_audio = buffer[0]
            
            if len(final_audio) > 0:
                result = self.asr_model.transcribe(final_audio, **kwargs)
                yield result


def chunk_audio(
    audio: Any,
    chunk_length_s: float = 30.0,
    stride_length_s: float = 5.0,
    sample_rate: int = 16000
) -> Iterator[Any]:
    """
    Split audio into chunks for streaming processing
    
    Args:
        audio: Audio array or tensor
        chunk_length_s: Length of each chunk in seconds
        stride_length_s: Stride between chunks in seconds
        sample_rate: Audio sample rate
    
    Yields:
        Audio chunks
    """
    import numpy as np
    
    chunk_samples = int(chunk_length_s * sample_rate)
    stride_samples = int(stride_length_s * sample_rate)
    
    if isinstance(audio, np.ndarray):
        for i in range(0, len(audio), stride_samples):
            chunk = audio[i:i + chunk_samples]
            if len(chunk) > 0:
                yield chunk
    else:
        try:
            import torch
            if isinstance(audio, torch.Tensor):
                audio = audio.numpy()
                for i in range(0, len(audio), stride_samples):
                    chunk = audio[i:i + chunk_samples]
                    if len(chunk) > 0:
                        yield chunk
        except ImportError:
            yield audio
