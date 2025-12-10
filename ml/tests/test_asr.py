"""
Tests for ASR module
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from ml.asr import ASROrchestrator, WhisperASR, Wav2Vec2ASR, StreamingASR
from ml.asr.base import ASRResult
from ml.common import RedisModelCache, ModelRegistry


class TestASRBase:
    """Test ASR base functionality"""
    
    def test_asr_result_creation(self):
        """Test ASR result dataclass"""
        result = ASRResult(
            text="Hello world",
            language="en",
            confidence=0.95
        )
        assert result.text == "Hello world"
        assert result.language == "en"
        assert result.confidence == 0.95


class TestWhisperASR:
    """Test Whisper ASR model"""
    
    @patch('ml.asr.whisper_model.WhisperProcessor')
    @patch('ml.asr.whisper_model.WhisperForConditionalGeneration')
    def test_whisper_initialization(self, mock_model, mock_processor):
        """Test Whisper model initialization"""
        whisper = WhisperASR(cache=None)
        assert whisper.model_name == "openai/whisper-base"
        assert whisper.device == "cpu"
    
    @patch('ml.asr.whisper_model.WhisperProcessor')
    @patch('ml.asr.whisper_model.WhisperForConditionalGeneration')
    def test_whisper_transcribe(self, mock_model_class, mock_processor_class, sample_audio):
        """Test Whisper transcription"""
        mock_processor = MagicMock()
        mock_processor_class.from_pretrained.return_value = mock_processor
        
        mock_model = MagicMock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        mock_processor.return_value = MagicMock(input_features=MagicMock(to=Mock(return_value=MagicMock())))
        mock_model.generate.return_value = np.array([[1, 2, 3]])
        mock_processor.batch_decode.return_value = ["Hello world"]
        
        whisper = WhisperASR(cache=None)
        whisper.load_model()
        
        result = whisper.transcribe(sample_audio)
        
        assert isinstance(result, ASRResult)
        assert result.text == "Hello world"


class TestWav2Vec2ASR:
    """Test Wav2Vec2 ASR model"""
    
    @patch('ml.asr.wav2vec2_model.Wav2Vec2Processor')
    @patch('ml.asr.wav2vec2_model.Wav2Vec2ForCTC')
    def test_wav2vec2_initialization(self, mock_model, mock_processor):
        """Test Wav2Vec2 model initialization"""
        wav2vec2 = Wav2Vec2ASR(cache=None)
        assert wav2vec2.model_name == "facebook/wav2vec2-large-960h-lv60-self"
        assert wav2vec2.device == "cpu"


class TestStreamingASR:
    """Test streaming ASR functionality"""
    
    def test_streaming_asr_initialization(self):
        """Test streaming ASR initialization"""
        mock_model = Mock()
        streaming = StreamingASR(
            asr_model=mock_model,
            chunk_length_s=30.0,
            stride_length_s=5.0
        )
        assert streaming.chunk_length_s == 30.0
        assert streaming.stride_length_s == 5.0
        assert streaming.chunk_samples == 480000


class TestASROrchestrator:
    """Test ASR orchestrator"""
    
    def test_orchestrator_initialization(self):
        """Test orchestrator initialization"""
        orchestrator = ASROrchestrator()
        assert orchestrator.default_model == "whisper-base"
        assert isinstance(orchestrator.registry, ModelRegistry)
    
    def test_list_available_models(self):
        """Test listing available ASR models"""
        orchestrator = ASROrchestrator()
        models = orchestrator.list_available_models()
        assert "whisper-base" in models
        assert "whisper-large" in models
        assert "wav2vec2-large" in models
    
    @patch('ml.asr.orchestrator.WhisperASR')
    def test_transcribe_with_default_model(self, mock_whisper_class, sample_audio):
        """Test transcription with default model"""
        mock_whisper = MagicMock()
        mock_whisper.transcribe.return_value = ASRResult(text="Test transcription")
        mock_whisper_class.return_value = mock_whisper
        
        orchestrator = ASROrchestrator()
        result = orchestrator.transcribe(sample_audio)
        
        assert result.text == "Test transcription"


class TestASRPipelineSequencing:
    """Test ASR pipeline sequencing"""
    
    @patch('ml.asr.orchestrator.WhisperASR')
    def test_asr_pipeline_flow(self, mock_whisper_class, sample_audio):
        """Test complete ASR pipeline flow"""
        mock_whisper = MagicMock()
        mock_result = ASRResult(text="Pipeline test", language="en")
        mock_whisper.transcribe.return_value = mock_result
        mock_whisper_class.return_value = mock_whisper
        
        cache = RedisModelCache(redis_client=None)
        orchestrator = ASROrchestrator(cache=cache)
        
        result = orchestrator.transcribe(sample_audio, model_name="whisper-base")
        
        assert isinstance(result, ASRResult)
        assert result.text == "Pipeline test"
        assert result.language == "en"
    
    @patch('ml.asr.orchestrator.WhisperASR')
    def test_asr_with_language_detection(self, mock_whisper_class, sample_audio):
        """Test ASR with language auto-detection"""
        mock_whisper = MagicMock()
        mock_whisper.detect_language.return_value = "hi"
        mock_whisper.transcribe.return_value = ASRResult(text="नमस्ते", language="hi")
        mock_whisper_class.return_value = mock_whisper
        
        orchestrator = ASROrchestrator()
        
        lang = orchestrator.detect_language(sample_audio)
        assert lang == "hi"
        
        result = orchestrator.transcribe(sample_audio, language=lang)
        assert result.language == "hi"
