"""
Integration tests for complete ML pipeline
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from ml.asr import ASROrchestrator
from ml.nmt import NMTOrchestrator, BLEUEvaluator
from ml.tts import TTSOrchestrator
from ml.common import RedisModelCache, ModelRegistry


class TestEndToEndPipeline:
    """Test end-to-end ML pipeline"""
    
    @patch('ml.asr.orchestrator.WhisperASR')
    @patch('ml.nmt.orchestrator.NLLBNMT')
    @patch('ml.tts.orchestrator.SpeakerCloningPipeline')
    def test_complete_pipeline_flow(
        self,
        mock_tts_pipeline,
        mock_nmt,
        mock_asr,
        sample_audio,
        sample_text
    ):
        """Test complete pipeline: ASR -> NMT -> TTS"""
        from ml.asr.base import ASRResult
        from ml.nmt.base import TranslationResult
        from ml.tts.base import TTSResult
        
        mock_asr_instance = MagicMock()
        mock_asr_instance.transcribe.return_value = ASRResult(
            text="Hello world",
            language="en"
        )
        mock_asr.return_value = mock_asr_instance
        
        mock_nmt_instance = MagicMock()
        mock_nmt_instance.translate.return_value = TranslationResult(
            source_text="Hello world",
            translated_text="नमस्ते दुनिया",
            source_lang="en",
            target_lang="hi"
        )
        mock_nmt.return_value = mock_nmt_instance
        
        mock_pipeline_instance = MagicMock()
        mock_pipeline_instance.synthesize.return_value = TTSResult(
            audio=np.random.randn(22050).astype(np.float32),
            sample_rate=22050,
            text="नमस्ते दुनिया"
        )
        mock_tts_pipeline.return_value = mock_pipeline_instance
        
        cache = RedisModelCache(redis_client=None)
        registry = ModelRegistry()
        
        asr_orchestrator = ASROrchestrator(registry=registry, cache=cache)
        nmt_orchestrator = NMTOrchestrator(registry=registry, cache=cache)
        tts_orchestrator = TTSOrchestrator(cache=cache)
        
        asr_result = asr_orchestrator.transcribe(sample_audio)
        assert asr_result.text == "Hello world"
        
        nmt_result = nmt_orchestrator.translate(
            asr_result.text,
            source_lang="en",
            target_lang="hi"
        )
        assert nmt_result.translated_text == "नमस्ते दुनिया"
        
        tts_result = tts_orchestrator.synthesize(nmt_result.translated_text)
        assert isinstance(tts_result.audio, np.ndarray)


class TestASRNMTPipeline:
    """Test ASR to NMT pipeline"""
    
    @patch('ml.asr.orchestrator.WhisperASR')
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_asr_to_nmt_sequencing(
        self,
        mock_nmt,
        mock_asr,
        sample_audio
    ):
        """Test sequencing from ASR to NMT"""
        from ml.asr.base import ASRResult
        from ml.nmt.base import TranslationResult
        
        mock_asr_instance = MagicMock()
        mock_asr_instance.transcribe.return_value = ASRResult(
            text="How are you?",
            language="en"
        )
        mock_asr_instance.detect_language.return_value = "en"
        mock_asr.return_value = mock_asr_instance
        
        mock_nmt_instance = MagicMock()
        mock_nmt_instance.translate.return_value = TranslationResult(
            source_text="How are you?",
            translated_text="आप कैसे हैं?",
            source_lang="en",
            target_lang="hi"
        )
        mock_nmt.return_value = mock_nmt_instance
        
        asr_orchestrator = ASROrchestrator()
        nmt_orchestrator = NMTOrchestrator()
        
        detected_lang = asr_orchestrator.detect_language(sample_audio)
        asr_result = asr_orchestrator.transcribe(sample_audio, language=detected_lang)
        
        translation = nmt_orchestrator.translate(
            asr_result.text,
            source_lang=detected_lang,
            target_lang="hi"
        )
        
        assert translation.source_lang == "en"
        assert translation.target_lang == "hi"


class TestNMTTTSPipeline:
    """Test NMT to TTS pipeline"""
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_nmt_to_tts_sequencing(self, mock_nmt, sample_text):
        """Test sequencing from NMT to TTS"""
        from ml.nmt.base import TranslationResult
        
        mock_nmt_instance = MagicMock()
        mock_nmt_instance.translate.return_value = TranslationResult(
            source_text=sample_text,
            translated_text="नमस्ते, यह एक परीक्षण वाक्य है।",
            source_lang="en",
            target_lang="hi"
        )
        mock_nmt.return_value = mock_nmt_instance
        
        nmt_orchestrator = NMTOrchestrator()
        tts_orchestrator = TTSOrchestrator()
        
        translation = nmt_orchestrator.translate(sample_text, "en", "hi")
        
        tts_result = tts_orchestrator.synthesize(translation.translated_text)
        
        assert tts_result.text == translation.translated_text
        assert isinstance(tts_result.audio, np.ndarray)


class TestCachingAcrossPipeline:
    """Test caching across pipeline components"""
    
    @patch('ml.asr.orchestrator.WhisperASR')
    def test_asr_cache_reuse(self, mock_asr, sample_audio):
        """Test ASR results are cached and reused"""
        from ml.asr.base import ASRResult
        
        cache = RedisModelCache(redis_client=None)
        
        mock_asr_instance = MagicMock()
        mock_result = ASRResult(text="Cached result", language="en")
        mock_asr_instance.transcribe.return_value = mock_result
        mock_asr.return_value = mock_asr_instance
        
        orchestrator = ASROrchestrator(cache=cache)
        
        result1 = orchestrator.transcribe(sample_audio)
        result2 = orchestrator.transcribe(sample_audio)
        
        assert result1.text == result2.text
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_nmt_cache_reuse(self, mock_nmt):
        """Test NMT results are cached and reused"""
        from ml.nmt.base import TranslationResult
        
        cache = RedisModelCache(redis_client=None)
        
        mock_nmt_instance = MagicMock()
        mock_result = TranslationResult(
            source_text="test",
            translated_text="परीक्षण",
            source_lang="en",
            target_lang="hi"
        )
        mock_nmt_instance.translate.return_value = mock_result
        mock_nmt.return_value = mock_nmt_instance
        
        orchestrator = NMTOrchestrator(cache=cache)
        
        result1 = orchestrator.translate("test", "en", "hi")
        result2 = orchestrator.translate("test", "en", "hi")
        
        assert result1.translated_text == result2.translated_text


class TestBatchProcessingPipeline:
    """Test batch processing across pipeline"""
    
    @patch('ml.asr.orchestrator.WhisperASR')
    def test_asr_batch_processing(self, mock_asr, sample_audio_batch):
        """Test batch ASR processing"""
        from ml.asr.base import ASRResult
        
        mock_asr_instance = MagicMock()
        
        def mock_transcribe(audio, **kwargs):
            return ASRResult(text=f"Result {len(audio)}", language="en")
        
        mock_asr_instance.transcribe.side_effect = mock_transcribe
        mock_asr.return_value = mock_asr_instance
        
        orchestrator = ASROrchestrator()
        
        results = [
            orchestrator.transcribe(audio)
            for audio in sample_audio_batch
        ]
        
        assert len(results) == len(sample_audio_batch)
        assert all(isinstance(r, ASRResult) for r in results)
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_nmt_batch_processing(self, mock_nmt, sample_text_batch):
        """Test batch NMT processing"""
        from ml.nmt.base import TranslationResult
        
        mock_nmt_instance = MagicMock()
        mock_nmt_instance.translate_batch.return_value = [
            TranslationResult(
                source_text=text,
                translated_text=f"Translated: {text}",
                source_lang="en",
                target_lang="hi"
            )
            for text in sample_text_batch
        ]
        mock_nmt.return_value = mock_nmt_instance
        
        orchestrator = NMTOrchestrator()
        
        results = orchestrator.translate_batch(sample_text_batch, "en", "hi")
        
        assert len(results) == len(sample_text_batch)
        assert all(isinstance(r, TranslationResult) for r in results)


class TestPipelineErrorHandling:
    """Test error handling across pipeline"""
    
    @patch('ml.asr.orchestrator.WhisperASR')
    def test_asr_model_not_found(self, mock_asr):
        """Test handling of missing ASR model"""
        orchestrator = ASROrchestrator()
        
        with pytest.raises(ValueError, match="not found in registry"):
            orchestrator._get_or_create_model("nonexistent-model")
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_nmt_model_not_found(self, mock_nmt):
        """Test handling of missing NMT model"""
        orchestrator = NMTOrchestrator()
        
        with pytest.raises(ValueError, match="not found in registry"):
            orchestrator._get_or_create_model("nonexistent-model")


class TestModelUnloading:
    """Test model unloading across pipeline"""
    
    @patch('ml.asr.orchestrator.WhisperASR')
    def test_asr_model_unloading(self, mock_asr, sample_audio):
        """Test unloading ASR models"""
        from ml.asr.base import ASRResult
        
        mock_asr_instance = MagicMock()
        mock_asr_instance.transcribe.return_value = ASRResult(text="test")
        mock_asr.return_value = mock_asr_instance
        
        orchestrator = ASROrchestrator()
        orchestrator.transcribe(sample_audio)
        
        assert "whisper-base" in orchestrator._models
        
        orchestrator.unload_model("whisper-base")
        
        assert "whisper-base" not in orchestrator._models
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_nmt_model_unloading(self, mock_nmt):
        """Test unloading NMT models"""
        from ml.nmt.base import TranslationResult
        
        mock_nmt_instance = MagicMock()
        mock_nmt_instance.translate.return_value = TranslationResult(
            source_text="test",
            translated_text="test",
            source_lang="en",
            target_lang="hi"
        )
        mock_nmt.return_value = mock_nmt_instance
        
        orchestrator = NMTOrchestrator()
        orchestrator.translate("test", "en", "hi")
        
        orchestrator.unload_all_models()
        
        assert len(orchestrator._models) == 0


class TestPipelineConfiguration:
    """Test pipeline configuration"""
    
    def test_registry_across_orchestrators(self):
        """Test shared registry across orchestrators"""
        registry = ModelRegistry()
        cache = RedisModelCache(redis_client=None)
        
        asr_orch = ASROrchestrator(registry=registry, cache=cache)
        nmt_orch = NMTOrchestrator(registry=registry, cache=cache)
        
        assert asr_orch.registry is nmt_orch.registry
        
        asr_models = asr_orch.list_available_models()
        nmt_models = nmt_orch.list_available_models()
        
        assert len(asr_models) > 0
        assert len(nmt_models) > 0
    
    def test_cache_sharing(self):
        """Test shared cache across orchestrators"""
        cache = RedisModelCache(redis_client=None)
        
        asr_orch = ASROrchestrator(cache=cache)
        nmt_orch = NMTOrchestrator(cache=cache)
        tts_orch = TTSOrchestrator(cache=cache)
        
        assert asr_orch.cache is nmt_orch.cache
        assert nmt_orch.cache is tts_orch.cache
