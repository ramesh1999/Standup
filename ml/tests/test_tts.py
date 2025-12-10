"""
Tests for TTS module
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from ml.tts import (
    TTSOrchestrator,
    SpeakerEncoder,
    GlowTTSModel,
    HiFiGANVocoder,
    SpeakerCloningPipeline
)
from ml.tts.base import TTSResult, SpeakerEmbedding
from ml.common import RedisModelCache


class TestTTSBase:
    """Test TTS base functionality"""
    
    def test_tts_result_creation(self):
        """Test TTS result dataclass"""
        audio = np.random.randn(22050).astype(np.float32)
        result = TTSResult(
            audio=audio,
            sample_rate=22050,
            text="Hello world",
            speaker_id="speaker_001"
        )
        assert result.text == "Hello world"
        assert result.sample_rate == 22050
        assert result.speaker_id == "speaker_001"
        assert len(result.audio) == 22050
    
    def test_speaker_embedding_creation(self):
        """Test speaker embedding dataclass"""
        embedding_vec = np.random.randn(512).astype(np.float32)
        embedding = SpeakerEmbedding(
            embedding=embedding_vec,
            speaker_id="speaker_001",
            metadata={"model": "test"}
        )
        assert embedding.speaker_id == "speaker_001"
        assert len(embedding.embedding) == 512


class TestSpeakerEncoder:
    """Test speaker encoder"""
    
    def test_speaker_encoder_initialization(self):
        """Test speaker encoder initialization"""
        encoder = SpeakerEncoder(cache=None)
        assert encoder.embedding_dim == 512
        assert encoder.device == "cpu"
    
    def test_encode_audio(self, sample_audio):
        """Test encoding audio to speaker embedding"""
        encoder = SpeakerEncoder(cache=None)
        encoder.load_model()
        
        embedding = encoder.encode(sample_audio, speaker_id="test_speaker")
        
        assert isinstance(embedding, SpeakerEmbedding)
        assert embedding.speaker_id == "test_speaker"
        assert len(embedding.embedding) == 512
    
    def test_enroll_speaker(self, sample_audio_batch):
        """Test speaker enrollment with multiple samples"""
        encoder = SpeakerEncoder(cache=None)
        encoder.load_model()
        
        embedding = encoder.enroll_speaker(
            sample_audio_batch,
            speaker_id="enrolled_speaker"
        )
        
        assert isinstance(embedding, SpeakerEmbedding)
        assert embedding.speaker_id == "enrolled_speaker"
        assert embedding.metadata["num_samples"] == 3


class TestGlowTTS:
    """Test Glow-TTS model"""
    
    def test_glow_tts_initialization(self):
        """Test Glow-TTS initialization"""
        glow_tts = GlowTTSModel(cache=None)
        assert glow_tts.model_name == "glow-tts"
        assert glow_tts.device == "cpu"
    
    def test_text_to_mel(self, sample_text):
        """Test text to mel-spectrogram conversion"""
        glow_tts = GlowTTSModel(cache=None)
        glow_tts.load_model()
        
        mel_spec = glow_tts.text_to_mel(sample_text)
        
        assert isinstance(mel_spec, np.ndarray)
        assert mel_spec.shape[0] == 80
    
    def test_text_to_mel_with_speaker_embedding(self, sample_text):
        """Test text to mel with speaker embedding"""
        glow_tts = GlowTTSModel(cache=None)
        glow_tts.load_model()
        
        speaker_emb = np.random.randn(512).astype(np.float32)
        mel_spec = glow_tts.text_to_mel(sample_text, speaker_embedding=speaker_emb)
        
        assert isinstance(mel_spec, np.ndarray)


class TestHiFiGANVocoder:
    """Test HiFi-GAN vocoder"""
    
    def test_vocoder_initialization(self):
        """Test vocoder initialization"""
        vocoder = HiFiGANVocoder(cache=None)
        assert vocoder.model_name == "hifigan"
        assert vocoder.sample_rate == 22050
    
    def test_mel_to_audio(self):
        """Test mel-spectrogram to audio conversion"""
        vocoder = HiFiGANVocoder(cache=None)
        vocoder.load_model()
        
        mel_spec = np.random.randn(80, 100).astype(np.float32)
        audio = vocoder.mel_to_audio(mel_spec)
        
        assert isinstance(audio, np.ndarray)
        assert len(audio) > 0
    
    def test_vocode_with_normalization(self):
        """Test vocoding with normalization"""
        vocoder = HiFiGANVocoder(cache=None)
        vocoder.load_model()
        
        mel_spec = np.random.randn(80, 100).astype(np.float32)
        audio = vocoder.vocode(mel_spec, normalize=True)
        
        assert isinstance(audio, np.ndarray)
        assert np.max(np.abs(audio)) <= 1.0


class TestSpeakerCloningPipeline:
    """Test speaker cloning pipeline"""
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization"""
        pipeline = SpeakerCloningPipeline(cache=None)
        assert pipeline.speaker_encoder is not None
        assert pipeline.glow_tts is not None
        assert pipeline.vocoder is not None
    
    def test_enroll_speaker(self, sample_audio_batch):
        """Test enrolling a speaker"""
        pipeline = SpeakerCloningPipeline(cache=None)
        pipeline.load_models()
        
        embedding = pipeline.enroll_speaker(
            sample_audio_batch,
            speaker_id="cloned_speaker"
        )
        
        assert isinstance(embedding, SpeakerEmbedding)
        assert embedding.speaker_id == "cloned_speaker"
    
    def test_synthesize_with_speaker(self, sample_text):
        """Test synthesis with speaker embedding"""
        pipeline = SpeakerCloningPipeline(cache=None)
        pipeline.load_models()
        
        result = pipeline.synthesize(
            sample_text,
            speaker_id=None
        )
        
        assert isinstance(result, TTSResult)
        assert result.text == sample_text
        assert isinstance(result.audio, np.ndarray)
    
    def test_clone_voice(self, sample_audio, sample_text):
        """Test voice cloning from reference audio"""
        pipeline = SpeakerCloningPipeline(cache=None)
        pipeline.load_models()
        
        result = pipeline.clone_voice(
            reference_audio=sample_audio,
            text_to_synthesize=sample_text,
            speaker_id="cloned_voice"
        )
        
        assert isinstance(result, TTSResult)
        assert result.text == sample_text
        assert isinstance(result.audio, np.ndarray)
    
    def test_batch_synthesize(self, sample_text_batch):
        """Test batch synthesis"""
        pipeline = SpeakerCloningPipeline(cache=None)
        pipeline.load_models()
        
        results = pipeline.batch_synthesize(sample_text_batch)
        
        assert len(results) == len(sample_text_batch)
        assert all(isinstance(r, TTSResult) for r in results)


class TestTTSOrchestrator:
    """Test TTS orchestrator"""
    
    def test_orchestrator_initialization(self):
        """Test orchestrator initialization"""
        orchestrator = TTSOrchestrator()
        assert orchestrator.device == "cpu"
        assert orchestrator.pipeline is not None
    
    def test_synthesize(self, sample_text):
        """Test synthesis through orchestrator"""
        orchestrator = TTSOrchestrator()
        
        result = orchestrator.synthesize(sample_text)
        
        assert isinstance(result, TTSResult)
        assert result.text == sample_text
    
    def test_enroll_and_synthesize(self, sample_audio_batch, sample_text):
        """Test enrolling speaker and synthesizing"""
        orchestrator = TTSOrchestrator()
        
        embedding = orchestrator.enroll_speaker(
            sample_audio_batch,
            speaker_id="test_speaker"
        )
        
        assert embedding.speaker_id == "test_speaker"
        
        result = orchestrator.synthesize(sample_text, speaker_id="test_speaker")
        
        assert isinstance(result, TTSResult)
        assert result.text == sample_text
    
    def test_clone_voice(self, sample_audio, sample_text):
        """Test voice cloning through orchestrator"""
        orchestrator = TTSOrchestrator()
        
        result = orchestrator.clone_voice(
            reference_audio=sample_audio,
            text_to_synthesize=sample_text,
            speaker_id="cloned"
        )
        
        assert isinstance(result, TTSResult)
        assert result.text == sample_text


class TestTTSPipelineSequencing:
    """Test TTS pipeline sequencing"""
    
    def test_complete_tts_pipeline(self, sample_audio, sample_text):
        """Test complete TTS pipeline flow"""
        cache = RedisModelCache(redis_client=None)
        orchestrator = TTSOrchestrator(cache=cache)
        
        embedding = orchestrator.pipeline.speaker_encoder.encode(
            sample_audio,
            speaker_id="pipeline_test"
        )
        
        mel_spec = orchestrator.pipeline.glow_tts.synthesize(
            sample_text,
            speaker_embedding=embedding
        )
        
        audio = orchestrator.pipeline.vocoder.vocode(mel_spec)
        
        assert isinstance(embedding, SpeakerEmbedding)
        assert isinstance(mel_spec, np.ndarray)
        assert isinstance(audio, np.ndarray)
    
    def test_enrollment_to_synthesis_flow(self, sample_audio_batch, sample_text):
        """Test enrollment to synthesis flow"""
        orchestrator = TTSOrchestrator()
        
        embedding = orchestrator.enroll_speaker(
            sample_audio_batch,
            speaker_id="flow_test"
        )
        
        assert isinstance(embedding, SpeakerEmbedding)
        
        result = orchestrator.synthesize(
            sample_text,
            speaker_id="flow_test"
        )
        
        assert isinstance(result, TTSResult)
        assert result.speaker_id == "flow_test"
