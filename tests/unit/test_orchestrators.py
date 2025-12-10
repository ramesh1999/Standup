#!/usr/bin/env python3
"""Unit tests for orchestrators."""

import pytest
import asyncio
import sys
import os

# Add project root to Python path
sys.path.insert(0, '/home/engine/project')

from orchestrators.asr_orchestrator import ASROrchestrator
from orchestrators.translation_orchestrator import TranslationOrchestrator
from orchestrators.tts_orchestrator import TTSOrchestrator


class TestASROrchestrator:
    """Test ASR orchestrator functionality."""
    
    @pytest.mark.asyncio
    async def test_asr_orchestrator_initialization(self):
        """Test ASR orchestrator initializes properly."""
        orchestrator = ASROrchestrator()
        assert orchestrator is not None
        assert isinstance(orchestrator.sessions, dict)
    
    @pytest.mark.asyncio
    async def test_process_audio_chunk(self):
        """Test processing audio chunks."""
        orchestrator = ASROrchestrator()
        
        response = await orchestrator.process_audio_chunk(
            session_id="test_session",
            audio_data=b"test audio data",
            timestamp=1000,
            language="en-US",
            enable_vad=True,
            is_final=False
        )
        
        assert "transcript" in response
        assert "confidence" in response
        assert "is_final" in response
        assert response["confidence"] >= 0.0
        assert response["confidence"] <= 1.0
        assert isinstance(response["is_final"], bool)
    
    @pytest.mark.asyncio
    async def test_final_audio_chunk(self):
        """Test processing final audio chunk."""
        orchestrator = ASROrchestrator()
        
        response = await orchestrator.process_audio_chunk(
            session_id="test_session",
            audio_data=b"final test audio data",
            timestamp=2000,
            language="en-US",
            enable_vad=False,
            is_final=True
        )
        
        assert response["is_final"] is True
        assert "transcript" in response
    
    @pytest.mark.asyncio
    async def test_session_management(self):
        """Test session management."""
        orchestrator = ASROrchestrator()
        
        # Process audio to create session
        await orchestrator.process_audio_chunk(
            session_id="new_session",
            audio_data=b"test data",
            timestamp=1000,
            language="en-US",
            enable_vad=True,
            is_final=False
        )
        
        # Check session exists
        assert "new_session" in orchestrator.sessions
        
        # Get session stats
        stats = orchestrator.get_session_stats("new_session")
        assert stats is not None
        assert stats["session_id"] == "new_session"
        
        # End session
        result = await orchestrator.end_session("new_session")
        assert result is not None
        assert "final_transcript" in result
        assert "new_session" not in orchestrator.sessions


class TestTranslationOrchestrator:
    """Test translation orchestrator functionality."""
    
    @pytest.mark.asyncio
    async def test_translation_orchestrator_initialization(self):
        """Test translation orchestrator initializes properly."""
        orchestrator = TranslationOrchestrator()
        assert orchestrator is not None
        assert isinstance(orchestrator.sessions, dict)
    
    @pytest.mark.asyncio
    async def test_translate_text(self):
        """Test text translation."""
        orchestrator = TranslationOrchestrator()
        
        response = await orchestrator.translate_text(
            session_id="test_session",
            text="hello world",
            source_language="en",
            target_language="es",
            is_final=False
        )
        
        assert "translated_text" in response
        assert "confidence" in response
        assert "source_language" in response
        assert "target_language" in response
        assert response["target_language"] == "es"
    
    @pytest.mark.asyncio
    async def test_final_translation(self):
        """Test final translation."""
        orchestrator = TranslationOrchestrator()
        
        response = await orchestrator.translate_text(
            session_id="test_session",
            text="this is a test",
            source_language="en",
            target_language="fr",
            is_final=True
        )
        
        assert response["is_final"] is True
        assert "translated_text" in response
        assert response["target_language"] == "fr"
    
    @pytest.mark.asyncio
    async def test_translation_session_management(self):
        """Test translation session management."""
        orchestrator = TranslationOrchestrator()
        
        # Translate text to create session
        await orchestrator.translate_text(
            session_id="translation_session",
            text="hello",
            source_language="en",
            target_language="es",
            is_final=False
        )
        
        # Check session exists
        assert "translation_session" in orchestrator.sessions
        
        # Get session stats
        stats = orchestrator.get_session_stats("translation_session")
        assert stats is not None
        assert stats["session_id"] == "translation_session"
        
        # End session
        result = await orchestrator.end_session("translation_session")
        assert result is not None
        assert "final_translation" in result
        assert "translation_session" not in orchestrator.sessions


class TestTTSOrchestrator:
    """Test TTS orchestrator functionality."""
    
    @pytest.mark.asyncio
    async def test_tts_orchestrator_initialization(self):
        """Test TTS orchestrator initializes properly."""
        orchestrator = TTSOrchestrator()
        assert orchestrator is not None
        assert isinstance(orchestrator.sessions, dict)
    
    @pytest.mark.asyncio
    async def test_synthesize_speech(self):
        """Test speech synthesis."""
        orchestrator = TTSOrchestrator()
        
        response = await orchestrator.synthesize_speech(
            session_id="test_session",
            text="Hello world",
            voice_id="voice_1",
            language="en-US",
            speed=1.0,
            pitch=1.0
        )
        
        assert "audio_data" in response
        assert "voice_id" in response
        assert "language" in response
        assert "duration_ms" in response
        assert isinstance(response["audio_data"], bytes)
        assert len(response["audio_data"]) > 0
    
    @pytest.mark.asyncio
    async def test_get_available_voices(self):
        """Test getting available voices."""
        orchestrator = TTSOrchestrator()
        
        voices = orchestrator.get_available_voices()
        assert isinstance(voices, dict)
        assert len(voices) > 0
        
        # Check voice structure
        voice_id = list(voices.keys())[0]
        voice = voices[voice_id]
        assert "id" in voice
        assert "name" in voice
        assert "language" in voice
        assert "gender" in voice
    
    @pytest.mark.asyncio
    async def test_tts_session_management(self):
        """Test TTS session management."""
        orchestrator = TTSOrchestrator()
        
        # Synthesize speech to create session
        await orchestrator.synthesize_speech(
            session_id="tts_session",
            text="Hello",
            voice_id="voice_1",
            language="en-US",
            speed=1.0,
            pitch=1.0
        )
        
        # Check session exists
        assert "tts_session" in orchestrator.sessions
        
        # Get session stats
        stats = orchestrator.get_session_stats("tts_session")
        assert stats is not None
        assert stats["session_id"] == "tts_session"
        
        # End session
        result = await orchestrator.end_session("tts_session")
        assert result is not None
        assert "final_audio_data" in result
        assert "tts_session" not in orchestrator.sessions


class TestOrchestratorIntegration:
    """Test integration between orchestrators."""
    
    @pytest.mark.asyncio
    async def test_pipeline_workflow(self):
        """Test complete ASR -> Translation -> TTS pipeline."""
        # ASR
        asr = ASROrchestrator()
        asr_response = await asr.process_audio_chunk(
            session_id="pipeline_session",
            audio_data=b"pipeline test audio",
            timestamp=1000,
            language="en-US",
            enable_vad=True,
            is_final=True
        )
        
        assert "transcript" in asr_response
        
        # Translation
        translator = TranslationOrchestrator()
        translation_response = await translator.translate_text(
            session_id="pipeline_session",
            text=asr_response["transcript"],
            source_language="en",
            target_language="es",
            is_final=True
        )
        
        assert "translated_text" in translation_response
        
        # TTS
        tts = TTSOrchestrator()
        tts_response = await tts.synthesize_speech(
            session_id="pipeline_session",
            text=translation_response["translated_text"],
            voice_id="voice_1",
            language="es",
            speed=1.0,
            pitch=1.0
        )
        
        assert "audio_data" in tts_response
        assert isinstance(tts_response["audio_data"], bytes)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])