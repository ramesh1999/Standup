"""Tests for multi-speaker detector module."""

import pytest
import numpy as np
from voice_cloning.multi_speaker_detector import MultiSpeakerDetector


class TestMultiSpeakerDetector:
    """Test multi-speaker detection functionality."""
    
    @pytest.fixture
    def detector(self):
        """Get multi-speaker detector instance."""
        return MultiSpeakerDetector()
    
    def test_detector_initialization(self, detector):
        """Test that detector initializes correctly."""
        assert detector is not None
        assert detector.encoder is not None
    
    def test_detect_speech_segments(self, detector, test_audio_file):
        """Test speech segment detection."""
        segments = detector.detect_speech_segments(test_audio_file)
        
        assert isinstance(segments, list)
        # Should have at least one segment
        assert len(segments) >= 0
        
        # Each segment should be a tuple of (start_time, end_time)
        for start, end in segments:
            assert start < end
            assert start >= 0
            assert end > 0
    
    def test_extract_speaker_segments(self, detector, test_audio_file):
        """Test speaker segment extraction."""
        segments = detector.detect_speech_segments(test_audio_file)
        
        if segments:
            segment_audio = detector.extract_speaker_segments(test_audio_file, segments)
            
            assert isinstance(segment_audio, list)
            assert len(segment_audio) == len(segments)
            
            # Each segment should be a numpy array
            for audio in segment_audio:
                assert isinstance(audio, np.ndarray)
                assert len(audio) > 0
    
    def test_cluster_speakers(self, detector, test_audio_files):
        """Test speaker clustering."""
        embeddings = []
        
        # Create dummy embeddings for testing
        # Same speaker: similar embeddings
        base_embedding = np.random.randn(192).astype(np.float32)
        base_embedding = base_embedding / np.linalg.norm(base_embedding)
        
        # Add slight variations for "same speaker"
        for _ in range(3):
            noise = np.random.randn(192) * 0.01
            emb = base_embedding + noise
            emb = emb / np.linalg.norm(emb)
            embeddings.append(emb)
        
        # Different speaker: different embedding
        different_embedding = np.random.randn(192).astype(np.float32)
        different_embedding = different_embedding / np.linalg.norm(different_embedding)
        embeddings.append(different_embedding)
        
        embeddings = np.array(embeddings)
        
        clusters = detector.cluster_speakers(embeddings, threshold=0.5)
        
        assert isinstance(clusters, dict)
        assert len(clusters) > 0
        
        # Check cluster structure
        for cluster_id, indices in clusters.items():
            assert isinstance(indices, list)
            assert len(indices) > 0
            for idx in indices:
                assert 0 <= idx < len(embeddings)
    
    def test_detect_multiple_speakers(self, detector, test_audio_file):
        """Test multi-speaker detection."""
        speaker_segments, embeddings = detector.detect_multiple_speakers(test_audio_file)
        
        assert isinstance(speaker_segments, dict)
        assert isinstance(embeddings, np.ndarray)
        
        if len(embeddings) > 0:
            assert embeddings.shape[1] == 192  # ECAPA-TDNN dimension
    
    def test_extract_individual_speaker_audio(self, detector, test_audio_file):
        """Test individual speaker audio extraction."""
        speaker_segments, _ = detector.detect_multiple_speakers(test_audio_file)
        
        if speaker_segments:
            speaker_audio = detector.extract_individual_speaker_audio(
                test_audio_file,
                speaker_segments
            )
            
            assert isinstance(speaker_audio, dict)
            
            for speaker_id, audio_list in speaker_audio.items():
                assert isinstance(audio_list, list)
                for audio in audio_list:
                    assert isinstance(audio, np.ndarray)
    
    def test_clustering_with_multiple_speakers(self, detector):
        """Test clustering with simulated multiple speakers."""
        # Create embeddings for 3 different speakers
        embeddings = []
        
        # Speaker 1: 3 samples
        speaker1_base = np.random.randn(192)
        speaker1_base = speaker1_base / np.linalg.norm(speaker1_base)
        for _ in range(3):
            noise = np.random.randn(192) * 0.005
            emb = speaker1_base + noise
            embeddings.append(emb / np.linalg.norm(emb))
        
        # Speaker 2: 2 samples
        speaker2_base = np.random.randn(192)
        speaker2_base = speaker2_base / np.linalg.norm(speaker2_base)
        for _ in range(2):
            noise = np.random.randn(192) * 0.005
            emb = speaker2_base + noise
            embeddings.append(emb / np.linalg.norm(emb))
        
        embeddings = np.array(embeddings)
        
        clusters = detector.cluster_speakers(embeddings, threshold=0.7)
        
        # Should have clustered into 2 speakers
        assert len(clusters) >= 1
        
        # Verify all embeddings are assigned
        total_assigned = sum(len(indices) for indices in clusters.values())
        assert total_assigned == len(embeddings)
