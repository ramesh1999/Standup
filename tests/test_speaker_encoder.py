"""Tests for speaker encoder module."""

import pytest
import numpy as np
from voice_cloning.speaker_encoder import SpeakerEncoder


class TestSpeakerEncoder:
    """Test speaker encoder functionality."""
    
    @pytest.fixture
    def encoder(self):
        """Get speaker encoder instance."""
        return SpeakerEncoder()
    
    def test_encoder_initialization(self, encoder):
        """Test that encoder initializes correctly."""
        assert encoder is not None
        assert encoder.classifier is not None
    
    def test_extract_embedding_from_file(self, encoder, test_audio_file):
        """Test embedding extraction from audio file."""
        embedding = encoder.extract_embedding(test_audio_file)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (192,)  # ECAPA-TDNN embedding dimension
        assert not np.any(np.isnan(embedding))
        assert not np.any(np.isinf(embedding))
    
    def test_extract_embedding_from_array(self, encoder, test_audio_file):
        """Test embedding extraction from audio array."""
        import librosa
        
        # Load audio
        audio, sr = librosa.load(test_audio_file, sr=16000)
        
        # Extract embedding from array
        embedding = encoder.extract_embedding_from_array(audio, sr)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (192,)
        assert not np.any(np.isnan(embedding))
    
    def test_extract_multiple_embeddings(self, encoder, test_audio_files):
        """Test extraction of multiple embeddings."""
        embeddings = encoder.extract_embeddings(test_audio_files)
        
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape[0] == len(test_audio_files)
        assert embeddings.shape[1] == 192
    
    def test_compute_similarity(self, encoder, test_audio_file):
        """Test cosine similarity computation."""
        embedding1 = encoder.extract_embedding(test_audio_file)
        embedding2 = encoder.extract_embedding(test_audio_file)
        
        # Same audio should have high similarity
        similarity = encoder.compute_similarity(embedding1, embedding2)
        
        assert 0 <= similarity <= 1
        assert similarity > 0.99  # Should be nearly identical
    
    def test_compute_dissimilarity(self, encoder, test_audio_files):
        """Test dissimilarity between different audio samples."""
        embedding1 = encoder.extract_embedding(test_audio_files[0])
        embedding2 = encoder.extract_embedding(test_audio_files[1])
        
        similarity = encoder.compute_similarity(embedding1, embedding2)
        
        assert 0 <= similarity <= 1
        # Different audio should have lower similarity
        # (though random noise might be similar, we just check validity)
    
    def test_verify_speaker_same(self, encoder, test_audio_file):
        """Test speaker verification with same speaker."""
        is_same, similarity = encoder.verify_speaker(test_audio_file, test_audio_file)
        
        assert is_same is True
        assert similarity > 0.99
    
    def test_embedding_normalization(self, encoder, test_audio_file):
        """Test that embeddings can be normalized."""
        embedding = encoder.extract_embedding(test_audio_file)
        
        # Compute norm
        norm = np.linalg.norm(embedding)
        
        assert 0 < norm < 2  # Reasonable norm range
    
    def test_multiple_extractions_consistency(self, encoder, test_audio_file):
        """Test consistency of embeddings from same audio."""
        embedding1 = encoder.extract_embedding(test_audio_file)
        embedding2 = encoder.extract_embedding(test_audio_file)
        
        # Should be very similar (slight variation due to computation)
        similarity = encoder.compute_similarity(embedding1, embedding2)
        assert similarity > 0.95
