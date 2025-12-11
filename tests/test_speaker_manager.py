"""Tests for speaker manager module."""

import pytest
from voice_cloning.speaker_manager import SpeakerManager
from voice_cloning.models import Speaker


class TestSpeakerManager:
    """Test speaker manager functionality."""
    
    @pytest.fixture
    def manager(self, db_session):
        """Get speaker manager instance."""
        return SpeakerManager(db_session=db_session)
    
    def test_create_speaker(self, manager):
        """Test speaker creation."""
        speaker = manager.create_speaker(
            name="John Doe",
            language="en",
            gender="M",
            age=30
        )
        
        assert speaker.id is not None
        assert speaker.name == "John Doe"
        assert speaker.language == "en"
        assert speaker.gender == "M"
        assert speaker.age == 30
    
    def test_get_speaker(self, manager):
        """Test retrieving speaker by ID."""
        created = manager.create_speaker("Jane Doe")
        retrieved = manager.get_speaker(created.id)
        
        assert retrieved is not None
        assert retrieved.id == created.id
        assert retrieved.name == "Jane Doe"
    
    def test_get_speaker_by_name(self, manager):
        """Test retrieving speaker by name."""
        manager.create_speaker("Alice")
        speaker = manager.get_speaker_by_name("Alice")
        
        assert speaker is not None
        assert speaker.name == "Alice"
    
    def test_get_all_speakers(self, manager):
        """Test retrieving all speakers."""
        manager.create_speaker("Speaker1")
        manager.create_speaker("Speaker2")
        manager.create_speaker("Speaker3")
        
        speakers = manager.get_all_speakers()
        assert len(speakers) == 3
    
    def test_enroll_speaker(self, manager, test_audio_file):
        """Test speaker enrollment."""
        speaker = manager.create_speaker("Test Speaker")
        enrollment = manager.enroll_speaker(speaker.id, test_audio_file)
        
        assert enrollment.id is not None
        assert enrollment.speaker_id == speaker.id
        assert enrollment.audio_path == str(test_audio_file)
        assert enrollment.duration_seconds > 0
    
    def test_get_speaker_embeddings(self, manager, test_audio_file):
        """Test retrieving speaker embeddings."""
        speaker = manager.create_speaker("Speaker with embeddings")
        manager.enroll_speaker(speaker.id, test_audio_file)
        
        embeddings = manager.get_speaker_embeddings(speaker.id)
        
        assert len(embeddings) > 0
        assert embeddings[0].shape == (192,)
    
    def test_get_speaker_mean_embedding(self, manager, test_audio_files):
        """Test getting mean embedding for speaker."""
        speaker = manager.create_speaker("Speaker for mean embedding")
        
        # Enroll with multiple audio files
        for audio_file in test_audio_files[:2]:
            manager.enroll_speaker(speaker.id, audio_file)
        
        mean_embedding = manager.get_speaker_mean_embedding(speaker.id)
        
        assert mean_embedding.shape == (192,)
        # Check normalization
        norm = np.linalg.norm(mean_embedding)
        assert 0.99 < norm < 1.01  # Should be normalized
    
    def test_get_speaker_characteristics(self, manager, test_audio_file):
        """Test retrieving voice characteristics."""
        speaker = manager.create_speaker("Speaker with characteristics")
        manager.enroll_speaker(speaker.id, test_audio_file, analyze_characteristics=True)
        
        characteristics = manager.get_speaker_characteristics(speaker.id)
        
        assert isinstance(characteristics, dict)
        assert len(characteristics) > 0
        # Should have pitch analysis
        assert "mean_pitch_hz" in characteristics
    
    def test_verify_speaker_pair_same(self, manager, test_audio_file):
        """Test speaker verification with same speaker."""
        speaker1 = manager.create_speaker("Speaker A")
        manager.enroll_speaker(speaker1.id, test_audio_file)
        
        speaker2 = manager.create_speaker("Speaker B")
        manager.enroll_speaker(speaker2.id, test_audio_file)
        
        # Same audio should verify as same speaker
        is_same, similarity = manager.verify_speaker_pair(speaker1.id, speaker2.id)
        
        assert is_same is True
        assert similarity > 0.9
    
    def test_delete_speaker(self, manager):
        """Test speaker deletion."""
        speaker = manager.create_speaker("Speaker to delete")
        speaker_id = speaker.id
        
        # Verify speaker exists
        assert manager.get_speaker(speaker_id) is not None
        
        # Delete speaker
        result = manager.delete_speaker(speaker_id)
        assert result is True
        
        # Verify speaker is deleted
        assert manager.get_speaker(speaker_id) is None
    
    def test_multiple_speakers_consistency(self, manager, test_audio_files):
        """Test consistency of embeddings across multiple speakers."""
        speakers = []
        for i, audio_file in enumerate(test_audio_files[:3]):
            speaker = manager.create_speaker(f"Speaker_{i}")
            manager.enroll_speaker(speaker.id, audio_file)
            speakers.append(speaker)
        
        # Get mean embeddings
        embeddings = []
        for speaker in speakers:
            mean_emb = manager.get_speaker_mean_embedding(speaker.id)
            embeddings.append(mean_emb)
        
        # Compute similarities
        import numpy as np
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = manager.encoder.compute_similarity(embeddings[i], embeddings[j])
                similarities.append(sim)
        
        # Average similarity between different speakers should be lower
        avg_sim = np.mean(similarities)
        assert 0 <= avg_sim <= 1


# Import numpy for tests
import numpy as np
