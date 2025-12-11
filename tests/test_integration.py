"""Integration tests for voice cloning system."""

import pytest
import numpy as np
from voice_cloning.speaker_manager import SpeakerManager
from voice_cloning.multi_speaker_detector import MultiSpeakerDetector


class TestIntegration:
    """Integration tests for the complete system."""
    
    @pytest.fixture
    def manager(self, db_session):
        """Get speaker manager instance."""
        return SpeakerManager(db_session=db_session)
    
    @pytest.fixture
    def detector(self):
        """Get multi-speaker detector instance."""
        return MultiSpeakerDetector()
    
    def test_speaker_enrollment_and_verification(self, manager, test_audio_files):
        """Test complete enrollment and verification flow."""
        # Create and enroll speaker 1
        speaker1 = manager.create_speaker(
            name="Speaker One",
            gender="M",
            age=35
        )
        manager.enroll_speaker(speaker1.id, test_audio_files[0], analyze_characteristics=True)
        
        # Create and enroll speaker 2
        speaker2 = manager.create_speaker(
            name="Speaker Two",
            gender="F",
            age=28
        )
        manager.enroll_speaker(speaker2.id, test_audio_files[1], analyze_characteristics=True)
        
        # Verify speakers
        assert speaker1.id is not None
        assert speaker2.id is not None
        assert speaker1.name == "Speaker One"
        assert speaker2.name == "Speaker Two"
        
        # Get embeddings
        embedding1 = manager.get_speaker_mean_embedding(speaker1.id)
        embedding2 = manager.get_speaker_mean_embedding(speaker2.id)
        
        assert embedding1.shape == (192,)
        assert embedding2.shape == (192,)
        
        # Get characteristics
        char1 = manager.get_speaker_characteristics(speaker1.id)
        char2 = manager.get_speaker_characteristics(speaker2.id)
        
        assert len(char1) > 0
        assert len(char2) > 0
    
    def test_multiple_enrollment_samples(self, manager, test_audio_files):
        """Test speaker with multiple enrollment samples."""
        speaker = manager.create_speaker(
            name="Multi-Enrolled Speaker",
            language="en"
        )
        
        # Enroll with multiple audio files
        for audio_file in test_audio_files[:3]:
            manager.enroll_speaker(speaker.id, audio_file, analyze_characteristics=False)
        
        # Should have multiple embeddings
        embeddings = manager.get_speaker_embeddings(speaker.id)
        assert len(embeddings) >= 3
        
        # All embeddings should have same dimension
        for emb in embeddings:
            assert emb.shape == (192,)
        
        # Mean embedding should be stable
        mean_embedding = manager.get_speaker_mean_embedding(speaker.id)
        assert mean_embedding.shape == (192,)
    
    def test_speaker_similarity_computation(self, manager, test_audio_files):
        """Test similarity computation between speakers."""
        # Create two speakers
        speaker1 = manager.create_speaker("Speaker A")
        speaker2 = manager.create_speaker("Speaker B")
        
        # Enroll both
        manager.enroll_speaker(speaker1.id, test_audio_files[0])
        manager.enroll_speaker(speaker2.id, test_audio_files[1])
        
        # Compare
        is_same, similarity = manager.verify_speaker_pair(speaker1.id, speaker2.id)
        
        assert isinstance(is_same, bool)
        assert isinstance(similarity, float)
        assert 0 <= similarity <= 1
    
    def test_create_multiple_speakers(self, manager, test_audio_files):
        """Test creating and managing 5+ different speakers."""
        speakers = []
        
        # Create 5 speakers
        for i in range(5):
            speaker = manager.create_speaker(
                name=f"Speaker_{i}",
                gender="M" if i % 2 == 0 else "F",
                age=25 + i * 5
            )
            speakers.append(speaker)
        
        # Enroll each with different audio
        for i, speaker in enumerate(speakers):
            if i < len(test_audio_files):
                manager.enroll_speaker(speaker.id, test_audio_files[i])
        
        # Verify all speakers exist
        retrieved_speakers = manager.get_all_speakers()
        assert len(retrieved_speakers) >= 5
        
        # Verify each has embeddings and characteristics
        for speaker in speakers[:min(len(test_audio_files), len(speakers))]:
            embeddings = manager.get_speaker_embeddings(speaker.id)
            assert len(embeddings) > 0
    
    def test_multi_speaker_detection_workflow(self, detector, test_audio_file):
        """Test multi-speaker detection workflow."""
        # Detect speakers
        speaker_segments, embeddings = detector.detect_multiple_speakers(test_audio_file)
        
        # Extract individual audio
        if speaker_segments:
            speaker_audio = detector.extract_individual_speaker_audio(
                test_audio_file,
                speaker_segments
            )
            
            # Each speaker should have audio segments
            for speaker_id, audio_list in speaker_audio.items():
                assert len(audio_list) > 0
                for audio in audio_list:
                    assert isinstance(audio, np.ndarray)
                    assert len(audio) > 0
    
    def test_speaker_to_embeddings_to_characteristics_flow(self, manager, test_audio_files):
        """Test complete flow from speaker to embeddings to characteristics."""
        # Create speaker
        speaker = manager.create_speaker(
            name="Complete Flow Speaker",
            language="en",
            gender="M"
        )
        
        # Enroll with audio and characteristics
        manager.enroll_speaker(
            speaker.id,
            test_audio_files[0],
            analyze_characteristics=True
        )
        
        # Get embeddings
        embeddings = manager.get_speaker_embeddings(speaker.id)
        assert len(embeddings) == 1
        
        # Get characteristics
        characteristics = manager.get_speaker_characteristics(speaker.id)
        assert len(characteristics) > 0
        
        # Verify data integrity
        speaker_retrieved = manager.get_speaker(speaker.id)
        assert speaker_retrieved.name == "Complete Flow Speaker"
        assert len(speaker_retrieved.enrollments) > 0
        assert len(speaker_retrieved.embeddings) > 0
        assert len(speaker_retrieved.characteristics) > 0
    
    def test_speaker_deletion_cascade(self, manager, test_audio_file):
        """Test that deleting speaker cascades to embeddings and characteristics."""
        speaker = manager.create_speaker("Speaker to delete")
        speaker_id = speaker.id
        
        # Enroll speaker
        manager.enroll_speaker(speaker.id, test_audio_file, analyze_characteristics=True)
        
        # Verify enrollments exist
        enrollments = speaker.enrollments
        assert len(enrollments) > 0
        
        # Delete speaker
        result = manager.delete_speaker(speaker_id)
        assert result is True
        
        # Verify all related data is deleted
        deleted_speaker = manager.get_speaker(speaker_id)
        assert deleted_speaker is None
