import numpy as np
import pytest

from ml.music_separation.preservation import MusicPreservationPipeline
from utils.audio import AudioProcessor


class TestMusicPreservationPipeline:
    """Tests for MusicPreservationPipeline."""

    @pytest.fixture
    def pipeline(self):
        """Create a preservation pipeline."""
        return MusicPreservationPipeline(
            music_preservation_ratio=0.95,
            voice_attenuation_db=-6.0,
        )

    def test_initialization(self, pipeline):
        """Test pipeline initialization."""
        assert pipeline.music_preservation_ratio == 0.95
        assert pipeline.voice_attenuation_db == -6.0

    def test_remix_basic(self, pipeline, sample_rate):
        """Test basic audio remixing."""
        duration = 1.0
        num_samples = int(sample_rate * duration)

        original_music = np.sin(2 * np.pi * 100 * np.linspace(0, 1, num_samples)) * 0.3
        dubbed_voice = np.sin(2 * np.pi * 400 * np.linspace(0, 1, num_samples)) * 0.25

        remixed = pipeline.remix(original_music, dubbed_voice, sample_rate)

        # Check output properties
        assert len(remixed) == len(original_music)
        assert remixed.dtype == np.float32
        assert np.all(np.abs(remixed) <= 1.0)
        assert not np.any(np.isnan(remixed))

    def test_remix_no_clipping(self, pipeline, sample_rate):
        """Test that remix doesn't cause clipping."""
        duration = 1.0
        num_samples = int(sample_rate * duration)

        original_music = np.ones(num_samples, dtype=np.float32) * 0.8
        dubbed_voice = np.ones(num_samples, dtype=np.float32) * 0.7

        remixed = pipeline.remix(original_music, dubbed_voice, sample_rate)
        assert np.all(np.abs(remixed) <= 1.0)

    def test_remix_different_lengths(self, pipeline, sample_rate):
        """Test remixing audio of different lengths."""
        original_music = np.ones(8000, dtype=np.float32) * 0.3
        dubbed_voice = np.ones(16000, dtype=np.float32) * 0.25

        remixed = pipeline.remix(original_music, dubbed_voice, sample_rate)
        assert len(remixed) == 8000  # Should match shorter audio

    def test_remix_with_separation(self, pipeline, sample_rate):
        """Test remixing using separated stems."""
        duration = 1.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, 1, num_samples)

        # Create synthetic mixed audio
        original_audio = (
            0.2 * np.sin(2 * np.pi * 100 * t) +  # drums
            0.15 * np.sin(2 * np.pi * 110 * t) +  # bass
            0.25 * np.sin(2 * np.pi * 400 * t) +  # vocals
            0.15 * np.sin(2 * np.pi * 250 * t)    # other
        )

        # Separated stems
        separated_stems = {
            "drums": 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32),
            "bass": 0.15 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
            "vocals": 0.25 * np.sin(2 * np.pi * 400 * t).astype(np.float32),
            "other": 0.15 * np.sin(2 * np.pi * 250 * t).astype(np.float32),
        }

        dubbed_voice = 0.2 * np.sin(2 * np.pi * 380 * t).astype(np.float32)

        remixed = pipeline.remix_with_separation(
            original_audio.astype(np.float32),
            dubbed_voice,
            separated_stems,
            sample_rate,
        )

        assert len(remixed) == num_samples
        assert remixed.dtype == np.float32
        assert np.all(np.abs(remixed) <= 1.0)

    def test_remix_with_preservation_matrix(self, pipeline, sample_rate):
        """Test remixing with different preservation settings."""
        duration = 1.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, 1, num_samples)

        original_audio = 0.3 * np.sin(2 * np.pi * 100 * t).astype(np.float32)
        dubbed_voice = 0.25 * np.sin(2 * np.pi * 400 * t).astype(np.float32)

        stems = {
            "drums": 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32),
            "bass": 0.15 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
            "vocals": 0.25 * np.sin(2 * np.pi * 400 * t).astype(np.float32),
            "other": 0.15 * np.sin(2 * np.pi * 250 * t).astype(np.float32),
        }

        # Test with all stems preserved
        remixed1 = pipeline.remix_with_separation(
            original_audio,
            dubbed_voice,
            stems,
            sample_rate,
            preserve_drums=True,
            preserve_bass=True,
            preserve_other=True,
        )

        # Test without drums
        remixed2 = pipeline.remix_with_separation(
            original_audio,
            dubbed_voice,
            stems,
            sample_rate,
            preserve_drums=False,
            preserve_bass=True,
            preserve_other=True,
        )

        # remixed1 should have more energy (contains more stems)
        assert np.mean(np.abs(remixed1)) > np.mean(np.abs(remixed2))

    def test_extract_music_only(self, pipeline, sample_rate):
        """Test extracting music without vocals."""
        duration = 1.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, 1, num_samples)

        stems = {
            "vocals": 0.25 * np.sin(2 * np.pi * 400 * t).astype(np.float32),
            "drums": 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32),
            "bass": 0.15 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
            "other": 0.15 * np.sin(2 * np.pi * 250 * t).astype(np.float32),
        }

        music_only = pipeline.extract_music_only(stems)

        assert len(music_only) == num_samples
        assert music_only.dtype == np.float32
        assert np.all(np.abs(music_only) <= 1.0)
        # Music only should have less energy than with vocals
        assert np.mean(np.abs(music_only)) < np.mean(
            np.abs(stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"])
        )

    def test_extract_music_only_partial(self, pipeline, sample_rate):
        """Test extracting music with selective stem inclusion."""
        duration = 1.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, 1, num_samples)

        stems = {
            "vocals": 0.25 * np.sin(2 * np.pi * 400 * t).astype(np.float32),
            "drums": 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32),
            "bass": 0.15 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
            "other": 0.15 * np.sin(2 * np.pi * 250 * t).astype(np.float32),
        }

        # Only drums and bass
        music_partial = pipeline.extract_music_only(
            stems,
            include_drums=True,
            include_bass=True,
            include_other=False,
        )

        assert len(music_partial) == num_samples

    def test_calculate_preservation_score(self, pipeline, sample_rate):
        """Test preservation score calculation."""
        duration = 1.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, 1, num_samples)

        original = (
            0.2 * np.sin(2 * np.pi * 100 * t) +
            0.15 * np.sin(2 * np.pi * 110 * t) +
            0.25 * np.sin(2 * np.pi * 400 * t) +
            0.15 * np.sin(2 * np.pi * 250 * t)
        ).astype(np.float32)

        # Perfect preservation: remix is very similar to original
        remixed_perfect = original.copy()

        stems = {
            "drums": 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32),
            "bass": 0.15 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
            "vocals": 0.25 * np.sin(2 * np.pi * 400 * t).astype(np.float32),
            "other": 0.15 * np.sin(2 * np.pi * 250 * t).astype(np.float32),
        }

        score = pipeline.calculate_preservation_score(
            original, remixed_perfect, stems
        )

        # Should be high for perfect preservation
        assert score > 0.9

    def test_normalization_flag(self, pipeline, sample_rate):
        """Test normalization behavior."""
        duration = 1.0
        num_samples = int(sample_rate * duration)

        original_music = np.ones(num_samples, dtype=np.float32) * 0.8
        dubbed_voice = np.ones(num_samples, dtype=np.float32) * 0.7

        # With normalization
        remixed_norm = pipeline.remix(
            original_music, dubbed_voice, sample_rate, normalize=True
        )

        # Without normalization
        remixed_no_norm = pipeline.remix(
            original_music, dubbed_voice, sample_rate, normalize=False
        )

        # Both should be clipped or normalized to [-1, 1]
        assert np.all(np.abs(remixed_norm) <= 1.0)
        assert np.all(np.abs(remixed_no_norm) <= 1.0)
