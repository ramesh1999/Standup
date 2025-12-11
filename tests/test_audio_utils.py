import numpy as np
import pytest

from utils.audio import AudioFormat, AudioMetadata, AudioProcessor


class TestAudioMetadata:
    """Tests for AudioMetadata."""

    def test_create_metadata(self):
        """Test creating audio metadata."""
        metadata = AudioMetadata(
            sample_rate=16000,
            duration_seconds=10.0,
            num_channels=2,
            num_samples=160000,
            format=AudioFormat.WAV,
        )

        assert metadata.sample_rate == 16000
        assert metadata.duration_seconds == 10.0
        assert metadata.num_channels == 2
        assert metadata.num_samples == 160000
        assert metadata.format == AudioFormat.WAV

    def test_metadata_validation(self):
        """Test metadata validation."""
        with pytest.raises(ValueError):
            AudioMetadata(
                sample_rate=-1,  # Invalid
                duration_seconds=10.0,
                num_channels=2,
                num_samples=160000,
            )

        with pytest.raises(ValueError):
            AudioMetadata(
                sample_rate=16000,
                duration_seconds=0,  # Invalid
                num_channels=2,
                num_samples=160000,
            )


class TestAudioProcessor:
    """Tests for AudioProcessor."""

    def test_to_torch_conversion(self, mono_audio):
        """Test numpy to torch conversion."""
        try:
            import torch

            tensor = AudioProcessor.to_torch(mono_audio)
            assert isinstance(tensor, torch.Tensor)
            assert tensor.dtype == torch.float32
            np.testing.assert_array_almost_equal(
                tensor.numpy(), mono_audio
            )
        except ImportError:
            pytest.skip("PyTorch not installed")

    def test_to_numpy_conversion(self, mono_audio):
        """Test torch to numpy conversion."""
        try:
            import torch

            tensor = torch.from_numpy(mono_audio)
            array = AudioProcessor.to_numpy(tensor)
            assert isinstance(array, np.ndarray)
            assert array.dtype == np.float32
            np.testing.assert_array_almost_equal(array, mono_audio)
        except ImportError:
            pytest.skip("PyTorch not installed")

    def test_resample(self, mono_audio):
        """Test audio resampling."""
        resampled = AudioProcessor.resample(mono_audio, 16000, 8000)
        expected_length = len(mono_audio) // 2
        assert len(resampled) == expected_length

    def test_resample_no_change(self, mono_audio):
        """Test resample with same sample rate."""
        resampled = AudioProcessor.resample(mono_audio, 16000, 16000)
        np.testing.assert_array_equal(resampled, mono_audio)

    def test_get_metadata(self, mono_audio, sample_rate):
        """Test getting audio metadata."""
        metadata = AudioProcessor.get_metadata(mono_audio, sample_rate)
        assert metadata.sample_rate == sample_rate
        assert metadata.num_channels == 1
        assert metadata.num_samples == len(mono_audio)
        assert metadata.duration_seconds == len(mono_audio) / sample_rate

    def test_get_metadata_stereo(self, stereo_audio, sample_rate):
        """Test getting stereo metadata."""
        metadata = AudioProcessor.get_metadata(stereo_audio, sample_rate)
        assert metadata.num_channels == 2
        assert metadata.num_samples == stereo_audio.shape[1]

    def test_mix_audio(self, mono_audio):
        """Test mixing audio."""
        mixed = AudioProcessor.mix_audio(mono_audio, mono_audio * 0.5)
        assert len(mixed) == len(mono_audio)
        assert not np.any(np.isnan(mixed))
        assert np.all(np.abs(mixed) <= 1.0)

    def test_mix_audio_different_lengths(self):
        """Test mixing audio of different lengths."""
        audio1 = np.ones(1000, dtype=np.float32) * 0.1
        audio2 = np.ones(2000, dtype=np.float32) * 0.1
        mixed = AudioProcessor.mix_audio(audio1, audio2)
        assert len(mixed) == 2000

    def test_mix_audio_clipping_prevention(self):
        """Test that mixing prevents clipping."""
        audio1 = np.ones(1000, dtype=np.float32) * 0.6
        audio2 = np.ones(1000, dtype=np.float32) * 0.6
        mixed = AudioProcessor.mix_audio(audio1, audio2)
        assert np.all(np.abs(mixed) <= 1.0)

    def test_normalize(self, mono_audio):
        """Test audio normalization."""
        normalized = AudioProcessor.normalize(mono_audio, target_db=-20.0)
        assert isinstance(normalized, np.ndarray)
        assert np.all(np.abs(normalized) <= 1.0)
        assert not np.any(np.isnan(normalized))

    def test_normalize_silence(self, silence):
        """Test normalizing silence."""
        normalized = AudioProcessor.normalize(silence)
        np.testing.assert_array_equal(normalized, silence)
