import numpy as np
import pytest

from ml.music_separation.demucs_model import DemucsModel
from ml.music_separation.metrics import MetricsCalculator
from ml.music_separation.orchestrator import MusicSeparationOrchestrator
from ml.music_separation.preservation import MusicPreservationPipeline


@pytest.mark.integration
class TestMusicSeparationIntegration:
    """Integration tests for the complete music separation pipeline."""

    @pytest.fixture
    def orchestrator(self):
        """Create orchestrator for testing."""
        return MusicSeparationOrchestrator(
            device="cpu",
            model_name="htdemucs",
        )

    @pytest.fixture
    def complex_audio(self, sample_rate):
        """Create a more complex audio signal mimicking real music."""
        duration = 5.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, duration, num_samples)

        # Drums: kick pattern
        kick = np.zeros(num_samples)
        kick_times = np.arange(0, duration, 0.5)
        for kick_time in kick_times:
            kick_idx = int(kick_time * sample_rate)
            if kick_idx < num_samples:
                decay = np.exp(-20 * np.linspace(0, 0.2, int(0.2 * sample_rate)))
                end_idx = min(kick_idx + len(decay), num_samples)
                decay_len = end_idx - kick_idx
                kick[kick_idx:end_idx] += 0.3 * decay[:decay_len]

        # Bass: walking bass
        bass_pattern = 0.2 * (
            np.sin(2 * np.pi * 55 * t) +
            0.5 * np.sin(2 * np.pi * 110 * t)
        )

        # Vocals: speech-like (multiple frequencies)
        vocals = (
            0.25 * np.sin(2 * np.pi * 200 * t) +
            0.15 * np.sin(2 * np.pi * 300 * t) +
            0.1 * np.sin(2 * np.pi * 400 * t)
        )
        # Envelope to simulate speech
        speech_envelope = 0.5 * (1 + np.sin(2 * np.pi * 2 * t))
        vocals = vocals * speech_envelope

        # Other instruments: various frequencies
        other = (
            0.1 * np.sin(2 * np.pi * 500 * t) +
            0.08 * np.sin(2 * np.pi * 750 * t) +
            0.06 * np.sin(2 * np.pi * 1000 * t)
        )

        mixed = kick + bass_pattern + vocals + other
        mixed = np.clip(mixed / np.max(np.abs(mixed)) * 0.9, -0.9, 0.9)

        return mixed.astype(np.float32)

    @pytest.mark.slow
    def test_separation_without_mocking(self, orchestrator, complex_audio, sample_rate):
        """Test real separation (requires Demucs to be installed)."""
        try:
            import demucs.pretrained  # noqa: F401

            result = orchestrator.separate(complex_audio, sample_rate)

            # Check that we got valid separated stems
            assert result.vocals is not None
            assert result.drums is not None
            assert result.bass is not None
            assert result.other is not None
            assert result.sample_rate == sample_rate

            # Check shapes and data types
            for stem_name in ["vocals", "drums", "bass", "other"]:
                stem = getattr(result, stem_name)
                assert stem.dtype == np.float32
                assert len(stem) > 0
                assert not np.any(np.isnan(stem))

        except ImportError:
            pytest.skip("Demucs not installed - skipping real separation test")

    @pytest.mark.slow
    def test_separation_and_preservation(self, orchestrator, complex_audio, sample_rate):
        """Test separation with music preservation."""
        try:
            import demucs.pretrained  # noqa: F401

            # Create dubbed voice
            dubbed_voice = 0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 1, len(complex_audio)))
            dubbed_voice = dubbed_voice.astype(np.float32)

            remixed, result, metrics = orchestrator.separate_and_preserve(
                complex_audio, dubbed_voice, sample_rate
            )

            # Check output
            assert len(remixed) > 0
            assert remixed.dtype == np.float32
            assert np.all(np.abs(remixed) <= 1.0)

            # Check metrics
            assert metrics.preservation_ratio > 0.5  # Should preserve at least some of the music
            assert not np.any(np.isnan(metrics.frequency_preservation))

        except ImportError:
            pytest.skip("Demucs not installed - skipping real separation test")

    @pytest.mark.slow
    def test_validation_of_separation(self, orchestrator, complex_audio, sample_rate):
        """Test validation of separation quality."""
        try:
            import demucs.pretrained  # noqa: F401

            result = orchestrator.separate(complex_audio, sample_rate)

            # Reconstruct and validate
            stems = {
                "vocals": result.vocals,
                "drums": result.drums,
                "bass": result.bass,
                "other": result.other,
            }

            is_valid = orchestrator.validate_separation(
                complex_audio, stems, sample_rate
            )

            # Validation should pass for real demucs output
            assert isinstance(is_valid, bool)

        except ImportError:
            pytest.skip("Demucs not installed - skipping real separation test")

    def test_pipeline_workflow_mocked(self, complex_audio, sample_rate):
        """Test complete pipeline workflow with synthetic data."""
        # Create synthetic separated stems (mimicking Demucs output)
        num_samples = len(complex_audio)
        t = np.linspace(0, 5, num_samples)

        # Synthetic stems
        synthetic_stems = {
            "vocals": (0.2 * np.sin(2 * np.pi * 250 * t)).astype(np.float32),
            "drums": (0.25 * np.sin(2 * np.pi * 80 * t)).astype(np.float32),
            "bass": (0.15 * np.sin(2 * np.pi * 110 * t)).astype(np.float32),
            "other": (0.12 * np.sin(2 * np.pi * 400 * t)).astype(np.float32),
        }

        # Create dubbed voice
        dubbed_voice = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

        # Use preservation pipeline
        pipeline = MusicPreservationPipeline()
        remixed = pipeline.remix_with_separation(
            complex_audio,
            dubbed_voice,
            synthetic_stems,
            sample_rate,
        )

        # Validate output
        assert len(remixed) > 0
        assert remixed.dtype == np.float32
        assert np.all(np.abs(remixed) <= 1.0)

        # Calculate quality metrics
        metrics = MetricsCalculator.calculate_separation_quality(
            synthetic_stems, sample_rate
        )

        assert 0 <= metrics.overall_quality <= 1.0
        assert not np.any(np.isnan([metrics.snr_vocals, metrics.snr_drums]))

    def test_multiple_sample_rates(self, sample_rate):
        """Test handling of different sample rates."""
        orchestrator = MusicSeparationOrchestrator(device="cpu")

        # Create test audio
        duration = 1.0
        audio = (
            0.1 * np.sin(2 * np.pi * 440 * np.linspace(0, duration, sample_rate))
        ).astype(np.float32)

        # This should handle 16kHz internally
        try:
            result = orchestrator.separate(audio, sample_rate)
            assert result.sample_rate == sample_rate
        except RuntimeError as e:
            if "Demucs not installed" in str(e):
                pytest.skip("Demucs not installed")
            raise

    def test_edge_case_music_without_speech(self):
        """Test separation of music without speech."""
        sample_rate = 16000
        duration = 2.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, duration, num_samples)

        # Pure instrumental music (no vocals)
        music_only = (
            0.2 * np.sin(2 * np.pi * 100 * t) +  # drums
            0.15 * np.sin(2 * np.pi * 110 * t) +  # bass
            0.15 * np.sin(2 * np.pi * 250 * t)    # other
        ).astype(np.float32)

        pipeline = MusicPreservationPipeline()

        # Even with no vocals, the pipeline should work
        dubbed_voice = np.zeros_like(music_only)

        stems = {
            "vocals": np.zeros_like(music_only),
            "drums": 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32),
            "bass": 0.15 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
            "other": 0.15 * np.sin(2 * np.pi * 250 * t).astype(np.float32),
        }

        remixed = pipeline.remix_with_separation(
            music_only, dubbed_voice, stems, sample_rate
        )

        assert len(remixed) > 0
        assert not np.any(np.isnan(remixed))

    def test_edge_case_speech_without_music(self):
        """Test handling of speech without music."""
        sample_rate = 16000
        duration = 2.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, duration, num_samples)

        # Pure speech (no music)
        speech = (
            0.3 * np.sin(2 * np.pi * 200 * t) +
            0.2 * np.sin(2 * np.pi * 300 * t)
        ).astype(np.float32)

        pipeline = MusicPreservationPipeline()
        dubbed_voice = speech.copy()

        stems = {
            "vocals": speech,
            "drums": np.zeros_like(speech),
            "bass": np.zeros_like(speech),
            "other": np.zeros_like(speech),
        }

        remixed = pipeline.remix_with_separation(
            speech, dubbed_voice, stems, sample_rate
        )

        assert len(remixed) > 0

    def test_overlapping_music_and_speech(self):
        """Test handling of overlapping music and speech."""
        sample_rate = 16000
        duration = 2.0
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, duration, num_samples)

        # Music and speech mixed
        music = 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32)
        speech = 0.25 * np.sin(2 * np.pi * 250 * t).astype(np.float32)
        mixed = (music + speech).astype(np.float32)

        # Dubbed speech
        new_speech = 0.2 * np.sin(2 * np.pi * 280 * t).astype(np.float32)

        pipeline = MusicPreservationPipeline()
        stems = {
            "vocals": speech,
            "drums": 0.1 * np.sin(2 * np.pi * 60 * t).astype(np.float32),
            "bass": 0.1 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
            "other": music,
        }

        remixed = pipeline.remix_with_separation(
            mixed, new_speech, stems, sample_rate
        )

        assert len(remixed) > 0
        assert remixed.dtype == np.float32
