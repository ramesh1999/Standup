import numpy as np
import pytest

from ml.music_separation.metrics import (
    ArtifactType,
    MetricsCalculator,
    MusicPreservationMetrics,
    SeparationQualityMetrics,
)


class TestMusicPreservationMetrics:
    """Tests for MusicPreservationMetrics."""

    def test_create_valid_metrics(self):
        """Test creating valid metrics."""
        metrics = MusicPreservationMetrics(
            preservation_ratio=0.99,
            frequency_preservation=0.98,
            dynamic_preservation=0.97,
            artifact_detected=False,
            artifact_types=[],
            volume_balance_score=0.95,
            timbre_similarity=0.96,
            frequency_noise_floor=-40.0,
        )

        assert metrics.preservation_ratio == 0.99
        assert metrics.frequency_preservation == 0.98
        assert not metrics.artifact_detected

    def test_invalid_preservation_ratio(self):
        """Test validation of preservation ratio."""
        with pytest.raises(ValueError):
            MusicPreservationMetrics(
                preservation_ratio=1.5,  # Invalid
                frequency_preservation=0.98,
                dynamic_preservation=0.97,
                artifact_detected=False,
                artifact_types=[],
                volume_balance_score=0.95,
                timbre_similarity=0.96,
                frequency_noise_floor=-40.0,
            )

    def test_is_acceptable(self):
        """Test acceptance criteria."""
        # Good metrics
        metrics = MusicPreservationMetrics(
            preservation_ratio=0.99,
            frequency_preservation=0.98,
            dynamic_preservation=0.97,
            artifact_detected=False,
            artifact_types=[],
            volume_balance_score=0.95,
            timbre_similarity=0.96,
            frequency_noise_floor=-40.0,
        )

        assert metrics.is_acceptable(min_preservation=0.99)

    def test_is_not_acceptable_low_preservation(self):
        """Test rejection for low preservation."""
        metrics = MusicPreservationMetrics(
            preservation_ratio=0.90,
            frequency_preservation=0.98,
            dynamic_preservation=0.97,
            artifact_detected=False,
            artifact_types=[],
            volume_balance_score=0.95,
            timbre_similarity=0.96,
            frequency_noise_floor=-40.0,
        )

        assert not metrics.is_acceptable(min_preservation=0.99)

    def test_is_not_acceptable_with_artifacts(self):
        """Test rejection with artifacts."""
        metrics = MusicPreservationMetrics(
            preservation_ratio=0.99,
            frequency_preservation=0.98,
            dynamic_preservation=0.97,
            artifact_detected=True,
            artifact_types=[ArtifactType.CLIPPING],
            volume_balance_score=0.95,
            timbre_similarity=0.96,
            frequency_noise_floor=-40.0,
        )

        assert not metrics.is_acceptable(no_artifacts=True)


class TestSeparationQualityMetrics:
    """Tests for SeparationQualityMetrics."""

    def test_create_valid_metrics(self):
        """Test creating valid metrics."""
        metrics = SeparationQualityMetrics(
            overall_quality=0.90,
            snr_vocals=25.0,
            snr_drums=20.0,
            snr_bass=22.0,
            snr_other=18.0,
            avg_snr=21.25,
            leakage_from_other=0.05,
            separation_cleanness=0.95,
            silenced_areas_quality=0.90,
            artifacts_present=False,
            artifact_types=[],
        )

        assert metrics.overall_quality == 0.90
        assert metrics.avg_snr == 21.25

    def test_is_acceptable(self):
        """Test acceptance criteria."""
        metrics = SeparationQualityMetrics(
            overall_quality=0.90,
            snr_vocals=25.0,
            snr_drums=20.0,
            snr_bass=22.0,
            snr_other=18.0,
            avg_snr=21.25,
            leakage_from_other=0.05,
            separation_cleanness=0.95,
            silenced_areas_quality=0.90,
            artifacts_present=False,
            artifact_types=[],
        )

        assert metrics.is_acceptable(min_quality=0.85)

    def test_is_not_acceptable_low_quality(self):
        """Test rejection for low quality."""
        metrics = SeparationQualityMetrics(
            overall_quality=0.70,
            snr_vocals=15.0,
            snr_drums=12.0,
            snr_bass=14.0,
            snr_other=10.0,
            avg_snr=12.75,
            leakage_from_other=0.15,
            separation_cleanness=0.80,
            silenced_areas_quality=0.75,
            artifacts_present=True,
            artifact_types=[ArtifactType.NOISE],
        )

        assert not metrics.is_acceptable(min_quality=0.85)


class TestMetricsCalculator:
    """Tests for MetricsCalculator."""

    def test_detect_clipping(self):
        """Test clipping detection."""
        original = np.ones(1000, dtype=np.float32) * 0.9
        preserved = np.ones(1000, dtype=np.float32) * 1.2  # Clipped
        artifacts, types = MetricsCalculator._detect_artifacts(original, preserved)
        assert artifacts
        assert ArtifactType.CLIPPING in types

    def test_detect_no_artifacts(self):
        """Test clean audio detection."""
        original = np.ones(1000, dtype=np.float32) * 0.5
        preserved = np.ones(1000, dtype=np.float32) * 0.5
        artifacts, types = MetricsCalculator._detect_artifacts(original, preserved)
        assert not artifacts

    def test_calculate_music_preservation(self, mixed_audio, sample_rate):
        """Test music preservation metrics calculation."""
        # Preserved should be very similar to original
        preserved = mixed_audio + np.random.randn(len(mixed_audio)) * 0.01
        metrics = MetricsCalculator.calculate_music_preservation(
            mixed_audio, preserved, sample_rate
        )

        assert isinstance(metrics, MusicPreservationMetrics)
        assert metrics.preservation_ratio > 0.95
        assert not metrics.artifact_detected

    def test_calculate_separation_quality(self, sample_rate):
        """Test separation quality calculation."""
        # Create synthetic separated stems
        duration = 1.0
        num_samples = int(sample_rate * duration)
        stems = {
            "vocals": np.random.randn(num_samples) * 0.2,
            "drums": np.random.randn(num_samples) * 0.15,
            "bass": np.random.randn(num_samples) * 0.1,
            "other": np.random.randn(num_samples) * 0.12,
        }

        metrics = MetricsCalculator.calculate_separation_quality(stems, sample_rate)

        assert isinstance(metrics, SeparationQualityMetrics)
        assert 0 <= metrics.overall_quality <= 1.0
        assert 0 <= metrics.separation_cleanness <= 1.0

    def test_calculate_volume_balance_perfect(self):
        """Test volume balance for identical audio."""
        audio = np.random.randn(1000).astype(np.float32)
        score = MetricsCalculator._calculate_volume_balance(audio, audio)
        assert score == 1.0

    def test_calculate_volume_balance_different(self):
        """Test volume balance for different volumes."""
        audio1 = np.ones(1000, dtype=np.float32) * 0.5
        audio2 = np.ones(1000, dtype=np.float32) * 1.0
        score = MetricsCalculator._calculate_volume_balance(audio1, audio2)
        assert 0 <= score < 1.0

    def test_calculate_frequency_preservation(self):
        """Test frequency preservation calculation."""
        original = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        preserved = original + np.random.randn(len(original)) * 0.01
        freq_preservation = MetricsCalculator._calculate_frequency_preservation(
            original, preserved
        )
        assert 0 <= freq_preservation <= 1.0
        assert freq_preservation > 0.9

    def test_calculate_dynamic_preservation(self):
        """Test dynamic preservation calculation."""
        t = np.linspace(0, 2, 32000)
        # Modulated signal (varying amplitude)
        envelope = 1 + 0.5 * np.sin(2 * np.pi * 2 * t)
        original = envelope * np.sin(2 * np.pi * 440 * t)
        preserved = original + np.random.randn(len(original)) * 0.01
        dynamic_pres = MetricsCalculator._calculate_dynamic_preservation(
            original, preserved
        )
        assert 0 <= dynamic_pres <= 1.0
        assert dynamic_pres > 0.85

    def test_calculate_noise_floor(self, white_noise):
        """Test noise floor calculation."""
        noise_floor = MetricsCalculator._calculate_noise_floor(white_noise)
        # Noise floor should be in dB scale
        assert -100 <= noise_floor <= -20
