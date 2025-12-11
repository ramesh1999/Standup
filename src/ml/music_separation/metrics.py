from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import structlog
from scipy import signal
from scipy.fftpack import fft

logger = structlog.get_logger()


class ArtifactType(str, Enum):
    """Types of audio artifacts detected."""

    CLIPPING = "clipping"
    NOISE = "noise"
    PHASING = "phasing"
    ALIASING = "aliasing"


@dataclass
class MusicPreservationMetrics:
    """Metrics measuring music preservation quality."""

    preservation_ratio: float
    frequency_preservation: float
    dynamic_preservation: float
    artifact_detected: bool
    artifact_types: list[ArtifactType]
    volume_balance_score: float
    timbre_similarity: float
    frequency_noise_floor: float

    def __post_init__(self):
        """Validate metrics."""
        if not 0 <= self.preservation_ratio <= 1.0:
            raise ValueError("preservation_ratio must be between 0 and 1")
        if not 0 <= self.frequency_preservation <= 1.0:
            raise ValueError("frequency_preservation must be between 0 and 1")
        if not 0 <= self.dynamic_preservation <= 1.0:
            raise ValueError("dynamic_preservation must be between 0 and 1")
        if not 0 <= self.volume_balance_score <= 1.0:
            raise ValueError("volume_balance_score must be between 0 and 1")
        if not 0 <= self.timbre_similarity <= 1.0:
            raise ValueError("timbre_similarity must be between 0 and 1")

    def is_acceptable(
        self,
        min_preservation: float = 0.99,
        no_artifacts: bool = True,
    ) -> bool:
        """
        Check if metrics meet acceptance criteria.

        Args:
            min_preservation: Minimum acceptable preservation ratio
            no_artifacts: Whether any artifacts are acceptable

        Returns:
            True if metrics meet criteria
        """
        if self.preservation_ratio < min_preservation:
            return False
        if no_artifacts and self.artifact_detected:
            return False
        return True


@dataclass
class SeparationQualityMetrics:
    """Metrics measuring separation quality."""

    overall_quality: float
    snr_vocals: float  # Signal-to-noise ratio for vocals
    snr_drums: float
    snr_bass: float
    snr_other: float
    avg_snr: float
    leakage_from_other: float
    separation_cleanness: float
    silenced_areas_quality: float
    artifacts_present: bool
    artifact_types: list[ArtifactType]

    def __post_init__(self):
        """Validate metrics."""
        if not 0 <= self.overall_quality <= 1.0:
            raise ValueError("overall_quality must be between 0 and 1")
        if not 0 <= self.leakage_from_other <= 1.0:
            raise ValueError("leakage_from_other must be between 0 and 1")
        if not 0 <= self.separation_cleanness <= 1.0:
            raise ValueError("separation_cleanness must be between 0 and 1")
        if not 0 <= self.silenced_areas_quality <= 1.0:
            raise ValueError("silenced_areas_quality must be between 0 and 1")

    def is_acceptable(self, min_quality: float = 0.85) -> bool:
        """
        Check if separation meets quality criteria.

        Args:
            min_quality: Minimum acceptable overall quality

        Returns:
            True if quality is acceptable
        """
        return self.overall_quality >= min_quality


class MetricsCalculator:
    """Calculates audio quality and separation metrics."""

    @staticmethod
    def calculate_music_preservation(
        original: np.ndarray,
        preserved: np.ndarray,
        sample_rate: int,
    ) -> MusicPreservationMetrics:
        """
        Calculate music preservation metrics by comparing original and preserved audio.

        Args:
            original: Original audio
            preserved: Preserved audio (should be very similar to original)
            sample_rate: Sample rate in Hz

        Returns:
            MusicPreservationMetrics object
        """
        # Ensure same length
        min_len = min(len(original), len(preserved))
        original = original[:min_len]
        preserved = preserved[:min_len]

        # Calculate preservation ratio using cosine similarity
        preservation_ratio = float(
            np.dot(original, preserved)
            / (np.linalg.norm(original) * np.linalg.norm(preserved) + 1e-8)
        )
        preservation_ratio = max(0.0, min(1.0, preservation_ratio))

        # Calculate frequency preservation using FFT
        freq_preservation = MetricsCalculator._calculate_frequency_preservation(
            original, preserved
        )

        # Calculate dynamic preservation using RMS envelopes
        dynamic_preservation = MetricsCalculator._calculate_dynamic_preservation(
            original, preserved
        )

        # Detect artifacts
        artifacts, artifact_types = MetricsCalculator._detect_artifacts(
            original, preserved
        )

        # Calculate volume balance score
        volume_score = MetricsCalculator._calculate_volume_balance(
            original, preserved
        )

        # Calculate timbre similarity
        timbre_sim = MetricsCalculator._calculate_timbre_similarity(
            original, preserved, sample_rate
        )

        # Calculate noise floor
        noise_floor = MetricsCalculator._calculate_noise_floor(preserved)

        logger.info(
            "music_preservation_metrics_calculated",
            preservation_ratio=preservation_ratio,
            frequency_preservation=freq_preservation,
            dynamic_preservation=dynamic_preservation,
            artifacts_detected=artifacts,
            volume_balance=volume_score,
        )

        return MusicPreservationMetrics(
            preservation_ratio=preservation_ratio,
            frequency_preservation=freq_preservation,
            dynamic_preservation=dynamic_preservation,
            artifact_detected=artifacts,
            artifact_types=artifact_types,
            volume_balance_score=volume_score,
            timbre_similarity=timbre_sim,
            frequency_noise_floor=noise_floor,
        )

    @staticmethod
    def calculate_separation_quality(
        separated_stems: dict[str, np.ndarray],
        sample_rate: int,
        original_audio: Optional[np.ndarray] = None,
    ) -> SeparationQualityMetrics:
        """
        Calculate separation quality metrics.

        Args:
            separated_stems: Dictionary of separated stems (vocals, drums, bass, other)
            sample_rate: Sample rate in Hz
            original_audio: Original mixed audio (optional, for reference)

        Returns:
            SeparationQualityMetrics object
        """
        required_stems = ["vocals", "drums", "bass", "other"]
        for stem in required_stems:
            if stem not in separated_stems:
                raise ValueError(f"Missing required stem: {stem}")

        # If original is provided, calculate SNR
        if original_audio is not None:
            snr_dict = MetricsCalculator._calculate_snr_per_stem(
                separated_stems, original_audio
            )
        else:
            snr_dict = {
                "vocals": 0.0,
                "drums": 0.0,
                "bass": 0.0,
                "other": 0.0,
            }

        # Calculate average SNR
        avg_snr = float(np.mean(list(snr_dict.values())))

        # Calculate leakage from other stems to vocals
        leakage = MetricsCalculator._calculate_stem_leakage(separated_stems)

        # Calculate separation cleanness
        cleanness = MetricsCalculator._calculate_separation_cleanness(separated_stems)

        # Check silenced areas quality
        silenced_quality = MetricsCalculator._calculate_silenced_areas_quality(
            separated_stems
        )

        # Detect artifacts
        artifacts = False
        artifact_types = []
        for stem_name, stem_audio in separated_stems.items():
            has_artifacts, types = MetricsCalculator._detect_artifacts_in_stem(
                stem_audio
            )
            if has_artifacts:
                artifacts = True
                artifact_types.extend(types)

        # Calculate overall quality
        overall_quality = float(
            (
                cleanness * 0.4
                + (1.0 - leakage) * 0.3
                + silenced_quality * 0.2
                + min(avg_snr / 30.0, 1.0) * 0.1
            )
        )

        logger.info(
            "separation_quality_metrics_calculated",
            overall_quality=overall_quality,
            avg_snr=avg_snr,
            leakage=leakage,
            cleanness=cleanness,
        )

        return SeparationQualityMetrics(
            overall_quality=overall_quality,
            snr_vocals=snr_dict["vocals"],
            snr_drums=snr_dict["drums"],
            snr_bass=snr_dict["bass"],
            snr_other=snr_dict["other"],
            avg_snr=avg_snr,
            leakage_from_other=leakage,
            separation_cleanness=cleanness,
            silenced_areas_quality=silenced_quality,
            artifacts_present=artifacts,
            artifact_types=artifact_types,
        )

    @staticmethod
    def _calculate_frequency_preservation(
        original: np.ndarray,
        preserved: np.ndarray,
    ) -> float:
        """Calculate frequency domain preservation ratio."""
        # Use FFT to compare frequency content
        orig_fft = np.abs(fft(original))
        pres_fft = np.abs(fft(preserved))

        # Normalize
        orig_fft = orig_fft / (np.max(orig_fft) + 1e-8)
        pres_fft = pres_fft / (np.max(pres_fft) + 1e-8)

        # Calculate correlation
        correlation = float(np.corrcoef(orig_fft, pres_fft)[0, 1])
        return max(0.0, min(1.0, correlation))

    @staticmethod
    def _calculate_dynamic_preservation(
        original: np.ndarray,
        preserved: np.ndarray,
    ) -> float:
        """Calculate dynamic range preservation."""
        # Calculate RMS envelope
        window_size = 2048
        orig_envelope = MetricsCalculator._calculate_rms_envelope(
            original, window_size
        )
        pres_envelope = MetricsCalculator._calculate_rms_envelope(
            preserved, window_size
        )

        # Calculate correlation
        correlation = float(np.corrcoef(orig_envelope, pres_envelope)[0, 1])
        return max(0.0, min(1.0, correlation))

    @staticmethod
    def _calculate_rms_envelope(
        audio: np.ndarray,
        window_size: int,
    ) -> np.ndarray:
        """Calculate RMS envelope of audio."""
        envelope = []
        for i in range(0, len(audio) - window_size, window_size // 2):
            window = audio[i : i + window_size]
            rms = np.sqrt(np.mean(window**2))
            envelope.append(rms)
        return np.array(envelope)

    @staticmethod
    def _detect_artifacts(
        original: np.ndarray,
        preserved: np.ndarray,
    ) -> tuple[bool, list[ArtifactType]]:
        """Detect artifacts by comparing original and preserved audio."""
        artifact_types = []

        # Check for clipping
        if np.any(np.abs(preserved) > 1.0):
            artifact_types.append(ArtifactType.CLIPPING)

        # Check for excessive noise increase
        orig_rms = np.sqrt(np.mean(original**2))
        pres_rms = np.sqrt(np.mean(preserved**2))

        if pres_rms > orig_rms * 1.5:
            artifact_types.append(ArtifactType.NOISE)

        # Check for phase issues (phasing) using cross-correlation
        max_lag = min(1000, len(original) // 10)
        xcorr = np.correlate(original, preserved, mode="full")
        max_corr_idx = np.argmax(np.abs(xcorr))
        expected_idx = len(original) - 1

        if abs(max_corr_idx - expected_idx) > max_lag:
            artifact_types.append(ArtifactType.PHASING)

        return len(artifact_types) > 0, artifact_types

    @staticmethod
    def _detect_artifacts_in_stem(audio: np.ndarray) -> tuple[bool, list[ArtifactType]]:
        """Detect artifacts in a separated stem."""
        artifact_types = []

        # Check for clipping
        if np.any(np.abs(audio) > 1.0):
            artifact_types.append(ArtifactType.CLIPPING)

        # Check for DC offset (unusual for separated stems)
        dc_offset = np.mean(audio)
        if abs(dc_offset) > 0.1:
            artifact_types.append(ArtifactType.NOISE)

        return len(artifact_types) > 0, artifact_types

    @staticmethod
    def _calculate_volume_balance(
        original: np.ndarray,
        preserved: np.ndarray,
    ) -> float:
        """Calculate volume balance between original and preserved."""
        orig_rms = np.sqrt(np.mean(original**2))
        pres_rms = np.sqrt(np.mean(preserved**2))

        if orig_rms < 1e-8:
            return 1.0

        ratio = pres_rms / orig_rms
        # Penalize if significantly different
        error = abs(ratio - 1.0)
        score = 1.0 - min(error, 0.5)
        return float(max(0.0, min(1.0, score)))

    @staticmethod
    def _calculate_timbre_similarity(
        original: np.ndarray,
        preserved: np.ndarray,
        sample_rate: int,
    ) -> float:
        """Calculate timbre similarity using MFCC correlation."""
        try:
            import librosa

            # Calculate MFCCs
            n_mfcc = 13
            orig_mfcc = librosa.feature.mfcc(y=original, sr=sample_rate, n_mfcc=n_mfcc)
            pres_mfcc = librosa.feature.mfcc(y=preserved, sr=sample_rate, n_mfcc=n_mfcc)

            # Calculate correlation across all coefficients
            correlations = []
            for i in range(n_mfcc):
                corr = float(np.corrcoef(orig_mfcc[i], pres_mfcc[i])[0, 1])
                correlations.append(max(0.0, min(1.0, corr)))

            return float(np.mean(correlations))

        except Exception as e:
            logger.warning("timbre_similarity_calculation_failed", error=str(e))
            return 0.5

    @staticmethod
    def _calculate_noise_floor(audio: np.ndarray) -> float:
        """Calculate noise floor of audio in dB."""
        # Calculate spectral power
        magnitude = np.abs(fft(audio))
        magnitude = magnitude[: len(magnitude) // 2]

        # Find noise floor as lower 10th percentile
        noise_floor_linear = np.percentile(magnitude, 10)

        # Convert to dB (relative to max)
        max_magnitude = np.max(magnitude)
        if max_magnitude < 1e-8:
            return -100.0

        noise_floor_db = 20 * np.log10(noise_floor_linear / max_magnitude)
        return float(max(-100.0, min(-20.0, noise_floor_db)))

    @staticmethod
    def _calculate_snr_per_stem(
        stems: dict[str, np.ndarray],
        original: np.ndarray,
    ) -> dict[str, float]:
        """
        Calculate SNR for each stem relative to the original.
        SNR = 10 * log10(signal_power / noise_power)
        """
        snr_dict = {}
        total_stem = np.sum([stems[s] for s in stems.keys()], axis=0)

        for stem_name, stem_audio in stems.items():
            # SNR is the power of this stem vs power of other stems
            other_stems = total_stem - stem_audio
            signal_power = np.mean(stem_audio**2)
            noise_power = np.mean(other_stems**2) + 1e-8

            snr_db = 10 * np.log10(signal_power / noise_power)
            snr_dict[stem_name] = float(snr_db)

        return snr_dict

    @staticmethod
    def _calculate_stem_leakage(stems: dict[str, np.ndarray]) -> float:
        """Calculate leakage of non-vocal sources into vocal stem."""
        vocals = stems["vocals"]
        other_stems = np.sum([stems[s] for s in ["drums", "bass", "other"]], axis=0)

        # Leakage ratio: power of other sources in vocal / power of other sources
        other_power_in_vocal = np.mean((other_stems * vocals) ** 2)
        other_total_power = np.mean(other_stems**2)

        if other_total_power < 1e-8:
            return 0.0

        leakage_ratio = other_power_in_vocal / other_total_power
        return float(max(0.0, min(1.0, leakage_ratio)))

    @staticmethod
    def _calculate_separation_cleanness(stems: dict[str, np.ndarray]) -> float:
        """
        Calculate how clean the separation is by measuring cross-stem leakage.
        """
        stem_names = ["vocals", "drums", "bass", "other"]
        leakages = []

        for stem_name in stem_names:
            stem = stems[stem_name]
            other = np.sum([stems[s] for s in stem_names if s != stem_name], axis=0)

            # Calculate leakage
            stem_power = np.mean(stem**2)
            other_power = np.mean(other**2)

            if stem_power < 1e-8:
                leakage = 1.0
            else:
                leakage = other_power / (stem_power + other_power)
                leakage = max(0.0, min(1.0, leakage))

            leakages.append(1.0 - leakage)

        return float(np.mean(leakages))

    @staticmethod
    def _calculate_silenced_areas_quality(stems: dict[str, np.ndarray]) -> float:
        """
        Check if silenced areas remain silent (no artifacts in quiet parts).
        """
        # Find average RMS across all stems
        avg_rms_values = []
        for stem in stems.values():
            rms = np.sqrt(np.mean(stem**2))
            avg_rms_values.append(rms)

        avg_rms = np.mean(avg_rms_values)
        silence_threshold = avg_rms * 0.01

        # Count areas that should be silent
        total_samples = len(next(iter(stems.values())))
        quiet_count = 0

        for stem in stems.values():
            quiet_areas = np.where(np.abs(stem) < silence_threshold)[0]
            quiet_count = max(quiet_count, len(quiet_areas))

        quality = quiet_count / total_samples
        return float(max(0.0, min(1.0, quality)))
