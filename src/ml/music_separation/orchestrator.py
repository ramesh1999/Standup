from typing import Optional

import numpy as np
import structlog

from ml.music_separation.base import SeparationResult
from ml.music_separation.demucs_model import DemucsModel
from ml.music_separation.metrics import MetricsCalculator, MusicPreservationMetrics
from ml.music_separation.preservation import MusicPreservationPipeline
from utils.audio import AudioProcessor

logger = structlog.get_logger()


class MusicSeparationOrchestrator:
    """
    Orchestrator for complete music separation pipeline with preservation.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        model_name: str = "htdemucs",
        music_preservation_ratio: float = 0.95,
        voice_attenuation_db: float = -6.0,
    ):
        """
        Initialize orchestrator.

        Args:
            device: Computation device
            model_name: Demucs model variant
            music_preservation_ratio: Ratio of original music to preserve
            voice_attenuation_db: Attenuation for dubbed voice
        """
        self.separator = DemucsModel(device=device, model_name=model_name)
        self.preservation_pipeline = MusicPreservationPipeline(
            music_preservation_ratio=music_preservation_ratio,
            voice_attenuation_db=voice_attenuation_db,
        )
        self.metrics_calculator = MetricsCalculator()

        logger.info(
            "orchestrator_initialized",
            device=device,
            model=model_name,
        )

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> SeparationResult:
        """
        Separate audio into stems.

        Args:
            audio: Audio samples
            sample_rate: Sample rate in Hz

        Returns:
            SeparationResult object
        """
        # Resample if needed
        if sample_rate != 16000:
            audio = AudioProcessor.resample(audio, sample_rate, 16000)
            sr = 16000
        else:
            sr = sample_rate

        # Separate
        result = self.separator.separate(audio, sr)

        # Resample back if needed
        if sr != sample_rate:
            result.vocals = AudioProcessor.resample(
                result.vocals, sr, sample_rate
            )
            result.drums = AudioProcessor.resample(result.drums, sr, sample_rate)
            result.bass = AudioProcessor.resample(result.bass, sr, sample_rate)
            result.other = AudioProcessor.resample(result.other, sr, sample_rate)
            result.sample_rate = sample_rate

        return result

    def separate_and_preserve(
        self,
        original_audio: np.ndarray,
        dubbed_voice: np.ndarray,
        sample_rate: int,
        normalize_output: bool = True,
    ) -> tuple[np.ndarray, SeparationResult, MusicPreservationMetrics]:
        """
        Separate audio and remix with dubbed voice while preserving music.

        Args:
            original_audio: Original mixed audio
            dubbed_voice: New dubbed voice audio
            sample_rate: Sample rate in Hz
            normalize_output: Whether to normalize output

        Returns:
            Tuple of (remixed_audio, separation_result, preservation_metrics)
        """
        # Handle sample rate conversion
        if sample_rate != 16000:
            original_for_sep = AudioProcessor.resample(original_audio, sample_rate, 16000)
            dubbed_for_sep = AudioProcessor.resample(dubbed_voice, sample_rate, 16000)
            sr = 16000
        else:
            original_for_sep = original_audio
            dubbed_for_sep = dubbed_voice
            sr = sample_rate

        # Separate
        result = self.separator.separate(original_for_sep, sr)

        # Resample back if needed
        stems = {
            "vocals": result.vocals,
            "drums": result.drums,
            "bass": result.bass,
            "other": result.other,
        }

        if sr != sample_rate:
            for stem_name in stems:
                stems[stem_name] = AudioProcessor.resample(
                    stems[stem_name], sr, sample_rate
                )

        # Remix with dubbed voice using separation
        remixed = self.preservation_pipeline.remix_with_separation(
            original_audio,
            dubbed_voice,
            stems,
            sample_rate,
            normalize=normalize_output,
        )

        # Calculate preservation metrics
        metrics = self.metrics_calculator.calculate_music_preservation(
            original_audio,
            remixed,
            sample_rate,
        )

        logger.info(
            "separation_and_preservation_complete",
            sample_rate=sample_rate,
            preservation_ratio=metrics.preservation_ratio,
            artifacts_detected=metrics.artifact_detected,
        )

        return remixed, result, metrics

    def validate_separation(
        self,
        original_audio: np.ndarray,
        separated_stems: dict[str, np.ndarray],
        sample_rate: int,
        min_preservation: float = 0.99,
        no_artifacts: bool = True,
    ) -> bool:
        """
        Validate that separated stems meet quality criteria.

        Args:
            original_audio: Original mixed audio
            separated_stems: Separated stems
            sample_rate: Sample rate in Hz
            min_preservation: Minimum acceptable preservation ratio
            no_artifacts: Whether to enforce no artifacts

        Returns:
            True if separation passes validation
        """
        # Reconstruct from stems
        reconstructed = np.sum(
            [stem for stem in separated_stems.values()],
            axis=0,
        )

        # Calculate metrics
        metrics = self.metrics_calculator.calculate_music_preservation(
            original_audio,
            reconstructed,
            sample_rate,
        )

        # Check acceptance
        is_acceptable = metrics.is_acceptable(
            min_preservation=min_preservation,
            no_artifacts=no_artifacts,
        )

        logger.info(
            "separation_validation",
            valid=is_acceptable,
            preservation_ratio=metrics.preservation_ratio,
            artifacts_detected=metrics.artifact_detected,
        )

        return is_acceptable

    def process_file(
        self,
        input_path: str,
        output_dir: str,
        dubbed_voice_path: Optional[str] = None,
        target_sample_rate: Optional[int] = None,
    ) -> dict:
        """
        Process an audio file: separate and optionally remix with dubbed voice.

        Args:
            input_path: Path to input audio file
            output_dir: Directory to save separated stems
            dubbed_voice_path: Path to dubbed voice audio (optional)
            target_sample_rate: Target sample rate (optional)

        Returns:
            Dictionary with processing results
        """
        import os
        from pathlib import Path

        # Load audio
        audio, sr = AudioProcessor.load(input_path)

        if target_sample_rate and sr != target_sample_rate:
            audio = AudioProcessor.resample(audio, sr, target_sample_rate)
            sr = target_sample_rate

        # Separate
        result = self.separate(audio, sr)

        # Save stems
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        stems_dict = {
            "vocals": result.vocals,
            "drums": result.drums,
            "bass": result.bass,
            "other": result.other,
        }

        for stem_name, stem_audio in stems_dict.items():
            output_file = output_path / f"{stem_name}.wav"
            AudioProcessor.save(stem_audio, str(output_file), sr)

        results = {
            "stems": stems_dict,
            "sample_rate": sr,
            "processing_time_ms": result.processing_time_ms,
        }

        # If dubbed voice provided, remix and preserve
        if dubbed_voice_path:
            dubbed_voice, dubbed_sr = AudioProcessor.load(dubbed_voice_path)

            if dubbed_sr != sr:
                dubbed_voice = AudioProcessor.resample(dubbed_voice, dubbed_sr, sr)

            # Remix
            remixed, _, metrics = self.separate_and_preserve(
                audio, dubbed_voice, sr
            )

            # Save remixed
            remixed_path = output_path / "remixed_with_dubbed_voice.wav"
            AudioProcessor.save(remixed, str(remixed_path), sr)

            results["remixed_audio"] = remixed
            results["preservation_metrics"] = {
                "preservation_ratio": metrics.preservation_ratio,
                "frequency_preservation": metrics.frequency_preservation,
                "dynamic_preservation": metrics.dynamic_preservation,
                "artifacts_detected": metrics.artifact_detected,
                "volume_balance_score": metrics.volume_balance_score,
                "timbre_similarity": metrics.timbre_similarity,
            }

        logger.info(
            "file_processing_complete",
            input_file=input_path,
            output_dir=output_dir,
            has_remix=dubbed_voice_path is not None,
        )

        return results
