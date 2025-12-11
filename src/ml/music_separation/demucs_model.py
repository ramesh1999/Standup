import time
from typing import Optional

import numpy as np
import structlog
import torch
import torchaudio

from .base import MusicSeparationModel, SeparationResult

logger = structlog.get_logger()


class DemucsModel(MusicSeparationModel):
    """Real-time Demucs music source separation model."""

    AVAILABLE_MODELS = {
        "htdemucs": "HT Demucs (best quality, slower)",
        "htdemucs_ft": "HT Demucs fine-tuned",
        "mdx_extra": "MDX Extra",
        "mdx": "MDX",
        "svs_extra": "SVS Extra",
        "svs": "SVS",
    }

    def __init__(
        self,
        device: Optional[str] = None,
        model_name: str = "htdemucs",
        progress: bool = False,
    ):
        """
        Initialize Demucs model.

        Args:
            device: Computation device ('cpu' or 'cuda')
            model_name: Name of the Demucs model variant
            progress: Show progress bar during loading
        """
        super().__init__(device=device, model_name=model_name)
        self.progress = progress
        self.stems = ["drums", "bass", "other", "vocals"]
        self.target_sample_rate = 16000  # Demucs expects 16kHz internally
        logger.info(
            "demucs_init",
            model=model_name,
            device=self.device,
        )

    def load_model(self) -> None:
        """Load the Demucs model."""
        try:
            import demucs.pretrained

            logger.info("loading_demucs", model=self.model_name)

            self.model = demucs.pretrained.get_model(
                self.model_name,
                device=self.device,
                progress=self.progress,
            )

            logger.info(
                "demucs_loaded",
                model=self.model_name,
                device=self.device,
            )

        except ImportError as e:
            logger.error("demucs_import_error", error=str(e))
            raise RuntimeError(
                "Demucs not installed. Install with: pip install demucs"
            ) from e
        except Exception as e:
            logger.error("demucs_load_error", error=str(e), model=self.model_name)
            raise

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> SeparationResult:
        """
        Separate audio into individual stems using Demucs.

        Args:
            audio: Audio samples (mono or stereo, shape: (samples,) or (channels, samples))
            sample_rate: Sample rate in Hz

        Returns:
            SeparationResult with individual stems
        """
        if self.model is None:
            self.load_model()

        start_time = time.time()

        try:
            # Convert to torch tensor
            audio_tensor = torch.from_numpy(audio).float().to(self.device)

            # Ensure stereo input
            if audio_tensor.ndim == 1:
                audio_tensor = audio_tensor.unsqueeze(0)
            if audio_tensor.shape[0] == 1:
                audio_tensor = audio_tensor.repeat(2, 1)

            # Add batch dimension if needed
            if audio_tensor.ndim == 2:
                audio_tensor = audio_tensor.unsqueeze(0)

            # Resample if needed
            if sample_rate != self.target_sample_rate:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate,
                    new_freq=self.target_sample_rate,
                ).to(self.device)
                audio_tensor = resampler(audio_tensor)
                current_sr = self.target_sample_rate
            else:
                current_sr = sample_rate

            # Separate sources
            with torch.no_grad():
                sources = self.model.separate(audio_tensor)

            # Resample back to original sample rate if needed
            if current_sr != sample_rate:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=current_sr,
                    new_freq=sample_rate,
                ).to(self.device)
                sources = resampler(sources)

            # Convert back to numpy and remove batch/channel dimensions as needed
            sources_np = sources.cpu().numpy()

            # Extract individual stems
            stem_dict = {}
            for idx, stem_name in enumerate(self.stems):
                # Remove batch dimension, take mean across channels if stereo
                stem_audio = sources_np[0, idx]  # shape: (channels, samples)
                if stem_audio.ndim > 1:
                    stem_audio = np.mean(stem_audio, axis=0)
                stem_dict[stem_name] = stem_audio.astype(np.float32)

            processing_time_ms = (time.time() - start_time) * 1000

            logger.info(
                "separation_complete",
                sample_rate=sample_rate,
                duration_seconds=len(audio) / sample_rate,
                processing_time_ms=processing_time_ms,
            )

            return SeparationResult(
                vocals=stem_dict["vocals"],
                drums=stem_dict["drums"],
                bass=stem_dict["bass"],
                other=stem_dict["other"],
                sample_rate=sample_rate,
                processing_time_ms=processing_time_ms,
            )

        except Exception as e:
            logger.error(
                "separation_error",
                error=str(e),
                sample_rate=sample_rate,
            )
            raise

    def separate_batch(
        self,
        audio_list: list[np.ndarray],
        sample_rate: int,
    ) -> list[SeparationResult]:
        """
        Separate multiple audio files.

        Args:
            audio_list: List of audio arrays
            sample_rate: Sample rate in Hz

        Returns:
            List of SeparationResult objects
        """
        results = []
        for idx, audio in enumerate(audio_list):
            logger.info("processing_audio", index=idx, total=len(audio_list))
            result = self.separate(audio, sample_rate)
            results.append(result)

        return results
