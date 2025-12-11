from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from pydantic import BaseModel, Field


class SeparationResult(BaseModel):
    """Result of music source separation."""

    vocals: np.ndarray = Field(..., description="Vocal stem")
    drums: np.ndarray = Field(..., description="Drum stem")
    bass: np.ndarray = Field(..., description="Bass stem")
    other: np.ndarray = Field(..., description="Other instruments stem")
    sample_rate: int = Field(..., gt=0, description="Sample rate in Hz")
    processing_time_ms: float = Field(..., ge=0, description="Processing time in milliseconds")

    class Config:
        arbitrary_types_allowed = True


class MusicSeparationModel(ABC):
    """Abstract base class for music source separation models."""

    def __init__(
        self,
        device: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        """
        Initialize separation model.

        Args:
            device: Computation device ('cpu' or 'cuda')
            model_name: Name of the model to use
        """
        self.device = device or ("cuda" if self._has_cuda() else "cpu")
        self.model_name = model_name
        self.model = None

    @staticmethod
    def _has_cuda() -> bool:
        """Check if CUDA is available."""
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    @abstractmethod
    def load_model(self) -> None:
        """Load the separation model."""
        pass

    @abstractmethod
    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> SeparationResult:
        """
        Separate audio into individual stems.

        Args:
            audio: Audio samples (mono or stereo)
            sample_rate: Sample rate in Hz

        Returns:
            SeparationResult with individual stems
        """
        pass

    @abstractmethod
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
        pass

    def unload_model(self) -> None:
        """Unload model to free memory."""
        self.model = None
        import torch

        torch.cuda.empty_cache()
