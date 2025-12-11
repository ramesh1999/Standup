from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from pydantic import BaseModel, Field


class AudioFormat(str, Enum):
    WAV = "wav"
    MP3 = "mp3"
    FLAC = "flac"
    M4A = "m4a"
    OGG = "ogg"


class AudioMetadata(BaseModel):
    sample_rate: int = Field(..., gt=0, description="Sample rate in Hz")
    duration_seconds: float = Field(..., gt=0, description="Duration in seconds")
    num_channels: int = Field(..., gt=0, description="Number of audio channels")
    num_samples: int = Field(..., gt=0, description="Total number of samples")
    format: Optional[AudioFormat] = None

    class Config:
        use_enum_values = True


class AudioProcessor:
    """Handles audio I/O and format conversions."""

    SUPPORTED_FORMATS = [fmt.value for fmt in AudioFormat]
    COMMON_SAMPLE_RATES = [8000, 16000, 22050, 44100, 48000]

    @staticmethod
    def load(
        file_path: str,
        target_sr: Optional[int] = None,
        mono: bool = False,
        offset: float = 0.0,
        duration: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Load audio file with optional resampling and conversion.

        Args:
            file_path: Path to audio file
            target_sr: Target sample rate (None to keep original)
            mono: Convert to mono
            offset: Start time in seconds
            duration: Duration to load in seconds

        Returns:
            Tuple of (audio_data, sample_rate)
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        waveform, sr = librosa.load(
            file_path,
            sr=target_sr,
            mono=mono,
            offset=offset,
            duration=duration,
        )

        return waveform.astype(np.float32), sr

    @staticmethod
    def save(
        audio_data: np.ndarray,
        file_path: str,
        sample_rate: int,
        bit_depth: int = 16,
    ) -> None:
        """
        Save audio to file.

        Args:
            audio_data: Audio samples (shape: (samples,) or (channels, samples))
            file_path: Output file path
            sample_rate: Sample rate in Hz
            bit_depth: Bit depth (16, 24, 32)
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        subtype = {16: "PCM_16", 24: "PCM_24", 32: "PCM_32"}.get(
            bit_depth, "PCM_16"
        )

        # Ensure audio is in correct range
        audio_data = np.clip(audio_data, -1.0, 1.0)

        sf.write(file_path, audio_data, sample_rate, subtype=subtype)

    @staticmethod
    def to_torch(
        audio_data: np.ndarray,
        device: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Convert numpy audio to torch tensor.

        Args:
            audio_data: Numpy audio array
            device: Device to place tensor on

        Returns:
            Torch tensor
        """
        tensor = torch.from_numpy(audio_data).float()
        if device:
            tensor = tensor.to(device)
        return tensor

    @staticmethod
    def to_numpy(
        audio_tensor: torch.Tensor,
    ) -> np.ndarray:
        """
        Convert torch tensor to numpy array.

        Args:
            audio_tensor: Torch audio tensor

        Returns:
            Numpy array
        """
        if audio_tensor.is_cuda:
            audio_tensor = audio_tensor.cpu()
        return audio_tensor.detach().numpy().astype(np.float32)

    @staticmethod
    def resample(
        audio_data: np.ndarray,
        original_sr: int,
        target_sr: int,
    ) -> np.ndarray:
        """
        Resample audio data.

        Args:
            audio_data: Audio samples
            original_sr: Original sample rate
            target_sr: Target sample rate

        Returns:
            Resampled audio
        """
        if original_sr == target_sr:
            return audio_data

        return librosa.resample(audio_data, orig_sr=original_sr, target_sr=target_sr)

    @staticmethod
    def get_metadata(
        audio_data: np.ndarray,
        sample_rate: int,
        file_format: Optional[AudioFormat] = None,
    ) -> AudioMetadata:
        """
        Get metadata about audio data.

        Args:
            audio_data: Audio samples
            sample_rate: Sample rate
            file_format: Audio format

        Returns:
            AudioMetadata object
        """
        if audio_data.ndim == 1:
            num_channels = 1
            num_samples = len(audio_data)
        else:
            num_channels = audio_data.shape[0]
            num_samples = audio_data.shape[1]

        duration = num_samples / sample_rate

        return AudioMetadata(
            sample_rate=sample_rate,
            duration_seconds=duration,
            num_channels=num_channels,
            num_samples=num_samples,
            format=file_format,
        )

    @staticmethod
    def mix_audio(
        *audio_arrays: Tuple[np.ndarray],
        sample_rate: int,
    ) -> np.ndarray:
        """
        Mix multiple audio arrays with equal sample rates.

        Args:
            audio_arrays: Variable number of audio arrays to mix
            sample_rate: Sample rate (must be same for all)

        Returns:
            Mixed audio
        """
        if not audio_arrays:
            raise ValueError("At least one audio array required")

        max_length = max(arr.shape[-1] for arr in audio_arrays)
        mixed = np.zeros(max_length, dtype=np.float32)

        for audio in audio_arrays:
            # Pad audio to max length if needed
            if audio.shape[-1] < max_length:
                padded = np.pad(audio, (0, max_length - audio.shape[-1]))
            else:
                padded = audio

            mixed += padded

        # Normalize to prevent clipping
        max_val = np.max(np.abs(mixed))
        if max_val > 1.0:
            mixed = mixed / max_val

        return mixed.astype(np.float32)

    @staticmethod
    def normalize(audio_data: np.ndarray, target_db: float = -20.0) -> np.ndarray:
        """
        Normalize audio to target loudness in dB.

        Args:
            audio_data: Audio samples
            target_db: Target loudness in dB (relative to full scale)

        Returns:
            Normalized audio
        """
        # Calculate RMS
        rms = np.sqrt(np.mean(audio_data**2))
        if rms == 0:
            return audio_data

        # Convert target dB to linear scale
        target_linear = 10 ** (target_db / 20.0)

        # Scale audio
        scaled = audio_data * (target_linear / rms)

        # Clip to prevent distortion
        return np.clip(scaled, -1.0, 1.0).astype(np.float32)
