"""Voice characteristics analysis module."""

import logging
from typing import Dict
import numpy as np
import librosa
import scipy.signal as signal
from voice_cloning.config import get_config

logger = logging.getLogger(__name__)
config = get_config()


class VoiceAnalyzer:
    """Analyze voice characteristics from audio."""
    
    def __init__(self):
        """Initialize voice analyzer."""
        self.fmin = config.PITCH_FMIN
        self.fmax = config.PITCH_FMAX
    
    def analyze_pitch(
        self,
        audio_path: str,
        sr: int = 16000
    ) -> Dict[str, float]:
        """
        Analyze pitch characteristics.
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            
        Returns:
            Dictionary with pitch statistics (mean, min, max, std)
        """
        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=sr)
            
            # Extract fundamental frequency using piptrack
            f0 = librosa.yin(y, fmin=self.fmin, fmax=self.fmax, sr=sr)
            
            # Remove unvoiced frames (0 values)
            f0_voiced = f0[f0 > 0]
            
            if len(f0_voiced) == 0:
                logger.warning(f"No voiced segments found in {audio_path}")
                return {
                    "mean_pitch_hz": 0.0,
                    "min_pitch_hz": 0.0,
                    "max_pitch_hz": 0.0,
                    "std_pitch_hz": 0.0,
                }
            
            return {
                "mean_pitch_hz": float(np.mean(f0_voiced)),
                "min_pitch_hz": float(np.min(f0_voiced)),
                "max_pitch_hz": float(np.max(f0_voiced)),
                "std_pitch_hz": float(np.std(f0_voiced)),
            }
        except Exception as e:
            logger.error(f"Failed to analyze pitch: {e}")
            raise
    
    def analyze_speaking_rate(
        self,
        audio_path: str,
        sr: int = 16000
    ) -> Dict[str, float]:
        """
        Analyze speaking rate.
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            
        Returns:
            Dictionary with speaking rate statistics
        """
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            
            # Detect onsets (transients) as speech segments
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
            onset_times = librosa.frames_to_time(onset_frames, sr=sr)
            
            # Calculate average time between onsets (inverse of speaking rate)
            if len(onset_times) > 1:
                intervals = np.diff(onset_times)
                avg_interval = np.mean(intervals)
                speaking_rate = 1.0 / avg_interval if avg_interval > 0 else 0.0
            else:
                speaking_rate = 0.0
            
            duration = librosa.get_duration(y=y, sr=sr)
            
            return {
                "speaking_rate_onsets_per_sec": float(speaking_rate),
                "total_duration_sec": float(duration),
                "num_speech_segments": int(len(onset_times)),
            }
        except Exception as e:
            logger.error(f"Failed to analyze speaking rate: {e}")
            raise
    
    def analyze_spectral_characteristics(
        self,
        audio_path: str,
        sr: int = 16000
    ) -> Dict[str, float]:
        """
        Analyze spectral characteristics (tone).
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            
        Returns:
            Dictionary with spectral statistics
        """
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            
            # Compute spectrogram
            S = np.abs(librosa.stft(y))
            
            # Compute spectral centroid
            centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
            
            # Compute spectral rolloff
            rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)[0]
            
            # Compute MFCC (Mel-Frequency Cepstral Coefficients)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            
            return {
                "mean_spectral_centroid_hz": float(np.mean(centroid)),
                "std_spectral_centroid_hz": float(np.std(centroid)),
                "mean_spectral_rolloff_hz": float(np.mean(rolloff)),
                "mean_mfcc_0": float(np.mean(mfcc[0])),
                "mean_mfcc_1": float(np.mean(mfcc[1])),
                "mean_mfcc_2": float(np.mean(mfcc[2])),
            }
        except Exception as e:
            logger.error(f"Failed to analyze spectral characteristics: {e}")
            raise
    
    def analyze_energy_dynamics(
        self,
        audio_path: str,
        sr: int = 16000
    ) -> Dict[str, float]:
        """
        Analyze energy dynamics.
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            
        Returns:
            Dictionary with energy statistics
        """
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            
            # Compute RMS energy
            rms = librosa.feature.rms(y=y)[0]
            
            return {
                "mean_energy_rms": float(np.mean(rms)),
                "max_energy_rms": float(np.max(rms)),
                "min_energy_rms": float(np.min(rms)),
                "std_energy_rms": float(np.std(rms)),
            }
        except Exception as e:
            logger.error(f"Failed to analyze energy dynamics: {e}")
            raise
    
    def analyze_all_characteristics(
        self,
        audio_path: str,
        sr: int = 16000
    ) -> Dict[str, float]:
        """
        Analyze all voice characteristics.
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            
        Returns:
            Dictionary with all voice characteristics
        """
        characteristics = {}
        
        # Analyze all aspects
        characteristics.update(self.analyze_pitch(audio_path, sr))
        characteristics.update(self.analyze_speaking_rate(audio_path, sr))
        characteristics.update(self.analyze_spectral_characteristics(audio_path, sr))
        characteristics.update(self.analyze_energy_dynamics(audio_path, sr))
        
        logger.info(f"Analyzed all characteristics for {audio_path}")
        return characteristics
