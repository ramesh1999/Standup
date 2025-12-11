"""Speaker encoder module using ECAPA-TDNN from SpeechBrain."""

import logging
from typing import Tuple, Union
import numpy as np
import torch
import torchaudio
from speechbrain.pretrained import EncoderClassifier
from voice_cloning.config import get_config

logger = logging.getLogger(__name__)
config = get_config()


class SpeakerEncoder:
    """Extract speaker embeddings using ECAPA-TDNN from SpeechBrain."""
    
    def __init__(self, model_name: str = "speechbrain/spkrec-ecapa-tdnn"):
        """
        Initialize speaker encoder.
        
        Args:
            model_name: HuggingFace model name for ECAPA-TDNN
        """
        self.model_name = model_name
        self.device = torch.device(config.DEVICE)
        self.classifier = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load ECAPA-TDNN model from SpeechBrain."""
        try:
            logger.info(f"Loading speaker encoder model: {self.model_name}")
            self.classifier = EncoderClassifier.from_hparams(
                source=self.model_name,
                run_opts={"device": str(self.device)},
            )
            logger.info("Speaker encoder model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load speaker encoder model: {e}")
            raise
    
    def extract_embedding(self, audio_path: str) -> np.ndarray:
        """
        Extract speaker embedding from audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Speaker embedding vector (192-dimensional for ECAPA-TDNN)
        """
        try:
            # Load audio
            waveform, sample_rate = torchaudio.load(audio_path)
            
            # Resample if necessary
            if sample_rate != config.ECAPA_TDNN_SAMPLE_RATE:
                resampler = torchaudio.transforms.Resample(
                    sample_rate, 
                    config.ECAPA_TDNN_SAMPLE_RATE
                )
                waveform = resampler(waveform)
            
            # Extract embedding
            with torch.no_grad():
                embeddings = self.classifier.encode_batch(waveform)
            
            # Convert to numpy and return
            embedding = embeddings.cpu().numpy().squeeze()
            
            logger.debug(f"Extracted embedding from {audio_path}, shape: {embedding.shape}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to extract embedding from {audio_path}: {e}")
            raise
    
    def extract_embeddings(
        self, 
        audio_paths: list[str]
    ) -> np.ndarray:
        """
        Extract speaker embeddings from multiple audio files.
        
        Args:
            audio_paths: List of paths to audio files
            
        Returns:
            Array of speaker embeddings (N x 192)
        """
        embeddings = []
        for audio_path in audio_paths:
            embedding = self.extract_embedding(audio_path)
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    def extract_embedding_from_array(
        self,
        audio_array: np.ndarray,
        sample_rate: int = config.ECAPA_TDNN_SAMPLE_RATE
    ) -> np.ndarray:
        """
        Extract speaker embedding from audio array.
        
        Args:
            audio_array: Audio waveform as numpy array (mono)
            sample_rate: Sample rate of audio
            
        Returns:
            Speaker embedding vector
        """
        try:
            # Convert to tensor
            waveform = torch.from_numpy(audio_array).float()
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            
            # Resample if necessary
            if sample_rate != config.ECAPA_TDNN_SAMPLE_RATE:
                resampler = torchaudio.transforms.Resample(
                    sample_rate,
                    config.ECAPA_TDNN_SAMPLE_RATE
                )
                waveform = resampler(waveform)
            
            # Extract embedding
            with torch.no_grad():
                embeddings = self.classifier.encode_batch(waveform)
            
            embedding = embeddings.cpu().numpy().squeeze()
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to extract embedding from array: {e}")
            raise
    
    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First speaker embedding
            embedding2: Second speaker embedding
            
        Returns:
            Cosine similarity score (0-1)
        """
        # Normalize embeddings
        e1 = embedding1 / np.linalg.norm(embedding1)
        e2 = embedding2 / np.linalg.norm(embedding2)
        
        # Compute cosine similarity
        similarity = np.dot(e1, e2)
        return float(similarity)
    
    def verify_speaker(
        self,
        audio1_path: str,
        audio2_path: str,
        threshold: float = config.SPEAKER_VERIFICATION_THRESHOLD
    ) -> Tuple[bool, float]:
        """
        Verify if two audio samples are from the same speaker.
        
        Args:
            audio1_path: Path to first audio file
            audio2_path: Path to second audio file
            threshold: Similarity threshold for speaker verification
            
        Returns:
            Tuple of (is_same_speaker, similarity_score)
        """
        embedding1 = self.extract_embedding(audio1_path)
        embedding2 = self.extract_embedding(audio2_path)
        
        similarity = self.compute_similarity(embedding1, embedding2)
        is_same_speaker = similarity >= threshold
        
        logger.debug(
            f"Speaker verification: {is_same_speaker}, "
            f"similarity: {similarity:.4f}"
        )
        
        return is_same_speaker, similarity
