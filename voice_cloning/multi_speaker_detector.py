"""Multi-speaker detection and speaker diarization."""

import logging
from typing import List, Tuple, Dict, Optional
import numpy as np
import librosa
from voice_cloning.speaker_encoder import SpeakerEncoder
from voice_cloning.config import get_config

logger = logging.getLogger(__name__)
config = get_config()


class MultiSpeakerDetector:
    """Detect and separate multiple speakers in audio."""
    
    def __init__(self):
        """Initialize multi-speaker detector."""
        self.encoder = SpeakerEncoder()
    
    def detect_speech_segments(
        self,
        audio_path: str,
        sr: int = 16000,
    ) -> List[Tuple[float, float]]:
        """
        Detect speech segments in audio.
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            
        Returns:
            List of tuples (start_time, end_time) for speech segments
        """
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            
            # Compute energy
            S = librosa.feature.melspectrogram(y=y, sr=sr)
            energy = librosa.power_to_db(S, ref=np.max).mean(axis=0)
            
            # Detect speech using energy threshold
            frames = librosa.util.frame(
                energy,
                frame_length=config.ECAPA_TDNN_SAMPLE_RATE // 512,
                hop_length=config.ECAPA_TDNN_SAMPLE_RATE // 512 // 2,
            )
            
            frame_energy = np.mean(frames, axis=0)
            threshold = np.mean(frame_energy) + np.std(frame_energy)
            
            speech_frames = frame_energy > threshold
            
            # Convert frames to time
            frame_times = librosa.frames_to_time(
                np.arange(len(speech_frames)), sr=sr
            )
            
            # Extract segments
            segments = []
            in_speech = False
            start_time = 0
            
            for i, is_speech in enumerate(speech_frames):
                if is_speech and not in_speech:
                    start_time = frame_times[i]
                    in_speech = True
                elif not is_speech and in_speech:
                    end_time = frame_times[i]
                    if end_time - start_time >= config.MIN_SPEECH_DURATION:
                        segments.append((start_time, end_time))
                    in_speech = False
            
            if in_speech:
                segments.append((start_time, frame_times[-1]))
            
            logger.info(f"Detected {len(segments)} speech segments")
            return segments
            
        except Exception as e:
            logger.error(f"Failed to detect speech segments: {e}")
            raise
    
    def extract_speaker_segments(
        self,
        audio_path: str,
        segments: List[Tuple[float, float]],
        sr: int = 16000,
    ) -> List[np.ndarray]:
        """
        Extract audio segments for each detected segment.
        
        Args:
            audio_path: Path to audio file
            segments: List of (start_time, end_time) tuples
            sr: Sample rate
            
        Returns:
            List of audio arrays for each segment
        """
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            
            segment_audio = []
            for start_time, end_time in segments:
                start_sample = int(start_time * sr)
                end_sample = int(end_time * sr)
                
                segment = y[start_sample:end_sample]
                segment_audio.append(segment)
            
            logger.info(f"Extracted {len(segment_audio)} audio segments")
            return segment_audio
            
        except Exception as e:
            logger.error(f"Failed to extract speaker segments: {e}")
            raise
    
    def cluster_speakers(
        self,
        embeddings: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict[int, List[int]]:
        """
        Cluster embeddings by speaker similarity.
        
        Args:
            embeddings: Array of embeddings (N x 192)
            threshold: Similarity threshold for clustering
            
        Returns:
            Dictionary mapping cluster ID to list of embedding indices
        """
        try:
            n_embeddings = len(embeddings)
            clusters = {}
            cluster_id = 0
            assigned = set()
            
            for i in range(n_embeddings):
                if i in assigned:
                    continue
                
                # Start new cluster with this embedding
                cluster = [i]
                assigned.add(i)
                
                # Find similar embeddings
                for j in range(i + 1, n_embeddings):
                    if j in assigned:
                        continue
                    
                    similarity = self.encoder.compute_similarity(
                        embeddings[i],
                        embeddings[j]
                    )
                    
                    if similarity >= threshold:
                        cluster.append(j)
                        assigned.add(j)
                
                clusters[cluster_id] = cluster
                cluster_id += 1
            
            logger.info(f"Clustered {n_embeddings} embeddings into {cluster_id} speakers")
            return clusters
            
        except Exception as e:
            logger.error(f"Failed to cluster speakers: {e}")
            raise
    
    def detect_multiple_speakers(
        self,
        audio_path: str,
        sr: int = 16000,
        similarity_threshold: float = 0.5,
    ) -> Tuple[Dict[int, List[Tuple[float, float]]], np.ndarray]:
        """
        Detect and cluster multiple speakers in audio.
        
        Args:
            audio_path: Path to audio file
            sr: Sample rate
            similarity_threshold: Threshold for speaker clustering
            
        Returns:
            Tuple of (speaker_segments, embeddings) where:
                - speaker_segments: dict mapping speaker ID to time segments
                - embeddings: array of all embeddings
        """
        try:
            # Detect speech segments
            segments = self.detect_speech_segments(audio_path, sr)
            
            if not segments:
                logger.warning(f"No speech detected in {audio_path}")
                return {}, np.array([])
            
            # Extract audio for each segment
            segment_audio = self.extract_speaker_segments(audio_path, segments, sr)
            
            # Extract embeddings
            embeddings = []
            for audio in segment_audio:
                embedding = self.encoder.extract_embedding_from_array(audio, sr)
                embeddings.append(embedding)
            
            embeddings = np.array(embeddings)
            
            # Cluster speakers
            clusters = self.cluster_speakers(embeddings, similarity_threshold)
            
            # Map clusters to time segments
            speaker_segments = {}
            for speaker_id, indices in clusters.items():
                speaker_segments[speaker_id] = [segments[i] for i in indices]
            
            logger.info(
                f"Detected {len(speaker_segments)} unique speakers in {audio_path}"
            )
            return speaker_segments, embeddings
            
        except Exception as e:
            logger.error(f"Failed to detect multiple speakers: {e}")
            raise
    
    def extract_individual_speaker_audio(
        self,
        audio_path: str,
        speaker_segments: Dict[int, List[Tuple[float, float]]],
        sr: int = 16000,
    ) -> Dict[int, List[np.ndarray]]:
        """
        Extract individual speaker audio from multi-speaker recording.
        
        Args:
            audio_path: Path to audio file
            speaker_segments: Dictionary mapping speaker ID to time segments
            sr: Sample rate
            
        Returns:
            Dictionary mapping speaker ID to list of audio arrays
        """
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            
            speaker_audio = {}
            for speaker_id, segments in speaker_segments.items():
                audio_list = []
                for start_time, end_time in segments:
                    start_sample = int(start_time * sr)
                    end_sample = int(end_time * sr)
                    audio_list.append(y[start_sample:end_sample])
                
                speaker_audio[speaker_id] = audio_list
            
            logger.info(
                f"Extracted audio for {len(speaker_audio)} speakers"
            )
            return speaker_audio
            
        except Exception as e:
            logger.error(f"Failed to extract individual speaker audio: {e}")
            raise
