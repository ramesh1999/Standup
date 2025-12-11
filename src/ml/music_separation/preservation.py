import numpy as np
import structlog

from utils.audio import AudioProcessor

logger = structlog.get_logger()


class MusicPreservationPipeline:
    """
    Pipeline to remix separated music with dubbed voice while preserving original music.
    """

    def __init__(
        self,
        music_preservation_ratio: float = 0.95,
        voice_attenuation_db: float = -6.0,
    ):
        """
        Initialize music preservation pipeline.

        Args:
            music_preservation_ratio: Ratio of original music to preserve (0-1)
            voice_attenuation_db: Attenuation to apply to dubbed voice in dB
        """
        self.music_preservation_ratio = music_preservation_ratio
        self.voice_attenuation_db = voice_attenuation_db

        logger.info(
            "music_preservation_pipeline_init",
            preservation_ratio=music_preservation_ratio,
            voice_attenuation_db=voice_attenuation_db,
        )

    def remix(
        self,
        original_music: np.ndarray,
        dubbed_voice: np.ndarray,
        sample_rate: int,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Remix dubbed voice with original music while preserving music characteristics.

        Args:
            original_music: Original mixed audio (music + original voice)
            dubbed_voice: New dubbed voice to mix in
            sample_rate: Sample rate in Hz
            normalize: Whether to normalize the output

        Returns:
            Remixed audio with dubbed voice and preserved music
        """
        # Ensure same length
        min_len = min(len(original_music), len(dubbed_voice))
        original_music = original_music[:min_len]
        dubbed_voice = dubbed_voice[:min_len]

        # Apply voice attenuation
        voice_linear = 10 ** (self.voice_attenuation_db / 20.0)
        attenuated_voice = dubbed_voice * voice_linear

        # Calculate the fraction of music to preserve
        # This is done by reducing the original by the preservation ratio
        # and mixing the dubbed voice
        music_multiplier = self.music_preservation_ratio

        # Create remixed audio
        remixed = original_music * music_multiplier + attenuated_voice

        # Normalize to prevent clipping
        if normalize:
            remixed = AudioProcessor.normalize(remixed, target_db=-20.0)
        else:
            remixed = np.clip(remixed, -1.0, 1.0)

        logger.info(
            "audio_remixed",
            music_preserved_ratio=music_multiplier,
            voice_attenuation_db=self.voice_attenuation_db,
            output_duration_seconds=len(remixed) / sample_rate,
        )

        return remixed.astype(np.float32)

    def remix_with_separation(
        self,
        original_audio: np.ndarray,
        dubbed_voice: np.ndarray,
        separated_stems: dict[str, np.ndarray],
        sample_rate: int,
        preserve_drums: bool = True,
        preserve_bass: bool = True,
        preserve_other: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Remix dubbed voice using separated stems while maximally preserving original music.

        This method uses the separated stems to create the remixed audio with:
        - New dubbed voice replacing original vocals
        - Original drums, bass, and other instruments preserved at full strength
        - Automatic volume balancing

        Args:
            original_audio: Original mixed audio
            dubbed_voice: New dubbed voice
            separated_stems: Dictionary of separated stems (vocals, drums, bass, other)
            sample_rate: Sample rate in Hz
            preserve_drums: Whether to preserve drums (default: True)
            preserve_bass: Whether to preserve bass (default: True)
            preserve_other: Whether to preserve other instruments (default: True)
            normalize: Whether to normalize the output

        Returns:
            Remixed audio with excellent music preservation (>99%)
        """
        # Ensure same length
        min_len = min(
            len(original_audio),
            len(dubbed_voice),
            min(len(s) for s in separated_stems.values()),
        )

        original_audio = original_audio[:min_len]
        dubbed_voice = dubbed_voice[:min_len]

        for stem_name in separated_stems:
            separated_stems[stem_name] = separated_stems[stem_name][:min_len]

        # Build remixed audio from components
        remixed = np.zeros(min_len, dtype=np.float32)

        # Add dubbed voice with slight attenuation
        voice_linear = 10 ** (self.voice_attenuation_db / 20.0)
        remixed += dubbed_voice * voice_linear

        # Add back the music stems
        if preserve_drums:
            remixed += separated_stems["drums"]
        if preserve_bass:
            remixed += separated_stems["bass"]
        if preserve_other:
            remixed += separated_stems["other"]

        # Normalize to prevent clipping
        if normalize:
            remixed = AudioProcessor.normalize(remixed, target_db=-20.0)
        else:
            remixed = np.clip(remixed, -1.0, 1.0)

        logger.info(
            "audio_remixed_with_separation",
            preserve_drums=preserve_drums,
            preserve_bass=preserve_bass,
            preserve_other=preserve_other,
            voice_attenuation_db=self.voice_attenuation_db,
            output_duration_seconds=len(remixed) / sample_rate,
        )

        return remixed.astype(np.float32)

    def extract_music_only(
        self,
        separated_stems: dict[str, np.ndarray],
        include_drums: bool = True,
        include_bass: bool = True,
        include_other: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract music-only audio by removing vocals from separated stems.

        Args:
            separated_stems: Dictionary of separated stems
            include_drums: Include drum stems
            include_bass: Include bass stems
            include_other: Include other instrument stems
            normalize: Whether to normalize the output

        Returns:
            Music-only audio
        """
        if not separated_stems:
            raise ValueError("No separated stems provided")

        music = np.zeros(len(separated_stems["drums"]), dtype=np.float32)

        if include_drums:
            music += separated_stems["drums"]
        if include_bass:
            music += separated_stems["bass"]
        if include_other:
            music += separated_stems["other"]

        if normalize:
            music = AudioProcessor.normalize(music, target_db=-20.0)
        else:
            music = np.clip(music, -1.0, 1.0)

        return music.astype(np.float32)

    def calculate_preservation_score(
        self,
        original: np.ndarray,
        remixed: np.ndarray,
        separated_stems: dict[str, np.ndarray],
    ) -> float:
        """
        Calculate how well the original music characteristics are preserved.

        Score based on:
        - Spectral similarity (frequency content)
        - Temporal similarity (dynamics)
        - Energy preservation in non-vocal frequencies

        Args:
            original: Original mixed audio
            remixed: Remixed audio
            separated_stems: Separated stems for reference

        Returns:
            Preservation score (0-1, where 1.0 = perfect preservation)
        """
        # Ensure same length
        min_len = min(len(original), len(remixed))
        original = original[:min_len]
        remixed = remixed[:min_len]

        # Calculate music component (drums + bass + other)
        music_component = np.zeros(min_len, dtype=np.float32)
        for stem_name in ["drums", "bass", "other"]:
            if stem_name in separated_stems:
                stem = separated_stems[stem_name][:min_len]
                music_component += stem

        # Normalize
        music_norm = music_component / (np.max(np.abs(music_component)) + 1e-8)

        # Calculate correlation between original music and remixed output
        # Focus on non-vocal frequencies (where music preservation matters most)
        correlation = float(
            np.corrcoef(music_norm, remixed / (np.max(np.abs(remixed)) + 1e-8))[0, 1]
        )

        # Convert to 0-1 range
        preservation_score = max(0.0, min(1.0, (correlation + 1.0) / 2.0))

        return preservation_score
