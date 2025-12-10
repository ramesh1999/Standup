"""Audio codec definitions and negotiation."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class AudioCodec(Enum):
    """Supported audio codecs."""

    OPUS = "opus"
    PCM16 = "pcm16"
    AAC = "aac"
    MP3 = "mp3"


@dataclass
class CodecParams:
    """Parameters for audio codec configuration."""

    codec: AudioCodec
    sample_rate: int = 48000
    channels: int = 1
    bitrate: int = 64000
    frame_duration_ms: int = 20


class CodecNegotiator:
    """
    Negotiates supported codecs between peers.

    Handles codec selection based on capabilities and preferences.
    """

    PREFERRED_CODECS = [
        AudioCodec.OPUS,
        AudioCodec.PCM16,
        AudioCodec.AAC,
    ]

    def __init__(self, supported_codecs: Optional[list[AudioCodec]] = None):
        """
        Initialize codec negotiator.

        Args:
            supported_codecs: List of locally supported codecs.
                If None, all codecs are supported.
        """
        self.supported_codecs = supported_codecs or list(AudioCodec)

    def negotiate(
        self, remote_codecs: list[AudioCodec]
    ) -> Optional[AudioCodec]:
        """
        Select best codec from intersection of local and remote.

        Args:
            remote_codecs: List of codecs supported by remote peer

        Returns:
            Selected codec or None if no common codec
        """
        # Find intersection
        common = set(self.supported_codecs) & set(remote_codecs)

        if not common:
            return None

        # Select based on preference order
        for codec in self.PREFERRED_CODECS:
            if codec in common:
                return codec

        return list(common)[0]

    def get_codec_params(self, codec: AudioCodec) -> CodecParams:
        """Get recommended parameters for codec."""
        params = CodecParams(codec=codec)

        if codec == AudioCodec.OPUS:
            params.bitrate = 64000
            params.sample_rate = 48000
        elif codec == AudioCodec.PCM16:
            params.bitrate = 768000  # 48kHz * 2 channels * 16 bits
            params.sample_rate = 48000
        elif codec == AudioCodec.AAC:
            params.bitrate = 128000
            params.sample_rate = 48000
        elif codec == AudioCodec.MP3:
            params.bitrate = 128000
            params.sample_rate = 44100

        return params
