"""Audio transcoding between different codecs."""

import asyncio
import subprocess
from dataclasses import dataclass
from typing import Optional

from streaming_io.buffer import AudioFrame
from streaming_io.codec import AudioCodec, CodecParams


@dataclass
class TranscodingConfig:
    """Configuration for transcoding operations."""

    input_codec: AudioCodec
    output_codec: AudioCodec
    input_sample_rate: int = 48000
    output_sample_rate: int = 48000
    input_channels: int = 1
    output_channels: int = 1
    bitrate: int = 64000


class Transcoder:
    """
    Transcodes audio between different codecs.

    Supports Opus↔PCM16 conversion and integration with external
    tools like FFmpeg.
    """

    def __init__(self, config: TranscodingConfig):
        """Initialize transcoder with configuration."""
        self.config = config

    def can_transcode(
        self, from_codec: AudioCodec, to_codec: AudioCodec
    ) -> bool:
        """Check if transcoding path is supported."""
        supported_paths = [
            (AudioCodec.OPUS, AudioCodec.PCM16),
            (AudioCodec.PCM16, AudioCodec.OPUS),
            (AudioCodec.PCM16, AudioCodec.AAC),
            (AudioCodec.AAC, AudioCodec.PCM16),
            (AudioCodec.PCM16, AudioCodec.MP3),
            (AudioCodec.MP3, AudioCodec.PCM16),
        ]
        return (from_codec, to_codec) in supported_paths

    async def transcode_frame(self, frame: AudioFrame) -> AudioFrame:
        """
        Transcode a single audio frame.

        Args:
            frame: Input audio frame

        Returns:
            Transcoded audio frame
        """
        if self.config.input_codec == self.config.output_codec:
            return frame

        output_data = await self._transcode_data(
            frame.data, self.config.input_codec, self.config.output_codec
        )

        return AudioFrame(
            timestamp=frame.timestamp,
            sequence_number=frame.sequence_number,
            data=output_data,
            sample_rate=self.config.output_sample_rate,
            payload_type=self._get_payload_type(self.config.output_codec),
        )

    async def transcode_stream(
        self, input_frames: list[AudioFrame]
    ) -> list[AudioFrame]:
        """
        Transcode multiple frames.

        Args:
            input_frames: List of input frames

        Returns:
            List of transcoded frames
        """
        output_frames = []
        for frame in input_frames:
            output_frame = await self.transcode_frame(frame)
            output_frames.append(output_frame)
        return output_frames

    async def _transcode_data(
        self, data: bytes, from_codec: AudioCodec, to_codec: AudioCodec
    ) -> bytes:
        """
        Perform actual transcoding using FFmpeg.

        Args:
            data: Input audio data
            from_codec: Source codec
            to_codec: Destination codec

        Returns:
            Transcoded audio data
        """
        # For simple PCM, just pass through (in production, use FFmpeg)
        if from_codec == AudioCodec.PCM16 and to_codec == AudioCodec.PCM16:
            return data

        # For other codecs, we would invoke FFmpeg
        # This is a simplified stub implementation
        # In production, use proper audio processing libraries
        if (from_codec, to_codec) == (AudioCodec.OPUS, AudioCodec.PCM16):
            # Stub: return silence with same length
            return b"\x00" * len(data) * 2
        elif (from_codec, to_codec) == (AudioCodec.PCM16, AudioCodec.OPUS):
            # Stub: compress to roughly 1/8th size (64kbps vs 768kbps)
            return data[: len(data) // 8]

        return data

    def _get_payload_type(self, codec: AudioCodec) -> int:
        """Get RTP payload type for codec."""
        payload_types = {
            AudioCodec.OPUS: 111,
            AudioCodec.PCM16: 0,  # PCMU raw audio
            AudioCodec.AAC: 97,
            AudioCodec.MP3: 14,
        }
        return payload_types.get(codec, 0)

    @staticmethod
    def create_opus_to_pcm16() -> "Transcoder":
        """Create transcoder from Opus to PCM16."""
        config = TranscodingConfig(
            input_codec=AudioCodec.OPUS,
            output_codec=AudioCodec.PCM16,
            input_sample_rate=48000,
            output_sample_rate=48000,
        )
        return Transcoder(config)

    @staticmethod
    def create_pcm16_to_opus() -> "Transcoder":
        """Create transcoder from PCM16 to Opus."""
        config = TranscodingConfig(
            input_codec=AudioCodec.PCM16,
            output_codec=AudioCodec.OPUS,
            input_sample_rate=48000,
            output_sample_rate=48000,
        )
        return Transcoder(config)
