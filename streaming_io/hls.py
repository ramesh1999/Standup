"""HLS pipeline and output management."""

import asyncio
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from streaming_io.buffer import AudioFrame


@dataclass
class HLSConfig:
    """Configuration for HLS pipeline."""

    output_dir: Path
    segment_duration: float = 2.0
    target_duration: int = 4
    max_segments: int = 5
    playlist_name: str = "stream.m3u8"
    segment_prefix: str = "segment"


class HLSPipeline:
    """
    HLS output pipeline.

    Manages segmentation and playlist generation for HTTP Live Streaming.
    """

    def __init__(self, config: HLSConfig):
        """Initialize HLS pipeline."""
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.segments: list[str] = []
        self.segment_index = 0
        self.sequence_number = 0
        self.lock = asyncio.Lock()

    async def add_frame(self, frame: AudioFrame) -> None:
        """Add audio frame to current segment."""
        # In a real implementation, this would accumulate frames
        # and encode them to AAC/MP3 for the segment
        pass

    async def create_segment(self, data: bytes) -> str:
        """
        Create HLS segment from audio data.

        Args:
            data: Encoded audio segment data

        Returns:
            Segment filename
        """
        async with self.lock:
            segment_name = (
                f"{self.config.segment_prefix}_{self.segment_index}.ts"
            )
            segment_path = self.output_dir / segment_name

            # Write segment
            with open(segment_path, "wb") as f:
                f.write(data)

            self.segments.append(segment_name)

            # Keep only max_segments
            if len(self.segments) > self.config.max_segments:
                old_segment = self.segments.pop(0)
                old_path = self.output_dir / old_segment
                if old_path.exists():
                    os.remove(old_path)

            self.segment_index += 1
            return segment_name

    async def update_playlist(self) -> None:
        """Update M3U8 playlist with current segments."""
        async with self.lock:
            playlist_content = self._generate_playlist()
            playlist_path = self.output_dir / self.config.playlist_name

            with open(playlist_path, "w") as f:
                f.write(playlist_content)

    def _generate_playlist(self) -> str:
        """Generate M3U8 playlist content."""
        content = [
            "#EXTM3U",
            "#EXT-X-VERSION:3",
            f"#EXT-X-TARGETDURATION:{self.config.target_duration}",
            f"#EXT-X-MEDIA-SEQUENCE:{self.sequence_number}",
        ]

        for segment in self.segments:
            duration = self.config.segment_duration
            content.append(f"#EXTINF:{duration:.2f},")
            content.append(segment)

        content.append("#EXT-X-ENDLIST")

        return "\n".join(content)

    async def get_current_segments(self) -> list[str]:
        """Get list of current segments."""
        async with self.lock:
            return list(self.segments)

    async def flush(self) -> None:
        """Clear all segments and reset."""
        async with self.lock:
            # Delete segment files
            for segment in self.segments:
                segment_path = self.output_dir / segment
                if segment_path.exists():
                    os.remove(segment_path)

            self.segments.clear()
            self.segment_index = 0


class FFmpegHelper:
    """
    Helper for FFmpeg-based audio processing.

    Provides utilities for encoding, transcoding, and HLS output.
    """

    @staticmethod
    def get_encode_command(
        input_file: str,
        output_file: str,
        codec: str = "aac",
        bitrate: str = "128k",
        sample_rate: str = "48000",
    ) -> list[str]:
        """
        Generate FFmpeg encode command.

        Args:
            input_file: Input audio file
            output_file: Output audio file
            codec: Output codec (aac, libmp3lame, libopus)
            bitrate: Output bitrate
            sample_rate: Output sample rate

        Returns:
            FFmpeg command as list of arguments
        """
        return [
            "ffmpeg",
            "-i",
            input_file,
            "-c:a",
            codec,
            "-b:a",
            bitrate,
            "-ar",
            sample_rate,
            "-y",
            output_file,
        ]

    @staticmethod
    def get_hls_command(
        input_file: str,
        output_dir: str,
        segment_duration: int = 2,
        codec: str = "aac",
        bitrate: str = "128k",
    ) -> list[str]:
        """
        Generate FFmpeg HLS segmentation command.

        Args:
            input_file: Input audio file
            output_dir: Output directory for segments
            segment_duration: Duration of each segment
            codec: Output codec
            bitrate: Output bitrate

        Returns:
            FFmpeg command as list of arguments
        """
        playlist_name = os.path.join(output_dir, "stream.m3u8")
        segment_pattern = os.path.join(output_dir, "segment_%03d.ts")

        return [
            "ffmpeg",
            "-i",
            input_file,
            "-c:a",
            codec,
            "-b:a",
            bitrate,
            "-f",
            "hls",
            "-hls_time",
            str(segment_duration),
            "-hls_list_size",
            "5",
            "-hls_flags",
            "delete_segments",
            playlist_name,
        ]

    @staticmethod
    def get_transcode_command(
        input_file: str,
        output_file: str,
        input_codec: str,
        output_codec: str,
        bitrate: str = "64k",
    ) -> list[str]:
        """
        Generate FFmpeg transcode command.

        Args:
            input_file: Input audio file
            output_file: Output audio file
            input_codec: Input codec
            output_codec: Output codec
            bitrate: Output bitrate

        Returns:
            FFmpeg command as list of arguments
        """
        codec_map = {
            "opus": "libopus",
            "aac": "aac",
            "mp3": "libmp3lame",
            "pcm16": "pcm_s16le",
        }

        return [
            "ffmpeg",
            "-i",
            input_file,
            "-c:a",
            codec_map.get(output_codec, output_codec),
            "-b:a",
            bitrate,
            "-y",
            output_file,
        ]
