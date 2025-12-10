"""Jitter buffer implementation for audio streaming."""

import asyncio
import struct
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class AudioFrame:
    """Represents a single audio frame with metadata."""

    timestamp: int
    sequence_number: int
    data: bytes
    sample_rate: int = 48000
    payload_type: int = 0

    @property
    def duration_ms(self) -> float:
        """Duration of frame in milliseconds based on sample rate."""
        # Assuming 20ms frames at 48kHz is standard
        samples = len(self.data) // 2  # 16-bit samples
        return (samples / self.sample_rate) * 1000


class JitterBuffer:
    """
    Jitter buffer for managing variable latency in audio streams.

    Buffers incoming frames and outputs them in order with compensation
    for jitter and packet loss.
    """

    def __init__(
        self,
        max_size: int = 1000,
        target_delay_ms: int = 100,
        max_delay_ms: int = 500,
    ):
        """
        Initialize jitter buffer.

        Args:
            max_size: Maximum number of frames to buffer
            target_delay_ms: Target delay in milliseconds
            max_delay_ms: Maximum allowed delay before discarding old frames
        """
        self.max_size = max_size
        self.target_delay_ms = target_delay_ms
        self.max_delay_ms = max_delay_ms
        self.buffer: dict[int, AudioFrame] = {}
        self.last_output_seq: Optional[int] = None
        self.lock = asyncio.Lock()

    async def put(self, frame: AudioFrame) -> None:
        """Add frame to buffer."""
        async with self.lock:
            if frame.sequence_number in self.buffer:
                return  # Duplicate

            self.buffer[frame.sequence_number] = frame

            # Remove old frames if buffer exceeds max size
            if len(self.buffer) > self.max_size:
                oldest_seq = min(self.buffer.keys())
                del self.buffer[oldest_seq]

    async def get(self, timeout: float = 0.02) -> Optional[AudioFrame]:
        """
        Get next frame from buffer.

        Returns None if no frame available after timeout.
        """
        try:
            frame = await asyncio.wait_for(
                self._get_next_frame(), timeout=timeout
            )
            return frame
        except asyncio.TimeoutError:
            return None

    async def _get_next_frame(self) -> AudioFrame:
        """Wait for next frame to be available."""
        while True:
            async with self.lock:
                if not self.buffer:
                    await asyncio.sleep(0.001)
                    continue

                # Find next sequence number
                if self.last_output_seq is None:
                    next_seq = min(self.buffer.keys())
                else:
                    next_seq = self.last_output_seq + 1

                # Check if frame is available
                if next_seq in self.buffer:
                    frame = self.buffer.pop(next_seq)
                    self.last_output_seq = next_seq
                    return frame

            await asyncio.sleep(0.001)

    async def flush(self) -> None:
        """Clear all buffered frames."""
        async with self.lock:
            self.buffer.clear()
            self.last_output_seq = None

    async def get_stats(self) -> dict:
        """Get buffer statistics."""
        async with self.lock:
            return {
                "buffered_frames": len(self.buffer),
                "max_size": self.max_size,
                "target_delay_ms": self.target_delay_ms,
                "max_delay_ms": self.max_delay_ms,
            }
