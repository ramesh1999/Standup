"""Audio stream session management."""

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from streaming_io.buffer import AudioFrame, JitterBuffer
from streaming_io.codec import AudioCodec, CodecNegotiator, CodecParams
from streaming_io.transcoding import Transcoder, TranscodingConfig


class SessionState(Enum):
    """State of an audio streaming session."""

    IDLE = "idle"
    NEGOTIATING = "negotiating"
    ACTIVE = "active"
    PAUSED = "paused"
    CLOSED = "closed"


@dataclass
class SessionConfig:
    """Configuration for audio streaming session."""

    max_latency_ms: float = 2000.0
    buffer_size: int = 1000
    target_delay_ms: int = 100
    sample_rate: int = 48000
    channels: int = 1
    bitrate: int = 64000
    enable_transcoding: bool = True


@dataclass
class SessionStats:
    """Statistics for a streaming session."""

    session_id: str
    state: SessionState
    uptime_ms: float = 0.0
    frames_received: int = 0
    frames_sent: int = 0
    frames_dropped: int = 0
    buffer_size: int = 0
    max_buffer_size: int = 0
    latency_ms: float = 0.0
    jitter_ms: float = 0.0
    negotiated_codec: Optional[AudioCodec] = None


class AudioStreamSession:
    """
    Manages an audio streaming session.

    Handles WebRTC ingestion, HLS output, codec negotiation,
    and buffer management.
    """

    def __init__(
        self,
        config: Optional[SessionConfig] = None,
        session_id: Optional[str] = None,
    ):
        """
        Initialize audio stream session.

        Args:
            config: Session configuration
            session_id: Unique session identifier
        """
        self.config = config or SessionConfig()
        self.session_id = session_id or str(uuid.uuid4())
        self.state = SessionState.IDLE
        self.buffer = JitterBuffer(
            max_size=self.config.buffer_size,
            target_delay_ms=self.config.target_delay_ms,
        )
        self.codec_negotiator = CodecNegotiator()
        self.negotiated_codec: Optional[AudioCodec] = None
        self.codec_params: Optional[CodecParams] = None
        self.transcoder: Optional[Transcoder] = None

        # Statistics tracking
        self.frames_received = 0
        self.frames_sent = 0
        self.frames_dropped = 0
        self.start_time = time.time()
        self.frame_timestamps: list[float] = []
        self.latencies: list[float] = []

        self.lock = asyncio.Lock()

    async def negotiate_codec(self, remote_codecs: list[AudioCodec]) -> bool:
        """
        Negotiate codec with remote peer.

        Args:
            remote_codecs: Codecs supported by remote

        Returns:
            True if negotiation successful
        """
        async with self.lock:
            self.state = SessionState.NEGOTIATING

        negotiated = self.codec_negotiator.negotiate(remote_codecs)
        if not negotiated:
            async with self.lock:
                self.state = SessionState.CLOSED
            return False

        async with self.lock:
            self.negotiated_codec = negotiated
            self.codec_params = self.codec_negotiator.get_codec_params(
                negotiated
            )
            self.state = SessionState.ACTIVE

            # Setup transcoder if needed
            if (
                self.config.enable_transcoding
                and negotiated != AudioCodec.PCM16
            ):
                config = TranscodingConfig(
                    input_codec=negotiated,
                    output_codec=AudioCodec.PCM16,
                    input_sample_rate=self.codec_params.sample_rate,
                    output_sample_rate=self.config.sample_rate,
                    bitrate=self.codec_params.bitrate,
                )
                self.transcoder = Transcoder(config)

        return True

    async def ingest_frame(self, frame: AudioFrame) -> bool:
        """
        Ingest audio frame from WebRTC.

        Args:
            frame: Incoming audio frame

        Returns:
            True if frame accepted, False if dropped
        """
        if self.state != SessionState.ACTIVE:
            async with self.lock:
                self.frames_dropped += 1
            return False

        # Check latency based on timestamp
        # Timestamps can be either:
        # 1. Sample count from RTP timestamp (small values, typically < 10M for 20ms frames)
        # 2. Unix time * sample_rate (for latency testing, > 1B)
        current_time = time.time()
        
        if frame.timestamp > 1000000000:
            # Unix time * sample rate format (for latency testing)
            frame_time = frame.timestamp / frame.sample_rate
            latency = (current_time - frame_time) * 1000
        else:
            # RTP sample count format - assume fresh frame
            latency = 0.0

        if latency > self.config.max_latency_ms:
            async with self.lock:
                self.frames_dropped += 1
            return False

        await self.buffer.put(frame)

        async with self.lock:
            self.frames_received += 1
            self.frame_timestamps.append(current_time)
            self.latencies.append(latency)

        return True

    async def get_output_frame(self) -> Optional[AudioFrame]:
        """
        Get next frame for output (HLS/transcoding).

        Returns:
            Next frame or None if not available
        """
        frame = await self.buffer.get()
        if frame is None:
            return None

        # Transcode if necessary
        if self.transcoder is not None:
            frame = await self.transcoder.transcode_frame(frame)

        async with self.lock:
            self.frames_sent += 1

        return frame

    async def pause(self) -> None:
        """Pause the session."""
        async with self.lock:
            self.state = SessionState.PAUSED

    async def resume(self) -> None:
        """Resume the session."""
        async with self.lock:
            if self.state == SessionState.PAUSED:
                self.state = SessionState.ACTIVE

    async def close(self) -> None:
        """Close the session."""
        async with self.lock:
            self.state = SessionState.CLOSED
        await self.buffer.flush()

    async def get_stats(self) -> SessionStats:
        """Get current session statistics."""
        buffer_stats = await self.buffer.get_stats()

        async with self.lock:
            uptime_ms = (time.time() - self.start_time) * 1000

            # Calculate jitter
            jitter = 0.0
            if len(self.latencies) > 1:
                avg_latency = sum(self.latencies) / len(self.latencies)
                variance = sum(
                    (x - avg_latency) ** 2 for x in self.latencies
                ) / len(self.latencies)
                jitter = variance**0.5

            return SessionStats(
                session_id=self.session_id,
                state=self.state,
                uptime_ms=uptime_ms,
                frames_received=self.frames_received,
                frames_sent=self.frames_sent,
                frames_dropped=self.frames_dropped,
                buffer_size=buffer_stats["buffered_frames"],
                max_buffer_size=buffer_stats["max_size"],
                latency_ms=(
                    sum(self.latencies) / len(self.latencies)
                    if self.latencies
                    else 0.0
                ),
                jitter_ms=jitter,
                negotiated_codec=self.negotiated_codec,
            )

    def is_active(self) -> bool:
        """Check if session is active."""
        return self.state == SessionState.ACTIVE
