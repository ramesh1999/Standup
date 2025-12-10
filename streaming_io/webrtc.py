"""WebRTC server stubs and integration."""

import asyncio
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from streaming_io.buffer import AudioFrame
from streaming_io.codec import AudioCodec
from streaming_io.session import AudioStreamSession, SessionConfig

logger = logging.getLogger(__name__)


@dataclass
class WebRTCPeerConfig:
    """Configuration for WebRTC peer."""

    ice_servers: list[str] = None
    codecs: list[AudioCodec] = None
    enable_dtls: bool = True
    enable_srtp: bool = True

    def __post_init__(self):
        if self.ice_servers is None:
            self.ice_servers = ["stun:stun.l.google.com:19302"]
        if self.codecs is None:
            self.codecs = [AudioCodec.OPUS, AudioCodec.PCM16]


class WebRTCServer:
    """
    WebRTC server stub for audio ingestion.

    Provides interface for receiving audio streams from WebRTC peers
    and managing multiple concurrent sessions.
    """

    def __init__(
        self,
        peer_config: Optional[WebRTCPeerConfig] = None,
        session_config: Optional[SessionConfig] = None,
    ):
        """
        Initialize WebRTC server.

        Args:
            peer_config: WebRTC peer configuration
            session_config: Audio session configuration
        """
        self.peer_config = peer_config or WebRTCPeerConfig()
        self.session_config = session_config or SessionConfig()
        self.sessions: dict[str, AudioStreamSession] = {}
        self.lock = asyncio.Lock()

        # Callbacks
        self.on_session_started: Optional[
            Callable[[str], None]
        ] = None
        self.on_session_closed: Optional[Callable[[str], None]] = None
        self.on_frame_received: Optional[
            Callable[[str, AudioFrame], None]
        ] = None

    async def create_session(
        self, session_id: Optional[str] = None
    ) -> AudioStreamSession:
        """
        Create new audio streaming session.

        Args:
            session_id: Optional session identifier

        Returns:
            New audio stream session
        """
        session = AudioStreamSession(
            config=self.session_config, session_id=session_id
        )

        async with self.lock:
            self.sessions[session.session_id] = session

        if self.on_session_started:
            self.on_session_started(session.session_id)

        return session

    async def close_session(self, session_id: str) -> bool:
        """
        Close a session.

        Args:
            session_id: ID of session to close

        Returns:
            True if session was closed, False if not found
        """
        async with self.lock:
            if session_id not in self.sessions:
                return False

            session = self.sessions[session_id]
            await session.close()
            del self.sessions[session_id]

        if self.on_session_closed:
            self.on_session_closed(session_id)

        return True

    async def get_session(self, session_id: str) -> Optional[AudioStreamSession]:
        """Get session by ID."""
        async with self.lock:
            return self.sessions.get(session_id)

    async def list_sessions(self) -> list[str]:
        """List all active session IDs."""
        async with self.lock:
            return list(self.sessions.keys())

    async def handle_offer(
        self, session_id: str, remote_codecs: list[AudioCodec]
    ) -> bool:
        """
        Handle WebRTC offer and negotiate codec.

        Args:
            session_id: Session ID
            remote_codecs: Codecs offered by remote

        Returns:
            True if negotiation successful
        """
        session = await self.get_session(session_id)
        if not session:
            return False

        return await session.negotiate_codec(remote_codecs)

    async def ingest_frame(
        self, session_id: str, frame: AudioFrame
    ) -> bool:
        """
        Ingest audio frame into session.

        Args:
            session_id: Target session ID
            frame: Audio frame to ingest

        Returns:
            True if frame accepted
        """
        session = await self.get_session(session_id)
        if not session:
            return False

        result = await session.ingest_frame(frame)

        if result and self.on_frame_received:
            self.on_frame_received(session_id, frame)

        return result

    async def get_frame(self, session_id: str) -> Optional[AudioFrame]:
        """Get next frame for output from session."""
        session = await self.get_session(session_id)
        if not session:
            return None

        return await session.get_output_frame()

    async def get_server_stats(self) -> dict:
        """Get statistics for all sessions."""
        async with self.lock:
            sessions_list = list(self.sessions.values())

        stats = {
            "total_sessions": len(sessions_list),
            "active_sessions": sum(
                1 for s in sessions_list if s.is_active()
            ),
            "sessions": {},
        }

        for session in sessions_list:
            session_stats = await session.get_stats()
            stats["sessions"][session.session_id] = {
                "state": session_stats.state.value,
                "frames_received": session_stats.frames_received,
                "frames_sent": session_stats.frames_sent,
                "frames_dropped": session_stats.frames_dropped,
                "latency_ms": round(session_stats.latency_ms, 2),
                "jitter_ms": round(session_stats.jitter_ms, 2),
                "buffer_size": session_stats.buffer_size,
                "codec": (
                    session_stats.negotiated_codec.value
                    if session_stats.negotiated_codec
                    else None
                ),
            }

        return stats
