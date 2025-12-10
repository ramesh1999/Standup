"""Tests for WebRTC server integration."""

import asyncio
import pytest

from streaming_io.buffer import AudioFrame
from streaming_io.codec import AudioCodec
from streaming_io.session import SessionState
from streaming_io.webrtc import WebRTCPeerConfig, WebRTCServer


@pytest.fixture
def peer_config():
    """Create WebRTC peer configuration."""
    return WebRTCPeerConfig(
        codecs=[AudioCodec.OPUS, AudioCodec.PCM16],
        enable_dtls=True,
    )


@pytest.fixture
def webrtc_server(peer_config):
    """Create WebRTC server."""
    return WebRTCServer(peer_config=peer_config)


@pytest.mark.asyncio
async def test_webrtc_server_creation(webrtc_server):
    """Test server initialization."""
    assert webrtc_server.peer_config is not None
    assert len(await webrtc_server.list_sessions()) == 0


@pytest.mark.asyncio
async def test_create_session(webrtc_server):
    """Test creating a session."""
    session = await webrtc_server.create_session()

    assert session is not None
    assert session.session_id is not None
    assert len(await webrtc_server.list_sessions()) == 1


@pytest.mark.asyncio
async def test_create_session_with_id(webrtc_server):
    """Test creating session with specific ID."""
    custom_id = "test-session-123"
    session = await webrtc_server.create_session(session_id=custom_id)

    assert session.session_id == custom_id
    retrieved = await webrtc_server.get_session(custom_id)
    assert retrieved is not None


@pytest.mark.asyncio
async def test_close_session(webrtc_server):
    """Test closing a session."""
    session = await webrtc_server.create_session()
    session_id = session.session_id

    result = await webrtc_server.close_session(session_id)
    assert result is True
    assert len(await webrtc_server.list_sessions()) == 0


@pytest.mark.asyncio
async def test_close_nonexistent_session(webrtc_server):
    """Test closing non-existent session."""
    result = await webrtc_server.close_session("nonexistent")
    assert result is False


@pytest.mark.asyncio
async def test_get_session(webrtc_server):
    """Test retrieving session."""
    session = await webrtc_server.create_session()
    retrieved = await webrtc_server.get_session(session.session_id)

    assert retrieved is not None
    assert retrieved.session_id == session.session_id


@pytest.mark.asyncio
async def test_list_sessions(webrtc_server):
    """Test listing sessions."""
    # Create multiple sessions
    for _ in range(3):
        await webrtc_server.create_session()

    sessions = await webrtc_server.list_sessions()
    assert len(sessions) == 3


@pytest.mark.asyncio
async def test_handle_offer(webrtc_server):
    """Test WebRTC offer handling."""
    session = await webrtc_server.create_session()

    result = await webrtc_server.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    assert result is True
    assert session.negotiated_codec == AudioCodec.OPUS
    assert session.state == SessionState.ACTIVE


@pytest.mark.asyncio
async def test_ingest_frame(webrtc_server):
    """Test ingesting frame."""
    session = await webrtc_server.create_session()
    await webrtc_server.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    result = await webrtc_server.ingest_frame(session.session_id, frame)
    assert result is True


@pytest.mark.asyncio
async def test_get_frame(webrtc_server):
    """Test getting frame from session."""
    session = await webrtc_server.create_session()
    await webrtc_server.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    await webrtc_server.ingest_frame(session.session_id, frame)
    output = await webrtc_server.get_frame(session.session_id)

    assert output is not None
    assert output.sequence_number == 0


@pytest.mark.asyncio
async def test_server_stats(webrtc_server):
    """Test server statistics."""
    session = await webrtc_server.create_session()
    await webrtc_server.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    await webrtc_server.ingest_frame(session.session_id, frame)

    stats = await webrtc_server.get_server_stats()

    assert stats["total_sessions"] == 1
    assert stats["active_sessions"] == 1
    assert session.session_id in stats["sessions"]


@pytest.mark.asyncio
async def test_session_callbacks(webrtc_server):
    """Test server callbacks."""
    started_sessions = []
    closed_sessions = []
    received_frames = []

    webrtc_server.on_session_started = lambda sid: started_sessions.append(sid)
    webrtc_server.on_session_closed = lambda sid: closed_sessions.append(sid)
    webrtc_server.on_frame_received = (
        lambda sid, frame: received_frames.append((sid, frame))
    )

    session = await webrtc_server.create_session()
    await webrtc_server.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    await webrtc_server.ingest_frame(session.session_id, frame)
    await webrtc_server.close_session(session.session_id)

    assert len(started_sessions) == 1
    assert len(closed_sessions) == 1
    assert len(received_frames) == 1


@pytest.mark.asyncio
async def test_concurrent_sessions(webrtc_server):
    """Test concurrent session handling."""

    async def create_and_use_session(index: int):
        session = await webrtc_server.create_session()
        await webrtc_server.handle_offer(
            session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
        )

        frame = AudioFrame(
            timestamp=index * 960,
            sequence_number=index,
            data=f"frame{index}".encode(),
            sample_rate=48000,
        )

        await webrtc_server.ingest_frame(session.session_id, frame)
        output = await webrtc_server.get_frame(session.session_id)
        return output is not None

    # Create and use multiple sessions concurrently
    results = await asyncio.gather(
        *[create_and_use_session(i) for i in range(5)]
    )

    assert all(results)
    assert len(await webrtc_server.list_sessions()) == 5
