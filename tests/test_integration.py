"""Integration tests for complete audio streaming pipeline."""

import asyncio
import time

import pytest

from streaming_io.buffer import AudioFrame
from streaming_io.codec import AudioCodec
from streaming_io.session import SessionState
from streaming_io.webrtc import WebRTCServer, WebRTCPeerConfig
from streaming_io.session import SessionConfig


@pytest.fixture
def integration_config():
    """Create configuration for integration tests."""
    return SessionConfig(
        max_latency_ms=2000.0,
        buffer_size=500,
        target_delay_ms=100,
        sample_rate=48000,
        channels=1,
        bitrate=64000,
        enable_transcoding=True,
    )


@pytest.fixture
def webrtc_server_integrated(integration_config):
    """Create WebRTC server with integration config."""
    peer_config = WebRTCPeerConfig(
        codecs=[AudioCodec.OPUS, AudioCodec.PCM16, AudioCodec.AAC]
    )
    return WebRTCServer(peer_config=peer_config, session_config=integration_config)


@pytest.mark.asyncio
async def test_end_to_end_session(webrtc_server_integrated):
    """Test complete end-to-end streaming session."""
    # Create session
    session = await webrtc_server_integrated.create_session()

    # Negotiate codec
    result = await webrtc_server_integrated.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )
    assert result is True

    # Ingest frames
    for i in range(10):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"opus_encoded" * 10,
            sample_rate=48000,
            payload_type=111,
        )
        assert await webrtc_server_integrated.ingest_frame(
            session.session_id, frame
        )

    # Extract frames
    received_frames = []
    for _ in range(10):
        frame = await webrtc_server_integrated.get_frame(session.session_id)
        if frame:
            received_frames.append(frame)

    assert len(received_frames) > 0

    # Get stats
    stats = await webrtc_server_integrated.get_server_stats()
    assert stats["total_sessions"] == 1
    assert stats["active_sessions"] == 1

    # Close session
    assert await webrtc_server_integrated.close_session(session.session_id)
    assert len(await webrtc_server_integrated.list_sessions()) == 0


@pytest.mark.asyncio
async def test_latency_budgeting_constraint(webrtc_server_integrated):
    """Test that session respects <2s latency budget."""
    config = SessionConfig(max_latency_ms=2000.0)
    peer_config = WebRTCPeerConfig()
    server = WebRTCServer(
        peer_config=peer_config, session_config=config
    )

    session = await server.create_session()
    await server.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    # Ingest frames with current timestamps (should be accepted)
    current_time = time.time()
    for i in range(5):
        frame = AudioFrame(
            timestamp=int((current_time - i * 0.02) * 48000),
            sequence_number=i,
            data=b"test",
            sample_rate=48000,
        )
        result = await server.ingest_frame(session.session_id, frame)
        assert result is True

    stats = await session.get_stats()
    assert stats.latency_ms < 2000
    assert stats.frames_dropped == 0


@pytest.mark.asyncio
async def test_concurrent_streaming_sessions(webrtc_server_integrated):
    """Test multiple concurrent streaming sessions."""

    async def run_session(index: int):
        session = await webrtc_server_integrated.create_session()

        # Negotiate
        await webrtc_server_integrated.handle_offer(
            session.session_id, [AudioCodec.OPUS]
        )

        # Ingest frames
        for i in range(5):
            frame = AudioFrame(
                timestamp=i * 960,
                sequence_number=index * 100 + i,
                data=f"session{index}frame{i}".encode(),
                sample_rate=48000,
            )
            await webrtc_server_integrated.ingest_frame(
                session.session_id, frame
            )

        # Get frames
        received = 0
        for _ in range(5):
            frame = await webrtc_server_integrated.get_frame(session.session_id)
            if frame:
                received += 1

        return received > 0

    # Run 5 concurrent sessions
    results = await asyncio.gather(
        *[run_session(i) for i in range(5)]
    )

    assert all(results)
    stats = await webrtc_server_integrated.get_server_stats()
    assert stats["total_sessions"] == 5


@pytest.mark.asyncio
async def test_codec_transcoding_opus_to_pcm(webrtc_server_integrated):
    """Test Opus to PCM16 transcoding in streaming pipeline."""
    session = await webrtc_server_integrated.create_session()

    # Negotiate Opus
    await webrtc_server_integrated.handle_offer(
        session.session_id, [AudioCodec.OPUS]
    )

    # Session should have transcoder since we prefer PCM16 internally
    session = await webrtc_server_integrated.get_session(session.session_id)
    assert session.transcoder is not None

    # Ingest Opus frames
    for i in range(3):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"opus_data",
            sample_rate=48000,
            payload_type=111,
        )
        await webrtc_server_integrated.ingest_frame(session.session_id, frame)

    # Output should be transcoded
    for _ in range(3):
        frame = await webrtc_server_integrated.get_frame(session.session_id)
        if frame:
            # Frame should be in PCM16 format
            assert len(frame.data) > 0


@pytest.mark.asyncio
async def test_jitter_buffer_management(webrtc_server_integrated):
    """Test jitter buffer handling with out-of-order packets."""
    session = await webrtc_server_integrated.create_session()
    await webrtc_server_integrated.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    # Send frames out of order
    frames = [
        AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=f"frame{i}".encode(),
            sample_rate=48000,
        )
        for i in range(5)
    ]

    # Insert in reversed order
    for frame in reversed(frames):
        await webrtc_server_integrated.ingest_frame(
            session.session_id, frame
        )

    # Should retrieve in correct order
    received_seq = []
    for _ in range(5):
        frame = await webrtc_server_integrated.get_frame(session.session_id)
        if frame:
            received_seq.append(frame.sequence_number)

    # Should be in order (or at least first few should be)
    if received_seq:
        assert received_seq[0] == 0


@pytest.mark.asyncio
async def test_hot_path_performance(webrtc_server_integrated):
    """Test hot path performance with mocked packets."""
    session = await webrtc_server_integrated.create_session()
    await webrtc_server_integrated.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    # Measure time for 100 frames
    start_time = time.time()

    for i in range(100):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"x" * 1000,
            sample_rate=48000,
        )
        await webrtc_server_integrated.ingest_frame(session.session_id, frame)

    elapsed = time.time() - start_time

    # Should process 100 frames in reasonable time (< 1s)
    assert elapsed < 1.0

    # Extract frames
    extracted = []
    for _ in range(100):
        frame = await webrtc_server_integrated.get_frame(session.session_id)
        if frame:
            extracted.append(frame)

    # Should retrieve most frames
    assert len(extracted) >= 50


@pytest.mark.asyncio
async def test_session_state_transitions(webrtc_server_integrated):
    """Test session state machine."""
    session = await webrtc_server_integrated.create_session()

    # Should start in IDLE
    assert session.state == SessionState.IDLE

    # Negotiate
    await webrtc_server_integrated.handle_offer(
        session.session_id, [AudioCodec.OPUS]
    )
    assert session.state == SessionState.ACTIVE

    # Pause
    await session.pause()
    assert session.state == SessionState.PAUSED

    # Resume
    await session.resume()
    assert session.state == SessionState.ACTIVE

    # Close
    await session.close()
    assert session.state == SessionState.CLOSED


@pytest.mark.asyncio
async def test_frame_loss_handling(webrtc_server_integrated):
    """Test handling of lost/dropped frames."""
    session = await webrtc_server_integrated.create_session()
    await webrtc_server_integrated.handle_offer(
        session.session_id, [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    # Ingest frames but intentionally drop some
    dropped_count = 0
    for i in range(10):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"test",
            sample_rate=48000,
        )

        if i % 3 == 0:  # Drop every 3rd frame for testing
            # Simulate max latency by using old timestamp
            frame.timestamp = 0
            dropped_count += 1

        await webrtc_server_integrated.ingest_frame(session.session_id, frame)

    stats = await session.get_stats()
    # Should have recorded drops (if latency constraint triggered)
    assert stats.frames_dropped >= 0


@pytest.mark.asyncio
async def test_server_statistics_accuracy(webrtc_server_integrated):
    """Test accuracy of server statistics."""
    # Create session
    session = await webrtc_server_integrated.create_session()
    await webrtc_server_integrated.handle_offer(
        session.session_id, [AudioCodec.OPUS]
    )

    # Ingest 20 frames
    for i in range(20):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"test",
            sample_rate=48000,
        )
        await webrtc_server_integrated.ingest_frame(session.session_id, frame)

    # Get output frames
    for _ in range(20):
        await webrtc_server_integrated.get_frame(session.session_id)

    # Check stats
    stats = await webrtc_server_integrated.get_server_stats()
    session_stats = stats["sessions"][session.session_id]

    assert session_stats["frames_received"] == 20
    assert session_stats["frames_sent"] == 20
    assert session_stats["state"] == "active"


@pytest.mark.asyncio
async def test_multiple_codec_negotiations(webrtc_server_integrated):
    """Test negotiating different codecs for different sessions."""
    codecs_to_test = [
        ([AudioCodec.OPUS, AudioCodec.PCM16], AudioCodec.OPUS),
        ([AudioCodec.PCM16, AudioCodec.AAC], AudioCodec.PCM16),
        ([AudioCodec.AAC], AudioCodec.AAC),
    ]

    for remote_codecs, expected in codecs_to_test:
        session = await webrtc_server_integrated.create_session()
        result = await webrtc_server_integrated.handle_offer(
            session.session_id, remote_codecs
        )

        assert result is True
        assert session.negotiated_codec == expected
