"""Tests for audio stream sessions."""

import pytest

from streaming_io.buffer import AudioFrame
from streaming_io.codec import AudioCodec
from streaming_io.session import AudioStreamSession, SessionConfig, SessionState


@pytest.fixture
def session_config():
    """Create session configuration."""
    return SessionConfig(
        max_latency_ms=2000.0,
        buffer_size=100,
        target_delay_ms=100,
        sample_rate=48000,
    )


@pytest.fixture
def session(session_config):
    """Create audio stream session."""
    return AudioStreamSession(config=session_config)


@pytest.mark.asyncio
async def test_session_creation(session):
    """Test session initialization."""
    assert session.state == SessionState.IDLE
    assert session.negotiated_codec is None
    assert session.frames_received == 0
    assert session.frames_sent == 0


@pytest.mark.asyncio
async def test_session_codec_negotiation(session):
    """Test codec negotiation."""
    result = await session.negotiate_codec(
        [AudioCodec.OPUS, AudioCodec.PCM16]
    )

    assert result is True
    assert session.negotiated_codec == AudioCodec.OPUS
    assert session.state == SessionState.ACTIVE


@pytest.mark.asyncio
async def test_session_negotiation_no_common_codec(session):
    """Test negotiation failure with no common codec."""
    # Limit session to only support Opus
    session.codec_negotiator.supported_codecs = [AudioCodec.OPUS]

    result = await session.negotiate_codec([AudioCodec.AAC, AudioCodec.MP3])

    assert result is False
    assert session.state == SessionState.CLOSED


@pytest.mark.asyncio
async def test_session_ingest_frame_not_active(session):
    """Test ingesting frame when session not active."""
    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    result = await session.ingest_frame(frame)
    assert result is False
    assert session.frames_dropped == 1


@pytest.mark.asyncio
async def test_session_ingest_frame_active(session):
    """Test ingesting frame in active session."""
    await session.negotiate_codec([AudioCodec.OPUS, AudioCodec.PCM16])

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    result = await session.ingest_frame(frame)
    assert result is True
    assert session.frames_received == 1


@pytest.mark.asyncio
async def test_session_output_frame(session):
    """Test getting output frame."""
    await session.negotiate_codec([AudioCodec.OPUS, AudioCodec.PCM16])

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    await session.ingest_frame(frame)
    output = await session.get_output_frame()

    assert output is not None
    assert output.sequence_number == 0
    assert session.frames_sent == 1


@pytest.mark.asyncio
async def test_session_pause_resume(session):
    """Test pausing and resuming session."""
    await session.negotiate_codec([AudioCodec.OPUS, AudioCodec.PCM16])

    await session.pause()
    assert session.state == SessionState.PAUSED

    await session.resume()
    assert session.state == SessionState.ACTIVE


@pytest.mark.asyncio
async def test_session_close(session):
    """Test closing session."""
    await session.negotiate_codec([AudioCodec.OPUS, AudioCodec.PCM16])
    await session.close()

    assert session.state == SessionState.CLOSED


@pytest.mark.asyncio
async def test_session_stats(session):
    """Test session statistics."""
    await session.negotiate_codec([AudioCodec.OPUS, AudioCodec.PCM16])

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    await session.ingest_frame(frame)
    await session.get_output_frame()

    stats = await session.get_stats()

    assert stats.session_id == session.session_id
    assert stats.state == SessionState.ACTIVE
    assert stats.frames_received == 1
    assert stats.frames_sent == 1
    assert stats.negotiated_codec == AudioCodec.OPUS


@pytest.mark.asyncio
async def test_session_latency_constraint(session):
    """Test that frames exceeding max latency are dropped."""
    config = SessionConfig(max_latency_ms=100.0)
    session = AudioStreamSession(config=config)

    await session.negotiate_codec([AudioCodec.OPUS, AudioCodec.PCM16])

    # Create frame with very old timestamp
    import time

    old_time = (time.time() - 1.0) * 48000  # 1 second ago
    frame = AudioFrame(
        timestamp=int(old_time),
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    result = await session.ingest_frame(frame)
    # Frame should be dropped due to latency
    assert result is False
    assert session.frames_dropped == 1


@pytest.mark.asyncio
async def test_session_transcoding(session):
    """Test session with transcoding enabled."""
    assert session.config.enable_transcoding is True

    await session.negotiate_codec([AudioCodec.OPUS])

    # Transcoder should be created
    assert session.transcoder is not None


@pytest.mark.asyncio
async def test_session_no_transcoding(session):
    """Test session without transcoding."""
    session.config.enable_transcoding = False

    await session.negotiate_codec([AudioCodec.OPUS])

    # Transcoder should not be created
    assert session.transcoder is None


@pytest.mark.asyncio
async def test_session_is_active(session):
    """Test is_active check."""
    assert not session.is_active()

    await session.negotiate_codec([AudioCodec.OPUS])
    assert session.is_active()

    await session.close()
    assert not session.is_active()


@pytest.mark.asyncio
async def test_concurrent_frame_ingestion(session):
    """Test concurrent frame ingestion."""
    import asyncio

    await session.negotiate_codec([AudioCodec.OPUS, AudioCodec.PCM16])

    async def ingest_frame(seq: int):
        frame = AudioFrame(
            timestamp=seq * 960,
            sequence_number=seq,
            data=f"frame{seq}".encode(),
            sample_rate=48000,
        )
        return await session.ingest_frame(frame)

    # Ingest frames concurrently
    results = await asyncio.gather(*[ingest_frame(i) for i in range(10)])

    assert all(results)
    assert session.frames_received == 10


@pytest.mark.asyncio
async def test_session_jitter_calculation(session):
    """Test jitter calculation in statistics."""
    await session.negotiate_codec([AudioCodec.OPUS])

    # Ingest multiple frames
    for i in range(5):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"test",
            sample_rate=48000,
        )
        await session.ingest_frame(frame)

    stats = await session.get_stats()
    # Should have calculated jitter
    assert stats.jitter_ms >= 0
