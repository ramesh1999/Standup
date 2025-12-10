"""Tests for jitter buffer."""

import asyncio
import pytest

from streaming_io.buffer import AudioFrame, JitterBuffer


@pytest.fixture
def jitter_buffer():
    """Create a jitter buffer for testing."""
    return JitterBuffer(max_size=100, target_delay_ms=100, max_delay_ms=500)


@pytest.mark.asyncio
async def test_buffer_put_get(jitter_buffer):
    """Test basic put and get operations."""
    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    await jitter_buffer.put(frame)
    retrieved = await asyncio.wait_for(jitter_buffer.get(), timeout=0.5)

    assert retrieved is not None
    assert retrieved.sequence_number == 0
    assert retrieved.data == b"test"


@pytest.mark.asyncio
async def test_buffer_sequence_ordering(jitter_buffer):
    """Test that frames are retrieved in sequence order."""
    frames = [
        AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=f"frame{i}".encode(),
            sample_rate=48000,
        )
        for i in range(5)
    ]

    # Insert in random order
    for frame in [frames[2], frames[0], frames[3], frames[1], frames[4]]:
        await jitter_buffer.put(frame)

    # Should retrieve in order
    for i in range(5):
        frame = await asyncio.wait_for(jitter_buffer.get(), timeout=0.5)
        assert frame is not None
        assert frame.sequence_number == i


@pytest.mark.asyncio
async def test_buffer_duplicate_handling(jitter_buffer):
    """Test that duplicate frames are ignored."""
    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test",
        sample_rate=48000,
    )

    await jitter_buffer.put(frame)
    await jitter_buffer.put(frame)  # Duplicate

    stats = await jitter_buffer.get_stats()
    assert stats["buffered_frames"] == 1


@pytest.mark.asyncio
async def test_buffer_max_size(jitter_buffer):
    """Test that buffer respects max size."""
    for i in range(150):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"x",
            sample_rate=48000,
        )
        await jitter_buffer.put(frame)

    stats = await jitter_buffer.get_stats()
    assert stats["buffered_frames"] <= jitter_buffer.max_size


@pytest.mark.asyncio
async def test_buffer_timeout(jitter_buffer):
    """Test that get times out when no frames available."""
    result = await jitter_buffer.get(timeout=0.01)
    assert result is None


@pytest.mark.asyncio
async def test_buffer_flush(jitter_buffer):
    """Test flushing buffer."""
    for i in range(5):
        frame = AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"x",
            sample_rate=48000,
        )
        await jitter_buffer.put(frame)

    await jitter_buffer.flush()
    stats = await jitter_buffer.get_stats()
    assert stats["buffered_frames"] == 0


@pytest.mark.asyncio
async def test_buffer_stats(jitter_buffer):
    """Test buffer statistics."""
    stats = await jitter_buffer.get_stats()

    assert stats["max_size"] == 100
    assert stats["target_delay_ms"] == 100
    assert stats["max_delay_ms"] == 500
    assert stats["buffered_frames"] == 0


@pytest.mark.asyncio
async def test_audio_frame_duration(jitter_buffer):
    """Test audio frame duration calculation."""
    # 960 samples at 48kHz = 20ms
    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"x" * 1920,  # 960 samples * 2 bytes
        sample_rate=48000,
    )

    assert abs(frame.duration_ms - 20.0) < 0.1
