"""Tests for HLS pipeline."""

import os
import tempfile
from pathlib import Path

import pytest

from streaming_io.hls import FFmpegHelper, HLSConfig, HLSPipeline


@pytest.fixture
def temp_output_dir():
    """Create temporary directory for HLS output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def hls_config(temp_output_dir):
    """Create HLS configuration."""
    return HLSConfig(
        output_dir=temp_output_dir,
        segment_duration=2.0,
        target_duration=4,
        max_segments=5,
    )


@pytest.fixture
def hls_pipeline(hls_config):
    """Create HLS pipeline."""
    return HLSPipeline(hls_config)


@pytest.mark.asyncio
async def test_hls_pipeline_creation(hls_pipeline, hls_config):
    """Test HLS pipeline initialization."""
    assert hls_pipeline.config == hls_config
    assert hls_pipeline.output_dir.exists()
    assert len(hls_pipeline.segments) == 0


@pytest.mark.asyncio
async def test_create_segment(hls_pipeline):
    """Test creating HLS segment."""
    segment_data = b"test audio segment data"
    segment_name = await hls_pipeline.create_segment(segment_data)

    assert segment_name == "segment_0.ts"
    assert segment_name in hls_pipeline.segments
    
    # Check file exists
    segment_path = hls_pipeline.output_dir / segment_name
    assert segment_path.exists()
    assert segment_path.read_bytes() == segment_data


@pytest.mark.asyncio
async def test_create_multiple_segments(hls_pipeline):
    """Test creating multiple segments."""
    for i in range(3):
        await hls_pipeline.create_segment(f"segment{i}".encode())

    assert len(hls_pipeline.segments) == 3
    assert hls_pipeline.segment_index == 3


@pytest.mark.asyncio
async def test_update_playlist(hls_pipeline):
    """Test playlist generation."""
    await hls_pipeline.create_segment(b"data1")
    await hls_pipeline.create_segment(b"data2")
    await hls_pipeline.update_playlist()

    playlist_path = hls_pipeline.output_dir / "stream.m3u8"
    assert playlist_path.exists()

    content = playlist_path.read_text()
    assert "#EXTM3U" in content
    assert "segment_0.ts" in content
    assert "segment_1.ts" in content


@pytest.mark.asyncio
async def test_playlist_format(hls_pipeline):
    """Test M3U8 playlist format."""
    await hls_pipeline.create_segment(b"data")
    await hls_pipeline.update_playlist()

    playlist_path = hls_pipeline.output_dir / "stream.m3u8"
    content = playlist_path.read_text()
    lines = content.split("\n")

    # Check M3U8 format
    assert lines[0] == "#EXTM3U"
    assert "#EXT-X-VERSION:3" in content
    assert "#EXT-X-TARGETDURATION:4" in content
    assert "#EXTINF:" in content


@pytest.mark.asyncio
async def test_max_segments(hls_pipeline):
    """Test that old segments are removed."""
    # Create more segments than max
    for i in range(8):
        await hls_pipeline.create_segment(f"data{i}".encode())

    # Should only keep max_segments
    assert len(hls_pipeline.segments) <= hls_pipeline.config.max_segments


@pytest.mark.asyncio
async def test_flush_segments(hls_pipeline):
    """Test flushing pipeline."""
    await hls_pipeline.create_segment(b"data1")
    await hls_pipeline.create_segment(b"data2")
    
    await hls_pipeline.flush()

    assert len(hls_pipeline.segments) == 0
    assert hls_pipeline.segment_index == 0


@pytest.mark.asyncio
async def test_get_current_segments(hls_pipeline):
    """Test getting current segments."""
    for i in range(3):
        await hls_pipeline.create_segment(f"data{i}".encode())

    segments = await hls_pipeline.get_current_segments()
    assert len(segments) == 3


def test_ffmpeg_encode_command():
    """Test FFmpeg encode command generation."""
    cmd = FFmpegHelper.get_encode_command(
        input_file="input.wav",
        output_file="output.aac",
        codec="aac",
        bitrate="128k",
    )

    assert "ffmpeg" in cmd
    assert "input.wav" in cmd
    assert "output.aac" in cmd
    assert "aac" in cmd
    assert "128k" in cmd


def test_ffmpeg_hls_command():
    """Test FFmpeg HLS command generation."""
    cmd = FFmpegHelper.get_hls_command(
        input_file="input.wav",
        output_dir="/tmp/hls",
        segment_duration=2,
    )

    assert "ffmpeg" in cmd
    assert "input.wav" in cmd
    assert "-f" in cmd
    assert "hls" in cmd
    assert "-hls_time" in cmd
    assert "2" in cmd


def test_ffmpeg_transcode_command():
    """Test FFmpeg transcode command generation."""
    cmd = FFmpegHelper.get_transcode_command(
        input_file="input.wav",
        output_file="output.opus",
        input_codec="wav",
        output_codec="opus",
        bitrate="64k",
    )

    assert "ffmpeg" in cmd
    assert "input.wav" in cmd
    assert "output.opus" in cmd
    assert "libopus" in cmd
    assert "64k" in cmd


def test_ffmpeg_transcode_aac():
    """Test FFmpeg transcode to AAC."""
    cmd = FFmpegHelper.get_transcode_command(
        input_file="input.wav",
        output_file="output.aac",
        input_codec="wav",
        output_codec="aac",
    )

    assert "aac" in cmd


def test_ffmpeg_transcode_mp3():
    """Test FFmpeg transcode to MP3."""
    cmd = FFmpegHelper.get_transcode_command(
        input_file="input.wav",
        output_file="output.mp3",
        input_codec="wav",
        output_codec="mp3",
    )

    assert "libmp3lame" in cmd
