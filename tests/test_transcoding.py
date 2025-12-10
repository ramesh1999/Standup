"""Tests for audio transcoding."""

import pytest

from streaming_io.buffer import AudioFrame
from streaming_io.codec import AudioCodec
from streaming_io.transcoding import Transcoder, TranscodingConfig


@pytest.fixture
def opus_to_pcm_transcoder():
    """Create Opus to PCM16 transcoder."""
    return Transcoder.create_opus_to_pcm16()


@pytest.fixture
def pcm_to_opus_transcoder():
    """Create PCM16 to Opus transcoder."""
    return Transcoder.create_pcm16_to_opus()


def test_transcoder_creation():
    """Test transcoder initialization."""
    config = TranscodingConfig(
        input_codec=AudioCodec.OPUS,
        output_codec=AudioCodec.PCM16,
    )
    transcoder = Transcoder(config)

    assert transcoder.config.input_codec == AudioCodec.OPUS
    assert transcoder.config.output_codec == AudioCodec.PCM16


def test_transcoder_can_transcode():
    """Test transcoding path support."""
    transcoder = Transcoder.create_opus_to_pcm16()

    assert transcoder.can_transcode(AudioCodec.OPUS, AudioCodec.PCM16)
    assert transcoder.can_transcode(AudioCodec.PCM16, AudioCodec.OPUS)
    assert not transcoder.can_transcode(AudioCodec.AAC, AudioCodec.MP3)


def test_transcoder_payload_type():
    """Test RTP payload type mapping."""
    transcoder = Transcoder.create_opus_to_pcm16()

    assert transcoder._get_payload_type(AudioCodec.OPUS) == 111
    assert transcoder._get_payload_type(AudioCodec.PCM16) == 0


@pytest.mark.asyncio
async def test_transcode_frame_identity(opus_to_pcm_transcoder):
    """Test transcoding when no conversion needed."""
    config = TranscodingConfig(
        input_codec=AudioCodec.PCM16,
        output_codec=AudioCodec.PCM16,
    )
    transcoder = Transcoder(config)

    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"test data",
        sample_rate=48000,
    )

    output = await transcoder.transcode_frame(frame)
    assert output.data == frame.data


@pytest.mark.asyncio
async def test_transcode_opus_to_pcm(opus_to_pcm_transcoder):
    """Test Opus to PCM16 transcoding."""
    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"opus encoded data",
        sample_rate=48000,
        payload_type=111,
    )

    output = await opus_to_pcm_transcoder.transcode_frame(frame)

    assert output.sequence_number == frame.sequence_number
    assert output.sample_rate == 48000
    assert len(output.data) > 0


@pytest.mark.asyncio
async def test_transcode_pcm_to_opus(pcm_to_opus_transcoder):
    """Test PCM16 to Opus transcoding."""
    frame = AudioFrame(
        timestamp=0,
        sequence_number=0,
        data=b"x" * 1920,  # PCM16 data
        sample_rate=48000,
        payload_type=0,
    )

    output = await pcm_to_opus_transcoder.transcode_frame(frame)

    assert output.sequence_number == frame.sequence_number
    assert output.sample_rate == 48000
    # Opus should be smaller than PCM
    assert len(output.data) < len(frame.data)


@pytest.mark.asyncio
async def test_transcode_stream(opus_to_pcm_transcoder):
    """Test transcoding multiple frames."""
    frames = [
        AudioFrame(
            timestamp=i * 960,
            sequence_number=i,
            data=b"opus" * 10,
            sample_rate=48000,
        )
        for i in range(5)
    ]

    output_frames = await opus_to_pcm_transcoder.transcode_stream(frames)

    assert len(output_frames) == len(frames)
    for i, output in enumerate(output_frames):
        assert output.sequence_number == i
        assert len(output.data) > 0


def test_transcoding_config():
    """Test TranscodingConfig."""
    config = TranscodingConfig(
        input_codec=AudioCodec.OPUS,
        output_codec=AudioCodec.PCM16,
        input_sample_rate=48000,
        output_sample_rate=48000,
        bitrate=64000,
    )

    assert config.input_codec == AudioCodec.OPUS
    assert config.output_codec == AudioCodec.PCM16
    assert config.bitrate == 64000


def test_create_preset_transcoders():
    """Test preset transcoder creation."""
    opus_to_pcm = Transcoder.create_opus_to_pcm16()
    assert opus_to_pcm.config.input_codec == AudioCodec.OPUS
    assert opus_to_pcm.config.output_codec == AudioCodec.PCM16

    pcm_to_opus = Transcoder.create_pcm16_to_opus()
    assert pcm_to_opus.config.input_codec == AudioCodec.PCM16
    assert pcm_to_opus.config.output_codec == AudioCodec.OPUS
