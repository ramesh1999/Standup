"""Tests for codec negotiation."""

import pytest

from streaming_io.codec import AudioCodec, CodecNegotiator, CodecParams


def test_codec_params_creation():
    """Test CodecParams initialization."""
    params = CodecParams(
        codec=AudioCodec.OPUS,
        sample_rate=48000,
        channels=2,
        bitrate=128000,
    )

    assert params.codec == AudioCodec.OPUS
    assert params.sample_rate == 48000
    assert params.channels == 2
    assert params.bitrate == 128000


def test_codec_negotiator_creation():
    """Test CodecNegotiator initialization."""
    negotiator = CodecNegotiator()
    assert len(negotiator.supported_codecs) > 0


def test_codec_negotiation_no_common_codec():
    """Test negotiation with no common codec."""
    negotiator = CodecNegotiator(supported_codecs=[AudioCodec.OPUS])
    result = negotiator.negotiate([AudioCodec.MP3, AudioCodec.AAC])

    assert result is None


def test_codec_negotiation_single_common():
    """Test negotiation with single common codec."""
    negotiator = CodecNegotiator(
        supported_codecs=[AudioCodec.OPUS, AudioCodec.PCM16]
    )
    result = negotiator.negotiate([AudioCodec.PCM16, AudioCodec.MP3])

    assert result == AudioCodec.PCM16


def test_codec_negotiation_multiple_common():
    """Test negotiation with multiple common codecs."""
    negotiator = CodecNegotiator(
        supported_codecs=[AudioCodec.OPUS, AudioCodec.PCM16, AudioCodec.AAC]
    )
    result = negotiator.negotiate(
        [AudioCodec.PCM16, AudioCodec.OPUS, AudioCodec.MP3]
    )

    # Should prefer Opus based on preference order
    assert result == AudioCodec.OPUS


def test_codec_negotiation_preference_order():
    """Test that negotiation respects preference order."""
    negotiator = CodecNegotiator()

    # Opus should be preferred over PCM16
    common_codecs = [AudioCodec.PCM16, AudioCodec.OPUS]
    result = negotiator.negotiate(common_codecs)
    assert result == AudioCodec.OPUS


def test_codec_params_opus():
    """Test Opus codec parameters."""
    negotiator = CodecNegotiator()
    params = negotiator.get_codec_params(AudioCodec.OPUS)

    assert params.codec == AudioCodec.OPUS
    assert params.bitrate == 64000
    assert params.sample_rate == 48000


def test_codec_params_pcm16():
    """Test PCM16 codec parameters."""
    negotiator = CodecNegotiator()
    params = negotiator.get_codec_params(AudioCodec.PCM16)

    assert params.codec == AudioCodec.PCM16
    assert params.sample_rate == 48000
    # PCM16 at 48kHz mono: 48000 * 2 bytes * 1 channel
    assert params.bitrate == 768000


def test_codec_params_aac():
    """Test AAC codec parameters."""
    negotiator = CodecNegotiator()
    params = negotiator.get_codec_params(AudioCodec.AAC)

    assert params.codec == AudioCodec.AAC
    assert params.bitrate == 128000


def test_codec_params_mp3():
    """Test MP3 codec parameters."""
    negotiator = CodecNegotiator()
    params = negotiator.get_codec_params(AudioCodec.MP3)

    assert params.codec == AudioCodec.MP3
    assert params.bitrate == 128000
    assert params.sample_rate == 44100


def test_codec_limited_support():
    """Test negotiator with limited codec support."""
    negotiator = CodecNegotiator(supported_codecs=[AudioCodec.OPUS])

    # Can only negotiate if OPUS is available
    result = negotiator.negotiate([AudioCodec.OPUS])
    assert result == AudioCodec.OPUS

    result = negotiator.negotiate([AudioCodec.PCM16])
    assert result is None


def test_codec_enum_values():
    """Test AudioCodec enum values."""
    assert AudioCodec.OPUS.value == "opus"
    assert AudioCodec.PCM16.value == "pcm16"
    assert AudioCodec.AAC.value == "aac"
    assert AudioCodec.MP3.value == "mp3"
