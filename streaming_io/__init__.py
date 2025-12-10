"""Audio streaming I/O module.

Provides abstractions for audio streaming with WebRTC ingestion,
HLS output, codec negotiation, and buffer management.
"""

from streaming_io.session import AudioStreamSession
from streaming_io.buffer import JitterBuffer
from streaming_io.codec import AudioCodec, CodecNegotiator
from streaming_io.transcoding import Transcoder

__all__ = [
    "AudioStreamSession",
    "JitterBuffer",
    "AudioCodec",
    "CodecNegotiator",
    "Transcoder",
]

__version__ = "0.1.0"
