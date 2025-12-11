"""Voice cloning package with real speaker profile extraction."""

__version__ = "0.1.0"

from voice_cloning.speaker_encoder import SpeakerEncoder
from voice_cloning.speaker_manager import SpeakerManager
from voice_cloning.voice_analyzer import VoiceAnalyzer

__all__ = [
    "SpeakerEncoder",
    "SpeakerManager",
    "VoiceAnalyzer",
]
