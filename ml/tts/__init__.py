"""
Text-to-Speech (TTS) module with speaker cloning
"""

from .orchestrator import TTSOrchestrator
from .speaker_encoder import SpeakerEncoder
from .glow_tts import GlowTTSModel
from .vocoder import HiFiGANVocoder
from .cloning import SpeakerCloningPipeline

__all__ = [
    "TTSOrchestrator",
    "SpeakerEncoder",
    "GlowTTSModel",
    "HiFiGANVocoder",
    "SpeakerCloningPipeline",
]
