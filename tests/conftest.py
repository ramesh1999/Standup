import numpy as np
import pytest


@pytest.fixture
def sample_rate():
    """Standard sample rate for tests."""
    return 16000


@pytest.fixture
def mono_audio(sample_rate):
    """Generate mono audio sample."""
    duration = 1.0  # 1 second
    freq = 440  # A4 note
    t = np.arange(int(sample_rate * duration)) / sample_rate
    audio = 0.3 * np.sin(2 * np.pi * freq * t)
    return audio.astype(np.float32)


@pytest.fixture
def stereo_audio(sample_rate):
    """Generate stereo audio sample."""
    duration = 1.0
    freq = 440
    t = np.arange(int(sample_rate * duration)) / sample_rate
    audio = 0.3 * np.sin(2 * np.pi * freq * t)
    stereo = np.stack([audio, audio * 0.8])
    return stereo.astype(np.float32)


@pytest.fixture
def mixed_audio(sample_rate):
    """Generate mixed audio with drums, bass, vocals, other."""
    duration = 2.0
    t = np.arange(int(sample_rate * duration)) / sample_rate

    # Drums: kick at low frequency, snare at higher frequency
    kick = 0.3 * np.sin(2 * np.pi * 60 * t) * (1 - np.exp(-t * 20))
    snare_times = np.array([0.5, 1.0, 1.5])
    snare = np.zeros_like(t)
    for snare_time in snare_times:
        mask = (t > snare_time) & (t < snare_time + 0.1)
        snare[mask] = 0.2 * np.sin(2 * np.pi * 200 * (t[mask] - snare_time))

    # Bass: low frequency
    bass = 0.2 * np.sin(2 * np.pi * 110 * t)

    # Vocals: mid-high frequency
    vocals = 0.25 * np.sin(2 * np.pi * 400 * t) * (1 + 0.3 * np.sin(2 * np.pi * 2 * t))

    # Other instruments: various frequencies
    other = (
        0.15 * np.sin(2 * np.pi * 250 * t) +
        0.1 * np.sin(2 * np.pi * 600 * t)
    )

    mixed = kick + snare + bass + vocals + other
    mixed = np.clip(mixed, -0.9, 0.9)
    return mixed.astype(np.float32)


@pytest.fixture
def silence(sample_rate):
    """Generate silence."""
    return np.zeros(int(sample_rate * 1.0), dtype=np.float32)


@pytest.fixture
def white_noise(sample_rate):
    """Generate white noise."""
    duration = 1.0
    noise = 0.1 * np.random.randn(int(sample_rate * duration))
    return noise.astype(np.float32)
