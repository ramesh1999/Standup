#!/usr/bin/env python
"""
Example workflow demonstrating real music separation and preservation pipeline.

This script demonstrates:
1. Loading audio files
2. Separating music into stems using Demucs
3. Calculating quality metrics
4. Remixing with dubbed voice
5. Validating preservation quality
"""

import numpy as np
from pathlib import Path

from ml.music_separation.orchestrator import MusicSeparationOrchestrator
from ml.music_separation.metrics import MetricsCalculator
from ml.music_separation.preservation import MusicPreservationPipeline
from utils.audio import AudioProcessor


def create_example_audio(sample_rate: int = 16000, duration: float = 2.0) -> tuple:
    """Create synthetic example audio for demonstration."""
    num_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, num_samples)

    # Create synthetic music (drums, bass, vocals, other)
    kick = 0.2 * np.sin(2 * np.pi * 60 * t) * (1 + np.sin(2 * np.pi * 2 * t))
    bass = 0.15 * np.sin(2 * np.pi * 110 * t)
    vocals = 0.25 * (np.sin(2 * np.pi * 200 * t) + 0.5 * np.sin(2 * np.pi * 300 * t))
    other = 0.12 * np.sin(2 * np.pi * 400 * t)

    mixed = (kick + bass + vocals + other).astype(np.float32)
    mixed = mixed / (np.max(np.abs(mixed)) + 1e-8) * 0.9

    # Create dubbed voice (different from original vocals)
    dubbed = 0.2 * np.sin(2 * np.pi * 250 * t).astype(np.float32)

    return mixed, dubbed, sample_rate


def example_basic_separation():
    """Example 1: Basic music separation."""
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Basic Music Separation")
    print("=" * 80)

    try:
        import demucs.pretrained  # Check if demucs is available
        
        # Create example audio
        audio, _, sample_rate = create_example_audio()

        # Initialize separator
        print("\nInitializing Demucs model...")
        from ml.music_separation.demucs_model import DemucsModel

        separator = DemucsModel(device="cpu", model_name="htdemucs")
        separator.load_model()

        print("Separating audio into stems...")
        result = separator.separate(audio, sample_rate)

        print(f"\nSeparation Results:")
        print(f"  Vocals shape: {result.vocals.shape}")
        print(f"  Drums shape: {result.drums.shape}")
        print(f"  Bass shape: {result.bass.shape}")
        print(f"  Other shape: {result.other.shape}")
        print(f"  Processing time: {result.processing_time_ms:.2f} ms")

        # Calculate quality metrics
        stems = {
            "vocals": result.vocals,
            "drums": result.drums,
            "bass": result.bass,
            "other": result.other,
        }

        metrics = MetricsCalculator.calculate_separation_quality(stems, sample_rate)
        print(f"\nSeparation Quality Metrics:")
        print(f"  Overall Quality: {metrics.overall_quality:.4f}")
        print(f"  Average SNR: {metrics.avg_snr:.2f} dB")
        print(f"  Separation Cleanness: {metrics.separation_cleanness:.4f}")
        print(f"  Artifacts: {metrics.artifacts_present}")

    except ImportError:
        print("\nDEMUCS NOT INSTALLED: Skipping real separation example")
        print("Install with: pip install demucs")


def example_music_preservation():
    """Example 2: Music preservation with dubbed voice."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Music Preservation with Dubbed Voice")
    print("=" * 80)

    try:
        import demucs.pretrained  # Check if demucs is available

        # Create example audio
        audio, dubbed_voice, sample_rate = create_example_audio()

        # Initialize orchestrator
        print("\nInitializing orchestrator...")
        orchestrator = MusicSeparationOrchestrator(
            device="cpu",
            model_name="htdemucs",
            music_preservation_ratio=0.95,
            voice_attenuation_db=-6.0,
        )

        print("Separating and preserving music with dubbed voice...")
        remixed, result, preservation_metrics = orchestrator.separate_and_preserve(
            audio,
            dubbed_voice,
            sample_rate,
            normalize_output=True,
        )

        print(f"\nMusic Preservation Metrics:")
        print(f"  Preservation Ratio: {preservation_metrics.preservation_ratio:.4f}")
        print(f"  Frequency Preservation: {preservation_metrics.frequency_preservation:.4f}")
        print(f"  Dynamic Preservation: {preservation_metrics.dynamic_preservation:.4f}")
        print(f"  Volume Balance Score: {preservation_metrics.volume_balance_score:.4f}")
        print(f"  Timbre Similarity: {preservation_metrics.timbre_similarity:.4f}")
        print(f"  Artifacts Detected: {preservation_metrics.artifact_detected}")

        # Validate preservation
        is_acceptable = preservation_metrics.is_acceptable(
            min_preservation=0.99,
            no_artifacts=True,
        )
        print(f"  Meets Acceptance Criteria (>99%): {is_acceptable}")

        print(f"\nRemixed audio shape: {remixed.shape}")
        print(f"Output duration: {len(remixed) / sample_rate:.2f} seconds")

    except ImportError:
        print("\nDEMUCS NOT INSTALLED: Skipping music preservation example")
        print("Install with: pip install demucs")


def example_music_only_extraction():
    """Example 3: Extract music without vocals."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Music-Only Extraction")
    print("=" * 80)

    # Create example audio
    audio, _, sample_rate = create_example_audio()

    # Create synthetic separated stems (simulating Demucs output)
    duration = len(audio) / sample_rate
    num_samples = len(audio)
    t = np.linspace(0, duration, num_samples)

    stems = {
        "vocals": (0.25 * np.sin(2 * np.pi * 200 * t)).astype(np.float32),
        "drums": (0.2 * np.sin(2 * np.pi * 60 * t)).astype(np.float32),
        "bass": (0.15 * np.sin(2 * np.pi * 110 * t)).astype(np.float32),
        "other": (0.12 * np.sin(2 * np.pi * 400 * t)).astype(np.float32),
    }

    print("\nExtracting music (removing vocals)...")
    pipeline = MusicPreservationPipeline()
    music_only = pipeline.extract_music_only(stems)

    print(f"Music-only audio shape: {music_only.shape}")
    print(f"Original mix RMS: {np.sqrt(np.mean(audio**2)):.4f}")
    print(f"Music-only RMS: {np.sqrt(np.mean(music_only**2)):.4f}")

    # Calculate energy ratio
    original_energy = np.sqrt(np.mean(audio**2))
    music_energy = np.sqrt(np.mean(music_only**2))
    energy_ratio = music_energy / original_energy
    print(f"Energy ratio (music/original): {energy_ratio:.4f}")


def example_edge_cases():
    """Example 4: Edge case handling."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Edge Case Handling")
    print("=" * 80)

    sample_rate = 16000
    duration = 2.0
    num_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, num_samples)

    # Test 1: Music without speech
    print("\nTest 1: Music without speech (instrumental)...")
    music_only_audio = (
        0.2 * np.sin(2 * np.pi * 100 * t) +
        0.15 * np.sin(2 * np.pi * 110 * t) +
        0.12 * np.sin(2 * np.pi * 400 * t)
    ).astype(np.float32)

    stems = {
        "vocals": np.zeros_like(music_only_audio),
        "drums": 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32),
        "bass": 0.15 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
        "other": 0.12 * np.sin(2 * np.pi * 400 * t).astype(np.float32),
    }

    pipeline = MusicPreservationPipeline()
    dubbed_voice = np.zeros_like(music_only_audio)

    remixed = pipeline.remix_with_separation(
        music_only_audio,
        dubbed_voice,
        stems,
        sample_rate,
    )
    print(f"  Result: Successfully handled music without speech")
    print(f"  Output shape: {remixed.shape}")

    # Test 2: Speech without music
    print("\nTest 2: Speech without music...")
    speech_audio = (
        0.3 * np.sin(2 * np.pi * 200 * t) +
        0.2 * np.sin(2 * np.pi * 300 * t)
    ).astype(np.float32)

    dubbed_voice = 0.25 * np.sin(2 * np.pi * 250 * t).astype(np.float32)

    stems = {
        "vocals": speech_audio,
        "drums": np.zeros_like(speech_audio),
        "bass": np.zeros_like(speech_audio),
        "other": np.zeros_like(speech_audio),
    }

    remixed = pipeline.remix_with_separation(
        speech_audio,
        dubbed_voice,
        stems,
        sample_rate,
    )
    print(f"  Result: Successfully handled speech without music")
    print(f"  Output shape: {remixed.shape}")

    # Test 3: Overlapping music and speech
    print("\nTest 3: Overlapping music and speech...")
    music = 0.2 * np.sin(2 * np.pi * 100 * t).astype(np.float32)
    speech = 0.25 * np.sin(2 * np.pi * 250 * t).astype(np.float32)
    mixed_audio = (music + speech).astype(np.float32)

    stems = {
        "vocals": speech,
        "drums": 0.1 * np.sin(2 * np.pi * 60 * t).astype(np.float32),
        "bass": 0.1 * np.sin(2 * np.pi * 110 * t).astype(np.float32),
        "other": music,
    }

    new_speech = 0.2 * np.sin(2 * np.pi * 280 * t).astype(np.float32)

    remixed = pipeline.remix_with_separation(
        mixed_audio,
        new_speech,
        stems,
        sample_rate,
    )
    print(f"  Result: Successfully handled overlapping music and speech")
    print(f"  Output shape: {remixed.shape}")


def example_quality_metrics():
    """Example 5: Quality metrics analysis."""
    print("\n" + "=" * 80)
    print("EXAMPLE 5: Quality Metrics Analysis")
    print("=" * 80)

    sample_rate = 16000
    duration = 1.0
    num_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, num_samples)

    # Create test audio
    original = (
        0.2 * np.sin(2 * np.pi * 100 * t) +
        0.15 * np.sin(2 * np.pi * 110 * t) +
        0.25 * np.sin(2 * np.pi * 200 * t) +
        0.12 * np.sin(2 * np.pi * 400 * t)
    ).astype(np.float32)

    # Create preserved version (with very small perturbation)
    preserved = original + np.random.randn(len(original)) * 0.005
    preserved = preserved.astype(np.float32)

    calculator = MetricsCalculator()

    print("\nCalculating music preservation metrics...")
    metrics = calculator.calculate_music_preservation(original, preserved, sample_rate)

    print(f"  Preservation Ratio: {metrics.preservation_ratio:.4f}")
    print(f"  Frequency Preservation: {metrics.frequency_preservation:.4f}")
    print(f"  Dynamic Preservation: {metrics.dynamic_preservation:.4f}")
    print(f"  Volume Balance: {metrics.volume_balance_score:.4f}")
    print(f"  Timbre Similarity: {metrics.timbre_similarity:.4f}")
    print(f"  Noise Floor: {metrics.frequency_noise_floor:.2f} dB")
    print(f"  Artifacts: {metrics.artifact_types}")

    # Test acceptance
    is_acceptable = metrics.is_acceptable(min_preservation=0.99)
    print(f"  Acceptable (>99%): {is_acceptable}")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("REAL MUSIC SEPARATION WITH MUSIC PRESERVATION - EXAMPLE WORKFLOW")
    print("=" * 80)

    # Run examples
    example_basic_separation()
    example_music_preservation()
    example_music_only_extraction()
    example_edge_cases()
    example_quality_metrics()

    print("\n" + "=" * 80)
    print("EXAMPLES COMPLETED")
    print("=" * 80)
    print("\nFor more information, see README.md or run: pytest tests/ -v")


if __name__ == "__main__":
    main()
