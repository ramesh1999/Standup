#!/usr/bin/env python3
"""
Example usage of real-time and batch ML pipelines.

NOTE: These examples require real ML models to be downloaded.
Set E2E_REAL_MODELS=1 environment variable to enable real model inference.
"""

import os


def demo_realtime_pipeline():
    """Demonstrate real-time meeting translation pipeline."""
    print("=" * 60)
    print("Real-Time Pipeline Demo")
    print("=" * 60)

    from src.pipelines.realtime_orchestrator import AudioChunk, create_realtime_pipeline
    import numpy as np

    pipeline = create_realtime_pipeline(
        source_lang="eng_Latn",
        target_lang="hin_Deva",
        device="cpu",
        checkpoint_dir="/tmp/demo_realtime",
    )

    sample_rate = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = 0.1 * np.sin(2 * np.pi * 220 * t).astype(np.float32)

    chunk = AudioChunk(data=audio, sample_rate=sample_rate, timestamp=0.0, speaker_id="SPEAKER_00")

    print(f"Processing audio chunk ({duration}s @ {sample_rate}Hz)")
    outputs = list(pipeline.process_audio_stream(iter([chunk])))
    print(f"Generated {len(outputs)} output segment(s)")

    for i, seg in enumerate(outputs):
        print(f"  Segment {i}: {seg.start:.2f}s - {seg.end:.2f}s, speaker={seg.speaker_id}")


def demo_batch_pipeline():
    """Demonstrate batch video dubbing pipeline."""
    print("\n" + "=" * 60)
    print("Batch Pipeline Demo")
    print("=" * 60)

    from src.pipelines.batch_orchestrator import create_batch_pipeline

    pipeline = create_batch_pipeline(
        source_lang="eng_Latn",
        target_lang="hin_Deva",
        device="cpu",
        checkpoint_dir="/tmp/demo_batch",
        queue_dir="/tmp/demo_queue",
    )

    test_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    print(f"Enqueuing video: {test_url}")

    job_id = pipeline.enqueue_video(test_url)
    print(f"Job ID: {job_id}")
    print("Job enqueued. Run pipeline.process_queue() to process.")


def demo_quality_validation():
    """Demonstrate quality metrics validation."""
    print("\n" + "=" * 60)
    print("Quality Validation Demo")
    print("=" * 60)

    from src.pipelines.quality_validator import QualityValidator

    test_metrics = {
        "wer": 0.025,
        "bleu": 0.82,
        "mos": 4.5,
        "music_preservation": 99.7,
    }

    print("Validating metrics:", test_metrics)
    report = QualityValidator.validate_all(test_metrics)
    print(f"Overall passed: {report.passed}")
    print(f"Message: {report.message}")


if __name__ == "__main__":
    print("ML Pipeline Examples")
    print("=" * 60)
    print()

    if os.environ.get("E2E_REAL_MODELS") != "1":
        print("NOTE: Running in demo mode (no real models loaded)")
        print("Set E2E_REAL_MODELS=1 to run with real ML model inference")
        print()

    demo_quality_validation()

    if os.environ.get("E2E_REAL_MODELS") == "1":
        demo_realtime_pipeline()
        demo_batch_pipeline()
    else:
        print("\nSkipping real-time and batch demos (E2E_REAL_MODELS not set)")
