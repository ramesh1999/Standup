# Architecture: End-to-End ML Orchestration

This document describes the architecture of the real-time and batch ML pipelines for audio/video translation with voice cloning.

## Overview

The system integrates **real ML models** (no mocks) into two complete workflows:

1. **Real-time Pipeline**: Live audio → ASR → NMT → Voice Cloning → TTS → Output
2. **Batch Pipeline**: Video → Extract Audio → Music Separation → ASR → NMT → Voice Cloning → TTS → Remix → Video

## Component Stack

### Core Models

| Component | Model | Purpose |
|-----------|-------|---------|
| ASR | Whisper (OpenAI) | Automatic Speech Recognition |
| NMT | NLLB-200 (Meta) | Neural Machine Translation (100+ languages) |
| Voice Extraction | Resemblyzer | Speaker embedding extraction |
| TTS | Glow-TTS + HiFi-GAN (Coqui.ai) | Text-to-Speech synthesis |
| Music Separation | Demucs (Meta) | Source separation (vocals/music) |
| Speaker Diarization | pyannote.audio | Multi-speaker identification |

### Architecture Layers

```
┌─────────────────────────────────────────────────────────┐
│                   Application Layer                      │
│  (RealtimePipeline, BatchVideoPipeline)                 │
└─────────────────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────┐
│                   Orchestration Layer                    │
│  (JobCheckpointStore, FileQueue, PipelineStep)          │
└─────────────────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────┐
│                     Model Layer                          │
│  (WhisperASRStep, NLLBTranslationStep, etc.)            │
└─────────────────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────┐
│                   Quality Validation                     │
│  (WER, BLEU, MOS, Music Preservation)                   │
└─────────────────────────────────────────────────────────┘
```

## Real-Time Pipeline

### Flow

```
Audio Chunk (16kHz PCM)
    ↓
[Speaker Extraction] → Store embedding per speaker
    ↓
[Whisper ASR] → Transcription
    ↓
[NLLB Translation] → Target language text
    ↓
[Glow-TTS/HiFi-GAN] → Synthesized audio (with voice cloning)
    ↓
Output Segment
```

### Key Features

- **Streaming**: Processes audio chunks as they arrive
- **Multi-speaker**: Extracts and clones each speaker independently
- **Checkpointing**: Saves speaker embeddings to avoid re-extraction
- **Thread-safe**: Background worker thread for async processing

### Code Structure

```
src/pipelines/realtime_orchestrator.py
├── AudioChunk (dataclass)
├── SynthesizedSegment (dataclass)
├── RealtimeAudioBuffer (circular buffer)
├── WhisperASRStep
├── NLLBTranslationStep
├── SpeakerExtractionStep
├── GlowTTSHiFiGANStep
└── RealtimePipeline
    ├── process_audio_stream() - sync processing
    ├── start_stream() / stop_stream() - async processing
    ├── add_audio_chunk() - queue input
    └── get_output_segment() - retrieve output
```

## Batch Pipeline

### Flow

```
YouTube/Instagram URL
    ↓
[yt-dlp Download] → Video file
    ↓
[FFmpeg Extract] → Audio track
    ↓
[Demucs Separation] → Vocals + Music
    ↓
[pyannote Diarization] → Speaker segments
    ↓
[Whisper ASR] → Transcription (aligned with speakers)
    ↓
[For each speaker segment]
    ├── Extract voice → Speaker embedding
    ├── [NLLB Translation] → Translated text
    └── [Glow-TTS/HiFi-GAN] → Synthesized speech
    ↓
[Remix] → Combine dubbed speech + original music
    ↓
[FFmpeg Mux] → Final dubbed video
```

### Key Features

- **Resumable**: Full checkpointing - can resume from any step
- **Queue-based**: Enqueue multiple jobs for batch processing
- **Multi-speaker**: Diarizes and clones each speaker independently
- **Music preservation**: Separates and remixes music track
- **Quality validation**: WER, BLEU, MOS, music preservation metrics

### Code Structure

```
src/pipelines/batch_orchestrator.py
├── VideoDownloadStep
├── AudioExtractionStep
├── MusicSeparationStep
├── SpeakerDiarizationStep
├── BatchVideoPipeline
│   ├── process_video() - full E2E processing
│   ├── enqueue_video() - add to queue
│   └── process_queue() - batch processing
└── Helper methods
    ├── _align_speakers_with_transcription()
    ├── _remix_audio()
    └── _create_dubbed_video()
```

## Orchestration Layer

### JobCheckpointStore

Filesystem-based checkpointing:

```
root/
  <job_id>/
    state.json          # Job status, step outputs, metrics
    artifacts/
      downloaded_video.mp4
      extracted_audio.wav
      vocals.wav
      music.wav
      dubbed_audio.wav
      dubbed_video.mp4
```

### FileQueue

Simple filesystem queue:

```
root/
  pending/<job_id>/
  running/<job_id>/
  done/<job_id>/
  failed/<job_id>/
```

## Quality Validation

### Metrics

| Metric | Threshold | Purpose |
|--------|-----------|---------|
| WER | < 3% | ASR accuracy |
| BLEU | > 0.75 | Translation quality |
| MOS | > 4.2 | Speech synthesis quality |
| Music Preservation | > 99% | Music track fidelity |

### Implementation

```python
from src.pipelines.quality_validator import QualityValidator

metrics = {
    "wer": 0.025,
    "bleu": 0.82,
    "mos": 4.5,
    "music_preservation": 99.7,
}

report = QualityValidator.validate_all(metrics)
print(report.passed)  # True
print(report.message)  # "ASR WER=2.50% (threshold=3%); ..."
```

## Language Support

NLLB-200 supports 200+ languages. Common language codes:

| Language | Code |
|----------|------|
| English | `eng_Latn` |
| Hindi | `hin_Deva` |
| Tamil | `tam_Taml` |
| Telugu | `tel_Telu` |
| Spanish | `spa_Latn` |
| French | `fra_Latn` |
| Arabic | `arb_Arab` |
| Chinese | `zho_Hans` |

## Error Handling

- **Model loading**: Lazy loading with `require_dependency()` helper
- **Step failures**: Try-catch with state persistence
- **Resumability**: Failed jobs can be resumed from last checkpoint
- **Fallbacks**: pyannote diarization falls back to single speaker if unavailable

## Performance Considerations

- **Device**: Set `device="cuda"` for GPU acceleration
- **Model size**: Use smaller Whisper models (`tiny`, `base`) for faster inference
- **Batch size**: NLLB processes one segment at a time (can be optimized)
- **Memory**: Demucs + large models may require 8GB+ RAM

## Testing

```bash
# Unit tests (no model downloads)
python -m unittest discover -s tests

# E2E tests (downloads models)
E2E_REAL_MODELS=1 python -m unittest discover -s tests
```

## Future Enhancements

1. **GPU batching**: Batch multiple segments for faster NMT/TTS
2. **Streaming VAD**: Voice Activity Detection for better segmentation
3. **Multi-stream**: Process multiple videos concurrently
4. **Quality tuning**: Per-language quality thresholds
5. **Caching**: Cache speaker embeddings across jobs
