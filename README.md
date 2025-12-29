# Real-Time + Batch ML Orchestration

**Complete end-to-end workflows for audio/video translation with voice cloning using REAL ML models.**

This repository implements production-ready pipelines that wire together multiple state-of-the-art ML models:
- **Whisper** (OpenAI) for ASR
- **NLLB-200** (Meta) for translation (100+ languages)
- **Demucs** (Meta) for music separation
- **Glow-TTS/HiFi-GAN + FreeVC** (Coqui.ai) for TTS with voice cloning
- **Resemblyzer** for speaker embeddings
- **pyannote.audio** for speaker diarization

## Features

✅ **Real-time meeting translation** - Live audio → translated speech with voice cloning  
✅ **Batch video dubbing** - YouTube/Instagram → fully dubbed video with music preservation  
✅ **Multi-speaker support** - Independent voice cloning per speaker  
✅ **100+ languages** - NLLB language support (Hindi, Tamil, Telugu, Spanish, Arabic, Chinese, etc.)  
✅ **Quality validation** - WER <3%, BLEU >0.75, MOS >4.2, Music >99%  
✅ **Checkpointing & resumability** - Jobs can be resumed from any step  
✅ **Queue-based batch processing** - Enqueue multiple videos for processing  

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Real-Time Pipeline

```python
from src.pipelines.realtime_orchestrator import AudioChunk, create_realtime_pipeline
import numpy as np

# Create pipeline
pipeline = create_realtime_pipeline(
    source_lang="eng_Latn",
    target_lang="hin_Deva",
    device="cpu"
)

# Process audio chunks
chunk = AudioChunk(data=audio_data, sample_rate=16000, timestamp=0.0, speaker_id="SPEAKER_00")
for segment in pipeline.process_audio_stream(iter([chunk])):
    # segment.audio contains translated speech with cloned voice
    print(f"Output: {segment.start:.2f}s - {segment.end:.2f}s")
```

### Batch Video Pipeline

```python
from src.pipelines.batch_orchestrator import create_batch_pipeline

# Create pipeline
pipeline = create_batch_pipeline(
    source_lang="eng_Latn",
    target_lang="hin_Deva",
    device="cpu"
)

# Process video
state = pipeline.process_video("https://www.youtube.com/watch?v=...")
print(f"Job status: {state.status}")
```

## Project Structure

```
src/
├── pipelines/
│   ├── orchestration.py           # Core orchestration (checkpointing, jobs, queues)
│   ├── quality_validator.py       # Quality metrics (WER, BLEU, MOS, music)
│   ├── realtime_orchestrator.py   # Real-time meeting pipeline
│   └── batch_orchestrator.py      # Batch video dubbing pipeline
tests/
├── test_e2e_realtime.py           # Real-time E2E tests
└── test_e2e_batch.py              # Batch E2E tests + quality validation
```

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed documentation.

### Real-Time Flow
```
Audio → Speaker Extraction → Whisper ASR → NLLB Translation → Glow-TTS + Voice Cloning → Output
```

### Batch Flow
```
Video URL → Download → Extract Audio → Music Separation (Demucs) 
  → Speaker Diarization → Whisper ASR → NLLB Translation 
  → Voice Cloning per Speaker → Glow-TTS Synthesis → Remix with Music → Final Video
```

## Testing

```bash
# Run unit tests (no model downloads required)
python -m unittest discover -s tests

# Run E2E tests with real models (downloads large models)
E2E_REAL_MODELS=1 python -m unittest discover -s tests
```

## Quality Validation

All pipelines compute quality metrics:

```python
from src.pipelines.quality_validator import QualityValidator

metrics = {
    "wer": 0.025,           # Word Error Rate (ASR)
    "bleu": 0.82,           # Translation quality
    "mos": 4.5,             # Speech synthesis quality
    "music_preservation": 99.7  # Music track fidelity (%)
}

report = QualityValidator.validate_all(metrics)
print(report.passed)  # True (all thresholds met)
```

## Language Support

NLLB-200 supports 200+ languages. Common codes:
- English: `eng_Latn`
- Hindi: `hin_Deva`
- Tamil: `tam_Taml`
- Telugu: `tel_Telu`
- Spanish: `spa_Latn`
- French: `fra_Latn`
- Arabic: `arb_Arab`
- Chinese (Simplified): `zho_Hans`

See [NLLB documentation](https://github.com/facebookresearch/fairseq/tree/nllb) for full list.

## Checkpointing

Jobs are fully checkpointed and resumable:

```
/tmp/batch_checkpoints/
  <job_id>/
    state.json              # Job status, step outputs, metrics
    artifacts/
      downloaded_video.mp4
      vocals.wav
      music.wav
      dubbed_audio.wav
      dubbed_video.mp4
      speaker_ref_*.wav
```

## Performance

- Set `device="cuda"` for GPU acceleration
- Use smaller Whisper models (`tiny`, `base`) for faster inference
- Large models may require 8GB+ RAM/VRAM

## Example

```bash
# Run example demo
python example_usage.py

# With real models
E2E_REAL_MODELS=1 python example_usage.py
```

## License

See LICENSE file.
