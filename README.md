# Multilingual ML Pipeline

A comprehensive multilingual machine learning pipeline for Automatic Speech Recognition (ASR), Neural Machine Translation (NMT), and Text-to-Speech (TTS) with speaker cloning capabilities.

## Features

### ASR (Automatic Speech Recognition)
- **Whisper** and **Wav2Vec2** model support
- Streaming inference with chunked decoding
- Language auto-detection
- Redis-based model caching
- Configurable chunk and stride lengths

### NMT (Neural Machine Translation)
- **NLLB** (No Language Left Behind) support for 200+ languages
- **Marian MT** for specific language pairs
- Prioritized Indian language pairs (Hindi, Bengali, Tamil, Telugu, etc.)
- BLEU score evaluation hooks
- Batch translation support
- Automatic model selection based on language pair

### TTS (Text-to-Speech)
- Speaker embedding extraction
- Voice cloning from reference audio
- **Glow-TTS** for mel-spectrogram generation
- **HiFi-GAN** vocoder for high-quality audio synthesis
- Speaker enrollment with multiple samples
- Batch synthesis support

### Infrastructure
- Configuration-driven model registry
- Redis caching for model instances and inference results
- Batching utilities for efficient processing
- Comprehensive test suite with mocked PyTorch modules

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### ASR Example

```python
from ml.asr import ASROrchestrator
from ml.common import RedisModelCache
import numpy as np

# Initialize with cache
cache = RedisModelCache(redis_client=None)  # or pass Redis client
orchestrator = ASROrchestrator(cache=cache)

# Transcribe audio
audio = np.random.randn(16000).astype(np.float32)
result = orchestrator.transcribe(audio, language="auto")
print(f"Transcription: {result.text}")
print(f"Language: {result.language}")

# Streaming transcription
audio_stream = [np.random.randn(16000).astype(np.float32) for _ in range(5)]
for chunk_result in orchestrator.transcribe_streaming(iter(audio_stream)):
    print(f"Chunk: {chunk_result.text}")
```

### NMT Example

```python
from ml.nmt import NMTOrchestrator, BLEUEvaluator

# Initialize orchestrator
orchestrator = NMTOrchestrator()

# Translate text
result = orchestrator.translate(
    "Hello, how are you?",
    source_lang="en",
    target_lang="hi"
)
print(f"Translation: {result.translated_text}")

# Batch translation
texts = ["Hello", "Thank you", "Goodbye"]
results = orchestrator.translate_batch(texts, "en", "hi")
for r in results:
    print(f"{r.source_text} -> {r.translated_text}")

# Evaluate with BLEU
evaluator = BLEUEvaluator()
test_pairs = [
    {"source": "Hello", "target": "नमस्ते"},
    {"source": "Thank you", "target": "धन्यवाद"}
]
# Note: Pass loaded model instance
# eval_results = evaluator.evaluate_model(model, test_pairs, "en", "hi")
```

### TTS Example

```python
from ml.tts import TTSOrchestrator
import numpy as np

# Initialize orchestrator
orchestrator = TTSOrchestrator()

# Basic synthesis
result = orchestrator.synthesize("Hello, this is a test.")
print(f"Generated audio shape: {result.audio.shape}")
print(f"Sample rate: {result.sample_rate}")

# Enroll a speaker
audio_samples = [np.random.randn(16000).astype(np.float32) for _ in range(3)]
embedding = orchestrator.enroll_speaker(
    audio_samples,
    speaker_id="speaker_001"
)

# Synthesize with enrolled speaker
result = orchestrator.synthesize(
    "This uses the enrolled voice.",
    speaker_id="speaker_001"
)

# Clone voice from reference
reference_audio = np.random.randn(16000).astype(np.float32)
result = orchestrator.clone_voice(
    reference_audio=reference_audio,
    text_to_synthesize="This is cloned speech.",
    speaker_id="cloned_speaker"
)
```

### Complete Pipeline Example

```python
from ml.asr import ASROrchestrator
from ml.nmt import NMTOrchestrator
from ml.tts import TTSOrchestrator
from ml.common import RedisModelCache, ModelRegistry
import numpy as np

# Setup shared infrastructure
cache = RedisModelCache(redis_client=None)
registry = ModelRegistry()

# Initialize orchestrators
asr = ASROrchestrator(registry=registry, cache=cache)
nmt = NMTOrchestrator(registry=registry, cache=cache)
tts = TTSOrchestrator(cache=cache)

# Process audio through complete pipeline
audio_input = np.random.randn(16000).astype(np.float32)

# 1. Transcribe
transcription = asr.transcribe(audio_input)
print(f"Transcribed: {transcription.text}")

# 2. Translate
translation = nmt.translate(
    transcription.text,
    source_lang=transcription.language or "en",
    target_lang="hi"
)
print(f"Translated: {translation.translated_text}")

# 3. Synthesize
speech = tts.synthesize(translation.translated_text)
print(f"Synthesized audio shape: {speech.audio.shape}")
```

## Configuration

### Model Registry

The model registry provides a centralized configuration system:

```python
from ml.common import ModelRegistry, ModelConfig, ModelType

registry = ModelRegistry()

# List available models
asr_models = registry.list_models(ModelType.ASR)
nmt_models = registry.list_models(ModelType.NMT)

# Register custom model
config = ModelConfig(
    name="custom-whisper",
    model_type=ModelType.ASR,
    model_path="path/to/model",
    device="cuda",
    batch_size=16,
    extra_params={"chunk_length_s": 30}
)
registry.register(config)

# Update existing model
registry.update("whisper-base", device="cuda", batch_size=8)
```

### Supported Language Pairs

Indian language pairs are prioritized:
- **Priority 1**: English ↔ Hindi
- **Priority 2**: English ↔ Bengali, Tamil, Telugu, Urdu
- **Priority 3**: English ↔ Marathi, Gujarati, Kannada, Malayalam, Punjabi

## Testing

Run the test suite:

```bash
pytest ml/tests/ -v
```

Run with coverage:

```bash
pytest ml/tests/ --cov=ml --cov-report=html
```

The test suite includes:
- Unit tests for each component
- Integration tests for pipeline sequencing
- Mocked PyTorch modules for fast testing
- Pipeline flow validation

## Architecture

```
ml/
├── asr/              # Automatic Speech Recognition
│   ├── orchestrator.py
│   ├── whisper_model.py
│   ├── wav2vec2_model.py
│   └── streaming.py
├── nmt/              # Neural Machine Translation
│   ├── orchestrator.py
│   ├── nllb_model.py
│   ├── marian_model.py
│   ├── evaluation.py
│   └── language_pairs.py
├── tts/              # Text-to-Speech
│   ├── orchestrator.py
│   ├── speaker_encoder.py
│   ├── glow_tts.py
│   ├── vocoder.py
│   └── cloning.py
├── common/           # Shared utilities
│   ├── config.py     # Model registry
│   ├── cache.py      # Redis caching
│   └── batching.py   # Batch processing
└── tests/            # Test suite
    ├── test_asr.py
    ├── test_nmt.py
    ├── test_tts.py
    ├── test_common.py
    └── test_pipeline_integration.py
```

## License

MIT License
