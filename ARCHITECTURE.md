# Architecture Overview - Real Voice Cloning System

## System Design

```
┌─────────────────────────────────────────────────────────────────┐
│                    Voice Cloning System                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │            Speaker Profile Management Layer              │  │
│  │  ┌──────────────────┐  ┌──────────────────────────────┐  │  │
│  │  │ Speaker Manager  │  │   Speaker Encoder (Real)     │  │  │
│  │  │ - Create         │  │   - ECAPA-TDNN (192-dim)     │  │  │
│  │  │ - Enroll         │  │   - SpeechBrain pre-trained  │  │  │
│  │  │ - Verify         │  │   - Cosine similarity        │  │  │
│  │  └──────────────────┘  └──────────────────────────────┘  │  │
│  │                                                            │  │
│  │  ┌──────────────────┐  ┌──────────────────────────────┐  │  │
│  │  │ Voice Analyzer   │  │  Multi-Speaker Detector      │  │  │
│  │  │ - Pitch analysis │  │  - Speech segmentation       │  │  │
│  │  │ - Spectral feats │  │  - Embedding clustering      │  │  │
│  │  │ - Energy dynamics│  │  - Individual speaker audio  │  │  │
│  │  └──────────────────┘  └──────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │        Audio Processing & Voice Synthesis Layer          │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │ Voice Synthesizer (Placeholder for TTS)         │   │  │
│  │  │ - Clone voice to text (needs TTS integration)   │   │  │
│  │  │ - Cross-lingual synthesis                       │   │  │
│  │  │ - Apply voice characteristics                   │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │       Data Persistence Layer (PostgreSQL)               │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │ Tables:                                          │   │  │
│  │  │ - speakers (metadata)                            │   │  │
│  │  │ - speaker_embeddings (192-dim real embeddings)   │   │  │
│  │  │ - voice_characteristics (pitch, spectral, etc)   │   │  │
│  │  │ - speaker_enrollments (audio samples)            │   │  │
│  │  │ - speaker_pairs (verification results)           │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Speaker Encoder Module
**File**: `voice_cloning/speaker_encoder.py`

Extracts real speaker embeddings using ECAPA-TDNN from SpeechBrain:
- Pre-trained model from SpeechBrain
- 192-dimensional speaker embeddings
- Input: Audio waveform (16 kHz)
- Output: Normalized embedding vector

**Key Methods**:
- `extract_embedding(audio_path)` → `np.ndarray[192]`
- `extract_embeddings(audio_paths)` → `np.ndarray[N, 192]`
- `extract_embedding_from_array(audio_array, sr)` → `np.ndarray[192]`
- `compute_similarity(emb1, emb2)` → `float` (cosine similarity)
- `verify_speaker(audio1, audio2, threshold)` → `Tuple[bool, float]`

### 2. Voice Analyzer Module
**File**: `voice_cloning/voice_analyzer.py`

Analyzes voice characteristics to preserve unique voice traits:
- Pitch analysis (fundamental frequency)
- Speaking rate (onsets per second)
- Spectral characteristics (centroid, rolloff, MFCC)
- Energy dynamics (RMS energy statistics)

**Output Format**:
```python
{
    "mean_pitch_hz": float,
    "std_pitch_hz": float,
    "mean_spectral_centroid_hz": float,
    "mean_energy_rms": float,
    # ... more features
}
```

### 3. Speaker Manager Module
**File**: `voice_cloning/speaker_manager.py`

Orchestrates speaker profile lifecycle:
- Create speaker profiles
- Enroll speakers with audio
- Store embeddings in PostgreSQL
- Retrieve and verify speakers
- Manage voice characteristics

**Key Methods**:
- `create_speaker(name, language, gender, age)` → `Speaker`
- `enroll_speaker(speaker_id, audio_path)` → `SpeakerEnrollment`
- `get_speaker_mean_embedding(speaker_id)` → `np.ndarray[192]`
- `get_speaker_characteristics(speaker_id)` → `dict`
- `verify_speaker_pair(speaker1_id, speaker2_id)` → `Tuple[bool, float]`

### 4. Multi-Speaker Detector Module
**File**: `voice_cloning/multi_speaker_detector.py`

Detects and separates multiple speakers in single audio:
- Speech segment detection (energy-based)
- Embedding extraction per segment
- Clustering by speaker similarity
- Individual speaker audio extraction

**Key Methods**:
- `detect_speech_segments(audio_path)` → `List[Tuple[float, float]]`
- `cluster_speakers(embeddings, threshold)` → `Dict[int, List[int]]`
- `detect_multiple_speakers(audio_path)` → `Tuple[Dict, np.ndarray]`
- `extract_individual_speaker_audio(audio_path, speaker_segments)` → `Dict`

### 5. Voice Synthesizer Module
**File**: `voice_cloning/voice_synthesizer.py`

**Status**: Placeholder for TTS integration

Intended for:
- Synthesizing speech from text
- Conditioning synthesis with speaker embeddings
- Applying voice characteristics
- Cross-lingual voice cloning

### 6. Database Layer
**Files**: `voice_cloning/db.py`, `voice_cloning/models.py`

SQLAlchemy ORM with support for:
- PostgreSQL (production)
- SQLite (development/testing)

**Models**:
- `Speaker`: Profile metadata
- `SpeakerEnrollment`: Audio samples
- `SpeakerEmbedding`: Binary ECAPA-TDNN embeddings
- `VoiceCharacteristic`: JSON voice analysis
- `SpeakerPair`: Verification results

## Data Flow

### Single Speaker Enrollment
```
Audio File
    ↓
SpeakerEncoder
    ↓ (extract real embedding)
SpeakerEmbedding (stored)
    ↓
Speaker Profile (in DB)
    ↓
VoiceAnalyzer
    ↓ (extract characteristics)
VoiceCharacteristic (stored)
```

### Multi-Speaker Detection
```
Multi-Speaker Audio
    ↓
MultiSpeakerDetector.detect_speech_segments()
    ↓ (find speech regions)
Speech Segments
    ↓
SpeakerEncoder (extract embeddings)
    ↓ (192-dim per segment)
MultiSpeakerDetector.cluster_speakers()
    ↓ (cosine similarity clustering)
Speaker Clusters
    ↓
MultiSpeakerDetector.extract_individual_speaker_audio()
    ↓ (separate audio per speaker)
Individual Speaker Audio Files
```

### Speaker Verification
```
Speaker A Profile (mean embedding)
    ↓
Cosine Similarity Computation
    ↓
Speaker B Profile (mean embedding)
    ↓
Compare to Threshold
    ↓
Verification Result (same/different)
```

## Technology Stack

### Core Libraries
- **SpeechBrain**: ECAPA-TDNN speaker encoder
- **PyTorch**: Deep learning framework
- **LibROSA**: Audio analysis and processing
- **SQLAlchemy**: ORM for database
- **NumPy/SciPy**: Numerical computations

### Database
- **PostgreSQL**: Production database
- **SQLite**: Development/testing

### Testing
- **Pytest**: Test framework
- **Pytest-Cov**: Coverage reporting

## Real vs Placeholder Implementation

### ✅ REAL Implementation
1. **ECAPA-TDNN Embeddings**: Uses actual SpeechBrain model
2. **Speaker Verification**: Real cosine similarity
3. **Voice Analysis**: Actual pitch/spectral analysis
4. **PostgreSQL Storage**: Real persistent database
5. **Multi-Speaker Detection**: Actual clustering algorithm

### ⏳ Placeholder (Ready for Integration)
1. **Voice Synthesis**: Awaits TTS engine
2. **Cross-Lingual**: Awaits multilingual TTS
3. **Real-time Processing**: Can be extended

## Configuration

**File**: `voice_cloning/config.py`

Key parameters:
```python
ECAPA_TDNN_SAMPLE_RATE = 16000          # Fixed rate for encoder
ECAPA_TDNN_EMBEDDING_DIM = 192          # Fixed embedding dimension
SPEAKER_VERIFICATION_THRESHOLD = 0.6    # Similarity threshold
MIN_SPEECH_DURATION = 0.5               # Minimum segment length
```

## Testing Strategy

### Unit Tests
- `test_speaker_encoder.py`: Embedding extraction and similarity
- `test_voice_analyzer.py`: Voice characteristic analysis
- `test_speaker_manager.py`: Database operations
- `test_multi_speaker_detector.py`: Speech segmentation and clustering

### Integration Tests
- `test_integration.py`: Full workflow testing
- Multi-speaker enrollment
- Speaker verification
- Characteristic consistency

### Test Coverage
- Audio fixtures (synthetic WAV files)
- Database fixtures (in-memory SQLite)
- Real model inference (SpeechBrain)

## Directory Structure

```
voice_cloning/
├── __init__.py
├── config.py                  # Configuration
├── db.py                      # Database setup
├── models.py                  # SQLAlchemy models
├── speaker_encoder.py         # ECAPA-TDNN wrapper
├── voice_analyzer.py          # Voice characteristics
├── speaker_manager.py         # Main orchestrator
├── multi_speaker_detector.py  # Multi-speaker detection
└── voice_synthesizer.py       # TTS placeholder

tests/
├── conftest.py               # Pytest fixtures
├── test_speaker_encoder.py
├── test_voice_analyzer.py
├── test_speaker_manager.py
├── test_multi_speaker_detector.py
└── test_integration.py

scripts/
├── init_db.py               # Database initialization
└── test_speaker_enrollment.py # CLI test script

examples/
└── basic_usage.py           # Usage examples
```

## Future Extensions

1. **Real TTS Integration**
   - Coqui TTS with speaker conditioning
   - Vall-E or similar models

2. **Advanced Diarization**
   - Actual speaker diarization algorithm
   - Overlap handling

3. **Multi-language Support**
   - Language identification
   - Cross-lingual embeddings

4. **Real-time Processing**
   - Stream-based processing
   - WebRTC integration

5. **Quality Metrics**
   - Voice similarity scoring
   - Synthesis quality assessment
