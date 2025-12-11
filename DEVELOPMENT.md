# Development Guide

## Getting Started

### 1. Environment Setup

```bash
# Clone and navigate to project
cd /home/engine/project

# Install dependencies
pip install -r requirements.txt

# Copy environment file
cp .env.example .env

# Edit .env with your database configuration
# For PostgreSQL:
# DATABASE_URL=postgresql://user:password@localhost:5432/voice_cloning
# For SQLite (default):
# DATABASE_URL=sqlite:///./voice_cloning.db
```

### 2. Database Setup

```bash
# Initialize database
python scripts/init_db.py

# Or using setup.py
python setup.py install
python -m voice_cloning.scripts.init_db

# Or using Makefile
make init-db
```

### 3. Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_speaker_encoder.py -v

# Run with coverage
pytest tests/ --cov=voice_cloning --cov-report=html
coverage report

# Run specific test class
pytest tests/test_speaker_manager.py::TestSpeakerManager -v

# Run specific test method
pytest tests/test_speaker_manager.py::TestSpeakerManager::test_create_speaker -v
```

### 4. Using the Library

```python
from voice_cloning.speaker_manager import SpeakerManager
from voice_cloning.multi_speaker_detector import MultiSpeakerDetector
from voice_cloning.voice_analyzer import VoiceAnalyzer
from voice_cloning.db import init_db

# Initialize database
init_db()

# Create manager
manager = SpeakerManager()

# Create speaker
speaker = manager.create_speaker("John Doe")

# Enroll with audio
enrollment = manager.enroll_speaker(speaker.id, "path/to/audio.wav")

# Get embeddings
embeddings = manager.get_speaker_embeddings(speaker.id)

# Get characteristics
characteristics = manager.get_speaker_characteristics(speaker.id)

# Verify speakers
is_same, similarity = manager.verify_speaker_pair(speaker1_id, speaker2_id)

manager.close()
```

## Code Structure

### Main Modules

#### voice_cloning/speaker_encoder.py
- **Purpose**: Extract speaker embeddings using ECAPA-TDNN
- **Main Class**: `SpeakerEncoder`
- **Key Methods**:
  - `extract_embedding(audio_path)`: Extract from file
  - `extract_embedding_from_array(audio_array, sr)`: Extract from array
  - `compute_similarity(emb1, emb2)`: Cosine similarity
  - `verify_speaker(audio1, audio2, threshold)`: Speaker verification

**Example Usage**:
```python
encoder = SpeakerEncoder()
embedding = encoder.extract_embedding("audio.wav")
similarity = encoder.compute_similarity(emb1, emb2)
is_same, score = encoder.verify_speaker("audio1.wav", "audio2.wav")
```

#### voice_cloning/voice_analyzer.py
- **Purpose**: Analyze voice characteristics
- **Main Class**: `VoiceAnalyzer`
- **Key Methods**:
  - `analyze_pitch()`: Fundamental frequency analysis
  - `analyze_speaking_rate()`: Speaking rate metrics
  - `analyze_spectral_characteristics()`: Spectral features
  - `analyze_energy_dynamics()`: Energy statistics
  - `analyze_all_characteristics()`: Complete analysis

**Example Usage**:
```python
analyzer = VoiceAnalyzer()
characteristics = analyzer.analyze_all_characteristics("audio.wav")
print(f"Mean pitch: {characteristics['mean_pitch_hz']} Hz")
```

#### voice_cloning/speaker_manager.py
- **Purpose**: Manage speaker profiles and enrollments
- **Main Class**: `SpeakerManager`
- **Key Methods**:
  - `create_speaker()`: Create speaker profile
  - `enroll_speaker()`: Enroll with audio
  - `get_speaker_mean_embedding()`: Get profile embedding
  - `verify_speaker_pair()`: Verify two speakers
  - `get_speaker_characteristics()`: Get analysis results

**Example Usage**:
```python
manager = SpeakerManager()
speaker = manager.create_speaker("Speaker Name")
enrollment = manager.enroll_speaker(speaker.id, "audio.wav")
profile = manager.get_speaker_mean_embedding(speaker.id)
characteristics = manager.get_speaker_characteristics(speaker.id)
```

#### voice_cloning/multi_speaker_detector.py
- **Purpose**: Detect and separate multiple speakers
- **Main Class**: `MultiSpeakerDetector`
- **Key Methods**:
  - `detect_speech_segments()`: Find speech regions
  - `cluster_speakers()`: Group by similarity
  - `detect_multiple_speakers()`: Complete detection
  - `extract_individual_speaker_audio()`: Get per-speaker audio

**Example Usage**:
```python
detector = MultiSpeakerDetector()
speaker_segments, embeddings = detector.detect_multiple_speakers("audio.wav")
speaker_audio = detector.extract_individual_speaker_audio(
    "audio.wav", speaker_segments
)
```

### Database Models

All models are defined in `voice_cloning/models.py`:

```
Speaker
├── id (PK)
├── name
├── language
├── gender
├── age
├── enrollments (FK)
├── embeddings (FK)
└── characteristics (FK)

SpeakerEnrollment
├── id (PK)
├── speaker_id (FK)
├── audio_path
├── duration_seconds
├── quality_score
└── created_at

SpeakerEmbedding
├── id (PK)
├── speaker_id (FK)
├── embedding (binary 192-dim)
├── embedding_dim
├── model_name
├── enrollment_id
└── created_at

VoiceCharacteristic
├── id (PK)
├── speaker_id (FK)
├── characteristics_json
└── created_at

SpeakerPair
├── id (PK)
├── speaker1_id
├── speaker2_id
├── similarity_score
├── is_same_speaker
└── created_at
```

## Testing

### Test Structure

```
tests/
├── conftest.py                    # Pytest fixtures
├── test_speaker_encoder.py        # ECAPA-TDNN testing
├── test_voice_analyzer.py         # Voice analysis testing
├── test_speaker_manager.py        # Speaker management testing
├── test_multi_speaker_detector.py # Multi-speaker testing
└── test_integration.py            # End-to-end testing
```

### Running Tests

```bash
# All tests
pytest tests/ -v

# Specific test suite
pytest tests/test_speaker_encoder.py -v

# Specific test class
pytest tests/test_speaker_manager.py::TestSpeakerManager -v

# Specific test method
pytest tests/test_speaker_manager.py::TestSpeakerManager::test_create_speaker -v

# With coverage report
pytest tests/ --cov=voice_cloning --cov-report=html
```

### Test Fixtures

Available in `tests/conftest.py`:
- `db_session`: In-memory SQLite database
- `test_audio_file`: Single synthetic audio file
- `test_audio_files`: Multiple synthetic audio files

### Writing New Tests

```python
import pytest
from voice_cloning.speaker_manager import SpeakerManager

class TestNewFeature:
    @pytest.fixture
    def manager(self, db_session):
        return SpeakerManager(db_session=db_session)
    
    def test_something(self, manager, test_audio_file):
        # Your test here
        pass
```

## Configuration

Edit `voice_cloning/config.py` to customize:

```python
# ECAPA-TDNN settings
ECAPA_TDNN_SAMPLE_RATE = 16000      # Must be 16 kHz
ECAPA_TDNN_EMBEDDING_DIM = 192      # Must be 192-dim

# Speaker detection
MIN_SPEECH_DURATION = 0.5           # Minimum segment length
SPEAKER_VERIFICATION_THRESHOLD = 0.6  # Similarity threshold

# Voice analysis
PITCH_FMIN = 50                     # Minimum frequency
PITCH_FMAX = 500                    # Maximum frequency

# Device
DEVICE = "cuda"  # or "cpu"
```

## Database Operations

### Using SQLAlchemy Directly

```python
from voice_cloning.db import SessionLocal
from voice_cloning.models import Speaker, SpeakerEmbedding

db = SessionLocal()

# Query speakers
speakers = db.query(Speaker).all()
for speaker in speakers:
    print(f"{speaker.id}: {speaker.name}")

# Query embeddings
embeddings = db.query(SpeakerEmbedding).filter(
    SpeakerEmbedding.speaker_id == speaker_id
).all()

# Count records
count = db.query(Speaker).count()

db.close()
```

### Database URLs

```
SQLite (Development):
sqlite:///./voice_cloning.db

PostgreSQL (Production):
postgresql://user:password@localhost:5432/voice_cloning

PostgreSQL (Docker):
postgresql://postgres:password@postgres:5432/voice_cloning
```

## Building and Deploying

### Build Package

```bash
# Build distribution
python setup.py sdist bdist_wheel

# Install in editable mode (development)
pip install -e .
```

### Docker Support

Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN python scripts/init_db.py

CMD ["python", "-m", "voice_cloning"]
```

Build: `docker build -t voice-cloning .`

## Troubleshooting

### Import Errors
```bash
# Install missing packages
pip install -r requirements.txt --upgrade

# Reinstall in editable mode
pip install -e .
```

### Database Errors
```bash
# Reset database
python scripts/init_db.py

# Drop and recreate
from voice_cloning.db import drop_all_tables, init_db
drop_all_tables()
init_db()
```

### ECAPA-TDNN Model Issues
```bash
# Pre-download model
from speechbrain.pretrained import EncoderClassifier
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-tdnn"
)
```

### Audio Processing
- Ensure 16 kHz sample rate
- Minimum 0.5 seconds of audio
- Clear, single-speaker audio for enrollment

## Performance Tips

1. **Batch Processing**: Use `extract_embeddings()` for multiple files
2. **Caching**: Store mean embeddings to avoid recomputation
3. **Database**: Use PostgreSQL for production
4. **GPU**: Set `DEVICE="cuda"` for faster embedding extraction
5. **Testing**: Use SQLite for tests (faster than PostgreSQL)

## Contributing

1. Follow PEP 8 style guide
2. Add tests for new features
3. Update documentation
4. Run full test suite before committing

```bash
# Run tests
pytest tests/ -v

# Check code style
flake8 voice_cloning tests

# Format code
black voice_cloning tests

# Type checking
mypy voice_cloning --ignore-missing-imports
```

## License

See LICENSE file for details.

## Support

For issues and feature requests, open an issue on the project repository.
