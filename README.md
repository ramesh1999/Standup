# Real Voice Cloning with Speaker Profiles

A comprehensive voice cloning system using ECAPA-TDNN speaker encoder from SpeechBrain. This system extracts real speaker embeddings from audio and can clone voices to different languages while preserving unique voice characteristics.

## Features

- Real speaker embedding extraction using ECAPA-TDNN
- Single and multiple speaker detection
- Speaker enrollment pipeline for learning voice profiles
- Voice characteristics analysis (pitch, tone, accent, speaking rate)
- PostgreSQL storage for speaker profiles and embeddings
- Support for overlapping speech handling
- Voice cloning across multiple languages

## Installation

```bash
pip install -r requirements.txt
```

## Setup

1. Create a PostgreSQL database
2. Run migrations: `python scripts/migrate.py`
3. Configure database connection in `.env`

## Usage

```python
from voice_cloning.speaker_encoder import SpeakerEncoder
from voice_cloning.speaker_manager import SpeakerManager

# Initialize encoder and manager
encoder = SpeakerEncoder()
manager = SpeakerManager()

# Enroll a speaker
speaker_id = manager.enroll_speaker("speaker_name", "path/to/audio.wav")

# Clone voice to different language
cloned_audio = manager.clone_voice(speaker_id, "Hello world", language="en")
```

## Architecture

The system consists of several key components:

1. **Speaker Encoder**: Extracts ECAPA-TDNN embeddings from audio
2. **Voice Analyzer**: Analyzes pitch, tone, accent, and speaking rate
3. **Speaker Manager**: Manages speaker profiles and enrollments
4. **Voice Synthesizer**: Clones voices to target text and language
5. **Database Layer**: Stores speaker profiles and embeddings in PostgreSQL
