# Batch Pipeline Architecture

## Overview

The batch pipeline is designed to handle high-volume ingestion and processing of prerecorded video and audio content from multiple sources (YouTube, Instagram, TikTok, etc.). It orchestrates a complex multi-stage workflow that transforms raw media into localized, dubbed content while maintaining audio quality and music integrity.

This architecture prioritizes:
- **Scalability**: Support for 100+ concurrent jobs
- **Reliability**: Checkpointing and retry logic
- **Efficiency**: Chunked processing and parallel execution
- **Observability**: Comprehensive job metadata tracking

---

## Pipeline Architecture Overview

The batch pipeline consists of 7 core processing stages, each responsible for a specific transformation of the media content:

```
Media Download → Track Separation → Transcription → Translation → 
TTS Dubbing → Re-muxing → Publishing
```

Each stage is independently scalable and can be orchestrated via asynchronous job queues.

---

## Pipeline Stages

### Stage 1: Media Download

**Purpose**: Retrieve and normalize raw media from external sources.

**Inputs**:
- Media URL (YouTube, Instagram, TikTok, direct URLs)
- Source platform identifier
- Video quality preference (720p, 1080p, etc.)

**Outputs**:
- Downloaded video file (MP4 container)
- Container metadata (duration, format, resolution)
- Thumbnail image

**Processing Details**:
- Uses platform-specific downloaders (yt-dlp for YouTube, Instagrm APIs, etc.)
- Normalizes video codec to H.264, audio codec to AAC
- Stores media in distributed storage (S3/GCS) with redundancy
- Generates SHA256 checksum for integrity verification
- Extracts basic metadata: duration, dimensions, frame rate, codec information
- Timeout: 30 minutes per download

**Error Handling**:
- Retry up to 3 times for transient failures
- 5-minute exponential backoff between retries
- Dead-letter queue for permanently inaccessible content

**Metadata Stored**:
```json
{
  "stage": "download",
  "source_url": "string",
  "source_platform": "youtube|instagram|tiktok|http",
  "file_location": "s3://bucket/job-id/video.mp4",
  "file_size_bytes": "integer",
  "checksum": "sha256_hash",
  "duration_seconds": "float",
  "resolution": "1920x1080",
  "frame_rate": "30",
  "codec_video": "h264",
  "codec_audio": "aac",
  "timestamp": "ISO8601",
  "status": "completed|failed",
  "retry_count": "integer"
}
```

---

### Stage 2: Track Separation

**Purpose**: Isolate audio streams and separate music from speech using advanced source separation.

**Inputs**:
- Downloaded video file (MP4)
- Separation model identifier
- Quality profile (balanced, quality, fast)

**Outputs**:
- Speech track (audio file)
- Music track (audio file)
- Isolation metadata

**Processing Details**:
- Uses deep learning models (e.g., Demucs, Spleeter) for source separation
- Processes audio in overlapping chunks to avoid artifacts
- Chunk size: 10-second windows with 50% overlap
- Maintains original sample rate (16kHz minimum, up to 48kHz)
- Generates confidence scores for separation quality
- Processing time: ~2-3x realtime for high-quality separation
- GPU acceleration recommended for throughput

**Checkpointing**:
- Save intermediate chunk results every 30 seconds
- Can resume from last checkpoint if interrupted
- Checkpoint location: `s3://bucket/job-id/checkpoints/separation/chunk-N.wav`

**Error Handling**:
- Fallback to "balanced" quality if "quality" model fails
- Skip stage for speech-only content (no music detected)
- Retry once with reduced overlap if artifacts detected

**Metadata Stored**:
```json
{
  "stage": "track_separation",
  "speech_file": "s3://bucket/job-id/speech.wav",
  "music_file": "s3://bucket/job-id/music.wav",
  "separation_model": "demucs-v3|spleeter-2stem|custom",
  "quality_profile": "fast|balanced|quality",
  "sample_rate": "16000|44100|48000",
  "speech_confidence": "float_0_to_1",
  "music_confidence": "float_0_to_1",
  "processing_duration_seconds": "float",
  "timestamp": "ISO8601",
  "status": "completed|failed",
  "retry_count": "integer"
}
```

---

### Stage 3: Transcription

**Purpose**: Convert speech to text in the source language.

**Inputs**:
- Speech track (audio file, WAV/MP3)
- Language code (auto-detect or specified)

**Outputs**:
- Transcription with timestamps
- Confidence scores per segment
- Speaker diarization data (optional)

**Processing Details**:
- Uses ASR engine (OpenAI Whisper, Google Speech-to-Text, or self-hosted model)
- Chunks audio into 15-minute segments with 5-second overlap for context
- Processes chunks in parallel (up to 8 concurrent requests)
- Generates word-level timestamps for synchronization
- Detects source language automatically if not specified
- Handles pauses, filler words, and various accent variations

**Chunking Strategy**:
- Break speech track into 15-minute chunks
- 5-second overlap at boundaries to maintain context
- Process up to 8 chunks in parallel within a single job
- Merge results with overlap region disambiguation

**Error Handling**:
- Retry failed segments up to 2 times
- Fall back to simpler/faster ASR model if primary fails
- Mark low-confidence segments (<0.6) for manual review

**Metadata Stored**:
```json
{
  "stage": "transcription",
  "transcription_file": "s3://bucket/job-id/transcription.vtt",
  "asr_engine": "whisper|google|azure",
  "source_language": "en|es|fr|de|ja|zh",
  "total_segments": "integer",
  "average_confidence": "float_0_to_1",
  "low_confidence_segments": "integer",
  "processing_duration_seconds": "float",
  "timestamp": "ISO8601",
  "status": "completed|failed",
  "retry_count": "integer"
}
```

---

### Stage 4: Translation

**Purpose**: Translate transcription to target languages.

**Inputs**:
- Transcription (VTT file with timestamps)
- Source language
- Target languages (list)

**Outputs**:
- Translated transcriptions (one per target language)
- Translation quality metrics

**Processing Details**:
- Supports parallel translation to multiple target languages
- Uses neural machine translation (Google Translate, DeepL, or open-source models)
- Preserves timing and formatting from source transcription
- Processes text in batches (up to 100 segments per batch request)
- Batch size: 10KB max per translation API request
- Maintains terminology database for domain-specific terms (brand names, technical terms)

**Parallel Processing**:
- Translate to all target languages concurrently
- Queue per target language for independent retry handling
- Timeout per language: 15 minutes

**Error Handling**:
- Retry failed translations (3 attempts)
- Exponential backoff: 1s, 5s, 30s
- Flag segments with low translation confidence (< 0.7) for review
- Fall back to source language if target translation fails permanently

**Metadata Stored**:
```json
{
  "stage": "translation",
  "source_language": "en",
  "target_languages": ["es", "fr", "de"],
  "translation_files": {
    "es": "s3://bucket/job-id/transcription_es.vtt",
    "fr": "s3://bucket/job-id/transcription_fr.vtt"
  },
  "translation_engine": "google|deepl|custom",
  "average_confidence": "float_0_to_1",
  "languages_completed": ["es", "fr"],
  "languages_failed": [],
  "processing_duration_seconds": "float",
  "timestamp": "ISO8601",
  "status": "completed|failed",
  "retry_count": "integer"
}
```

---

### Stage 5: TTS Dubbing (Cloned Voice)

**Purpose**: Generate dubbed audio in target languages using voice cloning technology.

**Inputs**:
- Translated transcriptions (one per language)
- Reference speech sample (from original content)
- Voice cloning model parameters

**Outputs**:
- Dubbed audio tracks (one per language, WAV format)
- Prosody and intonation metadata

**Processing Details**:
- Uses voice cloning TTS engine (e.g., voice synthesis models trained on reference content)
- Reference sample extraction: 30-60 seconds of high-quality speech from original content
- Cloned voice maintains speaker characteristics across all target languages
- Generates audio with natural prosody, pacing, and emotional tone
- Audio normalization: -3dB peak, consistent loudness (LUFS -16 to -14)
- Sample rate: 24kHz (supports higher quality than original 16kHz)

**Chunked Processing**:
- Break transcriptions into 5-minute chunks
- Process chunks sequentially to maintain voice continuity
- Checkpoint after each chunk (5-minute interval)
- Resume capability: skip completed chunks on retry

**Synthesis Parameters**:
- Speaker embedding from reference sample
- Target language voice clone
- Speech rate: 0.9-1.0 (slightly slower than natural for clarity)
- Pitch variation: ±2 semitones for natural variation

**Error Handling**:
- Retry up to 2 times with different voice parameters
- Fall back to standard TTS (non-cloned) if voice cloning fails
- Quality check: ensure output loudness within -18 to -12 LUFS
- Flag segments with artifacts for manual review

**Metadata Stored**:
```json
{
  "stage": "tts_dubbing",
  "target_language": "es",
  "dubbed_audio_file": "s3://bucket/job-id/dubbed_es.wav",
  "voice_clone_model": "string",
  "reference_sample_file": "s3://bucket/job-id/reference_sample.wav",
  "reference_sample_duration": "45",
  "tts_engine": "custom_clone|tacotron2|vits",
  "sample_rate": "24000",
  "loudness_lufs": "-15.5",
  "chunks_processed": "12",
  "total_chunks": "12",
  "processing_duration_seconds": "float",
  "timestamp": "ISO8601",
  "status": "completed|failed",
  "retry_count": "integer"
}
```

---

### Stage 6: Re-muxing with Music

**Purpose**: Combine dubbed audio, music track, and original video to create final output.

**Inputs**:
- Original video file
- Music track (from stage 2)
- Dubbed audio track (one per language)
- Mixing parameters

**Outputs**:
- Final video files (one per dubbed language, MP4 format)
- Audio mixing metadata

**Processing Details**:
- Synchronizes dubbed audio with video using original timestamps
- Mixes dubbed speech with background music at appropriate levels
  - Dubbed speech: -18dBFS peak
  - Music: -24dBFS peak (allows speech to be prominent)
  - Dialog ducking: reduce music by 3-6dB during speech
- Preserves original video quality (no re-encoding of video stream)
- Copies video stream without re-encoding (stream copy)
- Normalizes final audio mix to broadcast standards (EBU R128: -23 LUFS)

**Mixing Strategy**:
- Analyze speech activity detection (VAD) to identify speech regions
- Automatically reduce music level during speech (dynamic mixing)
- Preserve music during silence or background sections
- Final loudness target: -23 LUFS ±1dB

**Checkpointing**:
- Save intermediate mix every 30 seconds
- Can resume from last audio frame if interrupted

**Error Handling**:
- Retry once if audio sync issues detected
- Validate final file integrity before completing stage
- Ensure loudness within ±2dB of target

**Metadata Stored**:
```json
{
  "stage": "remuxing",
  "target_language": "es",
  "output_file": "s3://bucket/job-id/final_es.mp4",
  "video_stream": "copied|h264",
  "audio_streams": [
    {
      "language": "es",
      "codec": "aac",
      "bitrate": "128k",
      "channels": 2
    }
  ],
  "music_track": "s3://bucket/job-id/music.wav",
  "dubbed_track": "s3://bucket/job-id/dubbed_es.wav",
  "mixing_mode": "static|dynamic_ducking",
  "speech_loudness_db": "-18",
  "music_loudness_db": "-24",
  "final_loudness_lufs": "-23.2",
  "processing_duration_seconds": "float",
  "timestamp": "ISO8601",
  "status": "completed|failed",
  "retry_count": "integer"
}
```

---

### Stage 7: Publishing

**Purpose**: Deliver finalized content to distribution channels.

**Inputs**:
- Final video files (all languages)
- Job metadata
- Distribution configuration

**Outputs**:
- Published URLs
- Distribution status per platform

**Processing Details**:
- Uploads to configured distribution destinations (CDN, cloud storage, etc.)
- Generates platform-specific metadata (thumbnails, titles, descriptions in each language)
- Creates manifest files for multi-language playback
- Updates content catalog/database with published URLs
- Generates public URLs with CDN caching headers
- Preserves job metadata for analytics and future reference

**Distribution Targets**:
- Cloud storage buckets (S3, GCS)
- CDN endpoints (CloudFront, Cloudflare, etc.)
- Internal video platform (if applicable)
- Optional: social media platforms

**Metadata Publication**:
- Catalog entry per published video (language + source)
- Metadata includes: source URL, languages, processing duration, throughput metrics
- Enables future re-use of processing artifacts for different target languages

**Error Handling**:
- Retry failed uploads up to 3 times
- Exponential backoff: 5s, 30s, 2min
- Partial success: publish available languages, retry failed ones
- Notify administrators of publishing failures

**Metadata Stored**:
```json
{
  "stage": "publishing",
  "published_files": {
    "es": {
      "s3_location": "s3://distribution-bucket/job-id/final_es.mp4",
      "cdn_url": "https://cdn.example.com/job-id/final_es.mp4",
      "public_url": "https://platform.example.com/videos/job-id-es"
    },
    "fr": {
      "s3_location": "s3://distribution-bucket/job-id/final_fr.mp4",
      "cdn_url": "https://cdn.example.com/job-id/final_fr.mp4",
      "public_url": "https://platform.example.com/videos/job-id-fr"
    }
  },
  "distribution_endpoints": ["s3", "cdn", "catalog"],
  "catalog_urls": {
    "es": "https://api.example.com/videos/job-id-es",
    "fr": "https://api.example.com/videos/job-id-fr"
  },
  "processing_duration_seconds": "float",
  "timestamp": "ISO8601",
  "status": "completed|failed",
  "retry_count": "integer"
}
```

---

## Job Metadata Structure

Every batch job maintains comprehensive metadata throughout its lifecycle, enabling monitoring, debugging, and recovery.

### Root Job Metadata

```json
{
  "job_id": "uuid",
  "source_url": "https://youtube.com/watch?v=xxx",
  "source_platform": "youtube|instagram|tiktok|http",
  "created_at": "ISO8601",
  "updated_at": "ISO8601",
  "target_languages": ["es", "fr", "de"],
  "status": "pending|processing|completed|failed|paused",
  "progress": {
    "current_stage": "transcription",
    "stage_number": 3,
    "total_stages": 7,
    "percentage_complete": 42
  },
  "stages": {
    "download": { /* stage metadata */ },
    "track_separation": { /* stage metadata */ },
    "transcription": { /* stage metadata */ },
    "translation": { /* stage metadata */ },
    "tts_dubbing": [
      { "language": "es", /* stage metadata */ },
      { "language": "fr", /* stage metadata */ }
    ],
    "remuxing": [
      { "language": "es", /* stage metadata */ },
      { "language": "fr", /* stage metadata */ }
    ],
    "publishing": { /* stage metadata */ }
  },
  "aggregated_metrics": {
    "total_processing_time_seconds": "float",
    "download_duration": "float",
    "separation_duration": "float",
    "transcription_duration": "float",
    "translation_duration": "float",
    "dubbing_duration": "float",
    "remuxing_duration": "float",
    "publishing_duration": "float"
  },
  "error_tracking": {
    "errors": [
      {
        "stage": "transcription",
        "error_type": "timeout",
        "error_message": "string",
        "timestamp": "ISO8601",
        "retry_count": "integer",
        "resolved": "boolean"
      }
    ],
    "retry_history": [
      {
        "stage": "separation",
        "failure_count": "integer",
        "last_failure_at": "ISO8601",
        "next_retry_at": "ISO8601"
      }
    ]
  },
  "resource_metrics": {
    "estimated_cost_usd": "float",
    "gpu_hours": "float",
    "cpu_hours": "float",
    "storage_gb": "float"
  }
}
```

---

## Job Orchestration and Queue Management

### Queue Architecture

The batch pipeline uses a distributed job queue system with the following components:

#### Queue Structure

```
Priority Queues (per stage):
├── download.priority
├── track_separation.priority
├── transcription.priority
├── translation.priority
├── tts_dubbing.priority
├── remuxing.priority
└── publishing.priority

Dead Letter Queues (per stage):
├── download.dlq
├── track_separation.dlq
├── transcription.dlq
├── translation.dlq
├── tts_dubbing.dlq
├── remuxing.dlq
└── publishing.dlq
```

#### Queue Technology
- Primary: Apache Kafka, AWS SQS, or Google Cloud Tasks
- Backup: Redis Streams for lightweight deployments
- Message format: JSON with job ID, stage parameters, and retry metadata

#### Message Retention
- Standard queues: 7 days
- Dead letter queues: 30 days (for post-mortem analysis)
- Completed jobs: Move to archive storage after 90 days

### Job Flow

1. **Submission**: New job created in `pending` state, added to `download.priority` queue
2. **Download**: Worker dequeues, processes, on success enqueues to `track_separation.priority`
3. **Separation**: Worker processes, on success enqueues to `transcription.priority`
4. **Transcription**: Worker processes, on success enqueues to `translation.priority`
5. **Translation**: Worker processes, on success enqueues to `tts_dubbing.priority` (once per target language)
6. **Dubbing**: Workers process all languages in parallel, on success enqueue to `remuxing.priority`
7. **Remuxing**: Workers process all languages in parallel, on success enqueue to `publishing.priority`
8. **Publishing**: Worker uploads all final files, marks job as `completed`

### Failure Handling

- **Transient Failures** (timeout, temporary service unavailability):
  - Automatic retry with exponential backoff
  - Backoff: base 1 second, max 5 minutes, multiplier 2x
  - Max retries per stage: 3-5 (configurable per stage)
  - Re-enqueue to back of priority queue

- **Permanent Failures** (invalid input, unsupported format):
  - Move to stage-specific dead letter queue after max retries
  - Trigger alert/notification to administrators
  - Job status set to `failed`
  - Enable manual intervention workflow

### Priority Handling

Jobs can be assigned priority levels (1=lowest, 10=highest) to support:
- User-submitted jobs: priority 5 (default)
- Internal/automated jobs: priority 3
- Urgent/priority customers: priority 8-10
- Background processing: priority 1-2

Priority queue implementation ensures high-priority jobs are processed before lower-priority ones, with FIFO within the same priority level.

---

## Checkpointing and Recovery

### Checkpoint Strategy

The pipeline implements application-level checkpointing to enable efficient recovery from failures:

#### Checkpoint Locations
- **Source of truth**: Job metadata in database (MongoDB, PostgreSQL, etc.)
- **Ephemeral state**: Intermediate processing results in object storage (S3, GCS)
- **Checkpoint intervals**: Every 30-60 seconds of processing, or per chunk completion

#### Checkpoint Content
```json
{
  "job_id": "uuid",
  "stage": "track_separation",
  "checkpoint_id": "uuid",
  "checkpoint_timestamp": "ISO8601",
  "progress": {
    "chunks_processed": 15,
    "total_chunks": 42,
    "current_chunk_id": 15
  },
  "state": {
    "completed_chunks": ["chunk-0", "chunk-1", ..., "chunk-14"],
    "in_progress_chunk": "chunk-15",
    "remaining_chunks": ["chunk-16", ..., "chunk-41"]
  },
  "artifacts": {
    "speech_file": "s3://bucket/job-id/checkpoints/separation/speech_partial.wav",
    "music_file": "s3://bucket/job-id/checkpoints/separation/music_partial.wav",
    "chunk_metadata": "s3://bucket/job-id/checkpoints/separation/chunk_manifest.json"
  }
}
```

### Recovery Mechanism

1. **Failure Detection**: Worker crashes or timeout after 2x expected stage duration
2. **Health Check**: System queries last checkpoint from database
3. **Resume Process**:
   - Load previous checkpoint metadata
   - Re-enqueue job to front of priority queue (higher priority than new jobs)
   - Worker picks up job, loads checkpoint state
   - Skip completed chunks, resume from last incomplete chunk
4. **Validation**:
   - Verify checkpoint artifacts still exist in storage
   - Validate checksum of partial outputs
   - If checkpoint invalid, restart stage from beginning

### Timeout Configuration

- **Download**: 30 minutes (expected: 5-10 minutes)
- **Track Separation**: 1 hour (expected: 15-30 minutes)
- **Transcription**: 1 hour (expected: 10-20 minutes)
- **Translation**: 45 minutes (expected: 5-10 minutes per language)
- **TTS Dubbing**: 2 hours (expected: 30-60 minutes per language)
- **Remuxing**: 1 hour (expected: 15-30 minutes per language)
- **Publishing**: 30 minutes (expected: 5-10 minutes)

---

## Chunked Processing Strategy

### Rationale

Chunking enables:
- Parallel processing of large media files
- Reduced memory footprint per worker
- Fine-grained progress tracking
- Efficient recovery from failures

### Chunk Definitions by Stage

| Stage | Chunk Size | Overlap | Processing | Parallelism |
|-------|-----------|---------|-----------|-------------|
| Download | Full file | N/A | Sequential | 1 |
| Separation | 10 sec audio | 50% (5 sec) | Sequential with checkpoint | 1 |
| Transcription | 15 min audio | 5 sec | Parallel | 8 concurrent |
| Translation | 100 segments | N/A | Parallel per language | N_languages |
| TTS Dubbing | 5 min audio | None | Sequential | 1 per language |
| Remuxing | Full video | N/A | Sequential | 1 per language |
| Publishing | Per language | N/A | Parallel | N_languages |

### Memory Optimization

- Keep only 1-2 chunks in memory at a time
- Stream processing where possible (transcription, translation)
- Delete intermediate checkpoints after successful stage completion
- Compress archived checkpoints after job completion

---

## Retry Logic

### Retry Policy Framework

```json
{
  "stages": {
    "download": {
      "max_retries": 3,
      "backoff_base_seconds": 60,
      "backoff_multiplier": 2,
      "max_backoff_seconds": 300,
      "retryable_errors": [
        "connection_timeout",
        "temporary_unavailable",
        "rate_limited"
      ]
    },
    "track_separation": {
      "max_retries": 2,
      "backoff_base_seconds": 30,
      "backoff_multiplier": 2,
      "max_backoff_seconds": 300,
      "retryable_errors": [
        "out_of_memory",
        "gpu_timeout",
        "service_unavailable"
      ]
    },
    "transcription": {
      "max_retries": 2,
      "backoff_base_seconds": 10,
      "backoff_multiplier": 2,
      "max_backoff_seconds": 300,
      "retryable_errors": [
        "api_timeout",
        "rate_limited",
        "temporary_service_error"
      ]
    },
    "translation": {
      "max_retries": 3,
      "backoff_base_seconds": 5,
      "backoff_multiplier": 2,
      "max_backoff_seconds": 300,
      "retryable_errors": [
        "api_timeout",
        "rate_limited"
      ]
    },
    "tts_dubbing": {
      "max_retries": 2,
      "backoff_base_seconds": 30,
      "backoff_multiplier": 2,
      "max_backoff_seconds": 300,
      "retryable_errors": [
        "model_loading_error",
        "synthesis_timeout",
        "out_of_memory"
      ]
    },
    "remuxing": {
      "max_retries": 2,
      "backoff_base_seconds": 20,
      "backoff_multiplier": 2,
      "max_backoff_seconds": 300,
      "retryable_errors": [
        "codec_error",
        "sync_error",
        "audio_mixing_error"
      ]
    },
    "publishing": {
      "max_retries": 3,
      "backoff_base_seconds": 10,
      "backoff_multiplier": 2,
      "max_backoff_seconds": 300,
      "retryable_errors": [
        "upload_timeout",
        "storage_unavailable",
        "network_error"
      ]
    }
  }
}
```

### Retry Algorithm

```
function retry(job, stage):
    retry_count = job.stages[stage].retry_count
    
    if retry_count >= max_retries[stage]:
        move_to_dlq(job)
        return failure
    
    backoff_seconds = min(
        backoff_base[stage] * (backoff_multiplier[stage] ^ retry_count),
        max_backoff[stage]
    )
    
    next_retry_time = now() + backoff_seconds + random_jitter(0-10%)
    job.stages[stage].next_retry_at = next_retry_time
    
    re_enqueue(job, stage, priority=front_of_queue, retry_time=next_retry_time)
```

### Circuit Breaker Pattern

When a stage experiences high failure rates (>25% failure rate over last 10 minutes):
- Stop accepting new jobs for that stage
- Increase retry backoff exponentially (up to 10 minute max)
- Alert operations team
- Resume normal operation once error rate drops below 5% for 30 minutes

---

## Scaling to 100+ Concurrent Jobs

### Horizontal Scaling Architecture

#### Worker Pool Design

```
┌─ Download Workers (4-8 workers)
│  └─ Download Queue (SQS/Kafka)
│
├─ Separation Workers (GPU cluster, 8-16 workers)
│  └─ Separation Queue
│
├─ Transcription Workers (API-based, 12-24 workers)
│  └─ Transcription Queue
│
├─ Translation Workers (API-based, 20-40 workers, per language)
│  └─ Translation Queues (one per target language)
│
├─ TTS Dubbing Workers (GPU cluster, 16-32 workers)
│  └─ Dubbing Queue (with language sharding)
│
├─ Remuxing Workers (CPU-intensive, 8-16 workers)
│  └─ Remuxing Queue (with language sharding)
│
└─ Publishing Workers (I/O-bound, 8-12 workers)
   └─ Publishing Queue
```

#### Resource Allocation for 100 Concurrent Jobs

| Stage | Worker Count | Instance Type | GPU/CPU | Total Capacity |
|-------|--------------|---------------|---------|-----------------|
| Download | 6 | c5.xlarge | 2 CPU | 6 jobs |
| Separation | 12 | g4dn.xlarge | 1x T4 GPU | 12 jobs |
| Transcription | 20 | m5.2xlarge | 4 CPU | 20 jobs |
| Translation | 40 | m5.large | 2 CPU | 40 jobs (multi-language) |
| TTS Dubbing | 24 | g4dn.2xlarge | 1x T4 GPU | 24 jobs |
| Remuxing | 12 | c5.2xlarge | 4 CPU | 12 jobs |
| Publishing | 8 | t3.large | 2 CPU | 8 jobs |

**Total Infrastructure**: ~122 workers, estimated $8,000-12,000/month for AWS

#### Dynamic Scaling Rules

- **Scale up** if queue depth > 10 jobs for 5 minutes
- **Scale down** if queue depth < 2 jobs for 15 minutes
- **Min workers**: 1 per stage (always available)
- **Max workers**: 2x base count (prevent runaway scaling)
- **Scale-up cooldown**: 2 minutes
- **Scale-down cooldown**: 10 minutes

### Database Scaling

#### Metadata Storage

- Primary database: PostgreSQL or MongoDB (replicated)
- Capacity: 1M job records (~2GB per 100k jobs)
- Index strategy: job_id (primary), status, created_at, source_url
- Backup: Daily snapshots retained for 30 days

#### Query Patterns
- Point queries by job_id (indexed)
- Range queries by status and created_at (composite index)
- Full-text search on source_url (optional, denormalized field)

#### Connection Pool
- Min connections: 10
- Max connections: 100 (scales with worker count)
- Timeout: 30 seconds idle, close and reconnect

### Storage Scaling

#### Object Storage Strategy (S3/GCS)

- **Lifecycle policies**:
  - Keep raw downloads for 14 days
  - Archive checkpoints after job completion
  - Delete temp processing artifacts after 90 days
  - Keep final published files indefinitely

- **Storage tiering**:
  - Active buckets (< 30 days): Standard
  - Archive buckets (30-90 days): Intelligent-Tiering
  - Long-term storage: Glacier (for legal/compliance)

- **Estimated capacity for 100 concurrent jobs**:
  - Average video: 500 MB
  - Intermediate artifacts (3x): 1.5 GB
  - Final output (3 languages): 1.5 GB
  - **Per job**: ~3.5 GB
  - **100 jobs in progress**: 350 GB
  - **Daily (50 jobs/day average)**: 175 GB added daily

#### CDN Caching Strategy
- Cache duration: 1 year for published videos (immutable content)
- Max age: 31536000 seconds
- Enable compression: gzip for manifests, brotli for fallback
- Cache hit ratio target: >95% for published content

### Network Considerations

#### Bandwidth Requirements

- **Download stage**: 20 Mbps (10 concurrent 2 Mbps downloads)
- **Publishing stage**: 80 Mbps (8 concurrent 10 Mbps uploads)
- **Peak egress**: 100 Mbps
- **Solution**: Multi-region deployment with local bandwidth optimization

#### API Rate Limiting Handling

- **Transcription API**: 100 requests/minute (4 requests per job, 20 jobs = 80 requests)
  - Scale across regions or use batch processing
- **Translation API**: 200 requests/minute, 5M characters/day
  - Batch translations (100 segments/request)
  - Parallel requests across 4 API keys
- **Video platforms (YouTube, Instagram)**: Built-in rate limiting
  - Respect Retry-After headers
  - Use exponential backoff

### Monitoring and Alerting for 100 Job Scale

#### Key Metrics

- **Queue depth** (per stage): Alert if > 50 jobs for 10 minutes
- **Worker utilization**: Alert if < 20% or > 95% for 5 minutes
- **Job completion rate**: Alert if < 10 jobs/hour
- **Error rate** (per stage): Alert if > 10% of jobs fail
- **Processing latency** (p50, p95, p99): Track per stage
- **Resource utilization**: CPU, memory, GPU, network per instance

#### Dashboards

- Real-time job queue status (per stage)
- Worker health (online/offline, CPU/memory utilization)
- Job completion timeline (expected vs actual)
- Error rates and top error types
- Cost tracking (hourly spend, per-job cost)

#### Alerting Rules

```
Alert: download_queue_depth > 50 for 10 minutes
Action: Scale up download workers, check for stuck jobs

Alert: separation_gpu_memory_errors > 3 in last hour
Action: Reduce batch size or increase GPU memory limits

Alert: transcription_api_rate_limit_errors > 5 in last hour
Action: Throttle job submission, space out requests

Alert: tts_dubbing_completion_time > 2 hours (p95)
Action: Check GPU availability, scale up workers or optimize model

Alert: publishing_error_rate > 10% in last hour
Action: Check CDN/storage availability, verify credentials
```

---

## Throughput Targets and Performance

### Baseline Throughput

With proper resource allocation, the pipeline can sustain:

- **10-20 jobs/day** with minimal infrastructure (single machine, CPU-only)
- **50-100 jobs/day** with moderate infrastructure (4-6 workers per stage, GPU for separation/dubbing)
- **200-500 jobs/day** with full horizontal scaling (20+ workers per stage, optimized APIs)

### Performance Targets by Stage

| Stage | Target Duration | P95 Duration | Bottleneck |
|-------|-----------------|--------------|-----------|
| Download | 5-10 min | 15 min | Network bandwidth |
| Separation | 15-30 min | 45 min | GPU compute |
| Transcription | 10-20 min | 30 min | API rate limits |
| Translation | 5-10 min | 15 min | API rate limits |
| TTS Dubbing | 30-60 min | 90 min | GPU compute |
| Remuxing | 15-30 min | 45 min | CPU & disk I/O |
| Publishing | 5-10 min | 15 min | Network upload |
| **Total** | **90-170 min** | **240 min** | GPU bottleneck |

### Cost Optimization

#### Cost per Job (100 concurrent load)

- **Compute** (workers): $1.50
- **GPU** (separation + dubbing): $1.20
- **API calls** (transcription, translation, TTS): $0.80
- **Storage** (S3/GCS): $0.30
- **Network** (CDN, egress): $0.40
- **Database** (metadata): $0.10
- **Total**: ~$4.30 per job

#### Throughput vs Cost Tradeoff

- **Fast mode** (4 workers): $6.00/job, 30 jobs/day
- **Standard mode** (12 workers): $4.30/job, 100 jobs/day
- **Batch mode** (20 workers): $3.80/job, 200 jobs/day
- **Scale mode** (40+ workers): $3.20/job, 500+ jobs/day

### Optimization Opportunities

1. **Model quantization**: Reduce TTS/separation model size by 50%, enabling more concurrent jobs
2. **Local caching**: Cache transcription results for duplicate source URLs
3. **Progressive encoding**: Stream publishing while encoding, reduce remuxing time by 30%
4. **Batch API calls**: Group translation requests, reduce API overhead by 20%
5. **GPU memory pooling**: Share GPU between separation and dubbing workers
6. **Content-aware compression**: Different codecs for different video types

---

## Data Retention and Compliance

### Data Retention Policy

| Data Type | Retention Period | Storage Tier | Purpose |
|-----------|------------------|--------------|---------|
| Job metadata | 7 years | Database + Archive | Audit trail, compliance |
| Processing artifacts | 90 days | Object storage | Recovery, optimization |
| Intermediate files | 30 days | Hot storage | Checkpoint recovery |
| Final published files | Indefinite | CDN + Archive | Distribution, archival |
| Error logs | 1 year | Archived logs | Debugging, compliance |
| Metrics/telemetry | 1 year | Time-series DB | Analytics, optimization |

### Privacy and Compliance

- **GDPR**: Implement right-to-be-forgotten (delete all job data on request)
- **CCPA**: Provide data export in machine-readable format
- **HIPAA** (if applicable): Encrypt at-rest and in-transit, audit access logs
- **Copyright**: Track source URLs for rights management

---

## Implementation Timeline

### Phase 1: MVP (Weeks 1-4)
- Single download worker
- Track separation (local GPU)
- Transcription (single language)
- Publishing to S3

### Phase 2: Multi-language (Weeks 5-8)
- Translation support
- TTS dubbing with voice cloning
- Re-muxing with audio mixing
- Retry logic implementation

### Phase 3: Scaling (Weeks 9-12)
- Horizontal worker scaling
- Queue management system
- Checkpoint/recovery mechanism
- Monitoring and alerting

### Phase 4: Optimization (Weeks 13+)
- Cost optimization
- API rate limit handling
- Performance tuning
- Multi-region deployment

---

## Conclusion

This batch pipeline architecture provides a scalable, reliable foundation for processing large volumes of prerecorded media content. By implementing robust job orchestration, checkpointing, and retry logic, the system can reliably scale to 100+ concurrent jobs while maintaining cost-effectiveness and content quality.

Key features enable rapid iteration and optimization:
- Modular stage design for independent scaling
- Comprehensive metadata tracking for debugging
- Checkpoint-based recovery for fault tolerance
- Flexible retry policies for transient failures
- Cost-aware infrastructure decisions

Future enhancements may include smart scheduling, predictive scaling, and advanced analytics capabilities as the system matures.
