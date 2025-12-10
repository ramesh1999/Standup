# Module Reference

This document provides detailed descriptions of each module and guidance for using them.

## `src/streaming_io` - Audio Streaming and I/O

Real-time audio streaming and I/O handling for various protocols.

### Purpose

Provides abstractions and implementations for:
- Capturing audio from microphones and other input devices
- Transmitting audio over various protocols (WebRTC, HLS, RTMP)
- Receiving audio streams from remote sources
- Format conversion between different audio codecs
- Buffering and jitter management

### When to Use

- Building real-time communication applications
- Streaming audio to/from browsers via WebRTC
- Creating live streaming services with HLS
- Building conferencing systems

### Example Usage

```python
# (Placeholder - implement as needed)
from streaming_io import AudioCapture

capture = AudioCapture(device_id=0)
audio_data = capture.read_frame()
```

### Dependencies

- gRPC/FastAPI for service communication
- `aiortc` for WebRTC (optional, system dependencies)
- Audio system libraries (ALSA, PulseAudio, Windows Audio)

### Future Implementation

Planned components:
- `WebRTCPeerConnection`: WebRTC peer management
- `HLSStreamer`: HLS streaming server
- `AudioFormat`: Audio format conversion
- `JitterBuffer`: Real-time jitter buffering

---

## `src/ml` - Machine Learning Models

ML model loading, inference, and management.

### Purpose

Provides:
- Model loading from HuggingFace, local paths, or S3
- Inference execution with batching support
- Model caching for performance
- GPU/CPU device management
- Support for various model types (transformers, custom)

### When to Use

- Running speech recognition models
- Voice synthesis and cloning
- Audio classification
- Feature extraction
- Model inference in microservices

### Example Usage

```python
# (Placeholder - implement as needed)
from ml import ModelManager

manager = ModelManager(device="cuda")
model = manager.load_model("openai/whisper-base")
result = model.transcribe(audio_data)
```

### Dependencies

- `transformers`: HuggingFace model hub
- `torch`: PyTorch (optional)
- `pydantic`: Model configuration

### Future Implementation

Planned components:
- `ModelManager`: Model lifecycle management
- `TransformerModel`: Hugging Face model wrapper
- `BatchInference`: Batch processing utilities
- `ModelCache`: LRU cache for loaded models
- `DeviceManager`: GPU/CPU device selection

---

## `src/services` - Microservice APIs

FastAPI and gRPC service implementations.

### Purpose

Provides:
- REST API endpoints via FastAPI
- gRPC service definitions
- Request/response validation (Pydantic)
- Error handling and standardized responses
- Health check endpoints
- API documentation (OpenAPI/Swagger)

### When to Use

- Building REST APIs for audio processing
- Inter-service gRPC communication
- API request validation and serialization
- Service health monitoring

### Example Usage

```python
# (Placeholder - implement as needed)
from services.api import app

@app.post("/api/transcribe")
async def transcribe(audio: UploadFile) -> TranscriptionResponse:
    """Transcribe uploaded audio file."""
    pass
```

### Dependencies

- `fastapi`: Web framework
- `uvicorn`: ASGI server
- `grpcio`: gRPC framework
- `pydantic`: Data validation

### Future Implementation

Planned components:
- `FastAPI` app factory
- `TranscriptionService`: Transcription API
- `SynthesisService`: Voice synthesis API
- `HealthCheck`: Service health endpoints
- `ErrorHandler`: Unified error handling middleware

---

## `src/pipelines` - Data Processing Pipelines

Pipeline orchestration and workflow management.

### Purpose

Provides:
- Base pipeline abstraction
- Audio processing workflow definitions
- ML inference pipeline orchestration
- Batch processing job management
- Streaming data pipeline management
- Error handling and retry logic

### When to Use

- Building multi-stage audio processing workflows
- Orchestrating complex ML inference chains
- Batch processing large audio files
- Real-time streaming data pipelines
- Defining reusable processing steps

### Example Usage

```python
# (Placeholder - implement as needed)
from pipelines import AudioPipeline

class TranscriptionPipeline(AudioPipeline):
    async def process(self, audio_data):
        # 1. Audio preprocessing
        preprocessed = await self.preprocess(audio_data)
        # 2. ML inference
        transcription = await self.transcribe(preprocessed)
        # 3. Post-processing
        return await self.postprocess(transcription)

pipeline = TranscriptionPipeline()
result = await pipeline.process(audio)
```

### Dependencies

- `asyncio`: Async workflow support
- `pydantic`: Configuration validation

### Future Implementation

Planned components:
- `BasePipeline`: Abstract base class
- `AudioPipeline`: Audio-specific pipeline
- `MLPipeline`: ML inference orchestration
- `StreamingPipeline`: Real-time data processing
- `BatchPipeline`: Batch job processing
- `PipelineMetrics`: Monitoring and metrics

---

## `src/infra` - Infrastructure Components

System-level infrastructure and configuration.

### Purpose

Provides:
- Centralized configuration management (Pydantic settings)
- Database connection pooling and ORM setup
- Redis cache client
- Distributed tracing initialization
- Service health checks
- Environment-based configuration

### When to Use

- Initializing application configuration
- Connecting to databases
- Setting up caching
- Configuring logging and tracing
- Health monitoring

### Example Usage

```python
from infra.config import get_settings

# Get configuration
settings = get_settings()
db_url = settings.database_url
redis_url = settings.get_redis_url()

# Use in application
from infra.database import get_db
db = next(get_db())
```

### `config.py` - Configuration Management

**Key Classes:**
- `Settings`: Pydantic model for all application settings

**Key Functions:**
- `get_settings()`: Get global settings singleton
- `load_settings()`: Load fresh settings instance

**Features:**
- Environment variable support
- `.env` file loading
- Per-environment overrides
- Type validation
- Default values with descriptions

**Usage:**
```python
from infra.config import get_settings

settings = get_settings()
print(settings.api_port)  # 8000
print(settings.environment)  # 'development'
```

### Dependencies

- `pydantic`: Data validation
- `pydantic-settings`: Settings management
- `python-dotenv`: .env file loading

### Future Implementation

Planned components:
- `database.py`: SQLAlchemy ORM setup
- `redis.py`: Redis cache utilities
- `tracing.py`: OpenTelemetry/Jaeger setup
- `health.py`: Health check endpoints
- `migrations.py`: Database migration support

---

## `src/utils` - Shared Utilities

Common utilities and helper functions.

### Purpose

Provides:
- Structured logging with context
- Type utilities and validation
- Data serialization helpers
- Common exceptions
- Decorators (retry, timeout, caching)
- String and data utilities

### When to Use

- Adding logging to any module
- Common error handling
- Data validation
- Retry logic for unreliable operations
- Common string/data transformations

### `logging.py` - Structured Logging

**Key Functions:**
- `setup_logging()`: Initialize logging configuration
- `get_logger()`: Get a logger instance
- `StructuredLoggerAdapter`: Logger with bound context

**Features:**
- JSON or plain text output
- Structured logging with context
- Log level control
- Integration with stdlib logging

**Usage:**
```python
from utils.logging import setup_logging, get_logger

# Initialize logging
setup_logging(level="INFO", format_type="json")

# Get logger
logger = get_logger(__name__)
logger.info("Event happened", user_id=123, request_id="abc")

# With adapter
adapter = StructuredLoggerAdapter(logger, context={"request_id": "123"})
adapter.info("Processing", step=1)
```

### Dependencies

- `structlog`: Structured logging
- `python`: Standard library (logging, sys)

### Future Implementation

Planned components:
- `exceptions.py`: Custom exception classes
- `decorators.py`: @retry, @timeout, @cached
- `validators.py`: Data validation utilities
- `serializers.py`: JSON/data serialization
- `types.py`: Type utilities and helpers

---

## Cross-Module Communication

### Within Same Service

```python
# Direct imports
from ml.inference import ModelRunner
from infra.config import get_settings
```

### Between Services

**Synchronous:** REST API via FastAPI
```python
import httpx

async def call_other_service(data):
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://other-service:8000/api/process",
            json=data
        )
        return response.json()
```

**Asynchronous:** gRPC
```python
# (Planned) gRPC stub for service-to-service calls
from services.grpc import service_pb2, service_pb2_grpc

channel = grpc.aio.secure_channel('other-service:50051', credentials)
stub = service_pb2_grpc.ServiceStub(channel)
```

---

## Best Practices

### 1. Configuration

✅ Do:
- Use `get_settings()` to access configuration
- Define all settings in `infra/config.py`
- Use environment variables for secrets

❌ Don't:
- Hardcode configuration values
- Use `.env` in version control
- Mix configuration in different modules

### 2. Logging

✅ Do:
- Use structured logging with context
- Log at appropriate levels (DEBUG, INFO, WARNING, ERROR)
- Include relevant context in log messages

❌ Don't:
- Use print() statements in production code
- Log sensitive information
- Ignore exceptions

### 3. Error Handling

✅ Do:
- Define custom exceptions in `utils/exceptions.py`
- Handle errors gracefully
- Log exceptions with context

❌ Don't:
- Catch all exceptions silently
- Raise generic Exception
- Ignore errors

### 4. Type Safety

✅ Do:
- Add type hints to all functions
- Use Pydantic models for data
- Run mypy regularly

❌ Don't:
- Use `Any` type except where necessary
- Skip type hints
- Mix typed and untyped code

### 5. Testing

✅ Do:
- Write unit tests for core logic
- Use pytest fixtures for setup
- Test error cases

❌ Don't:
- Skip testing of edge cases
- Write integration tests without external services
- Mock everything (some real interactions are needed)

---

## Common Patterns

### Configuration-Dependent Initialization

```python
from infra.config import get_settings

class MyService:
    def __init__(self):
        settings = get_settings()
        self.api_port = settings.api_port
        self.debug = settings.debug
```

### Async Pipeline Processing

```python
async def process_pipeline(data):
    step1 = await step1_processor(data)
    step2 = await step2_processor(step1)
    step3 = await step3_processor(step2)
    return step3
```

### Dependency Injection in Tests

```python
@pytest.fixture
def mock_settings():
    return Settings(environment="test", debug=True)

def test_with_settings(mock_settings):
    # Use mock_settings in test
    pass
```
