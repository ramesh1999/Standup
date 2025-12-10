# Architecture Documentation

## Overview

This is a Python monorepo designed to host all microservice components for audio ML applications. The architecture is modular, scalable, and designed for independent deployment of microservices.

## Directory Structure

```
audio-ml-monorepo/
├── src/
│   ├── streaming_io/      # Audio I/O and real-time streaming
│   ├── ml/                # ML models and inference
│   ├── services/          # Microservice APIs
│   ├── pipelines/         # Data processing pipelines
│   ├── infra/             # Infrastructure and system components
│   └── utils/             # Shared utilities
├── tests/                 # Test suite
├── docs/                  # Documentation
└── pyproject.toml         # Poetry configuration
```

## Module Descriptions

### `src/streaming_io`

**Purpose:** Handle real-time audio streaming and I/O operations.

**Responsibilities:**
- WebRTC peer connections
- HLS streaming setup and management
- Audio capture and transmission
- Format conversion (PCM16, Opus, etc.)
- Jitter buffer management for real-time playback
- Device management (microphone, speaker)

**Key Components:**
- `audio_capture.py`: Audio capture from devices
- `audio_transmitter.py`: Audio transmission protocols
- `format_conversion.py`: Audio format conversion utilities

### `src/ml`

**Purpose:** Contain ML models and inference utilities.

**Responsibilities:**
- Speech recognition model loading and inference
- Voice synthesis and cloning
- Audio classification and enhancement
- Model caching and lifecycle management
- GPU/CPU device management
- Model loading from HuggingFace or local paths

**Key Components:**
- `models/`: Pre-trained model implementations
- `inference.py`: Inference engine and model runner
- `model_cache.py`: Model caching and retrieval
- `device_manager.py`: GPU/CPU device handling

### `src/services`

**Purpose:** Microservice implementation with REST and gRPC APIs.

**Responsibilities:**
- FastAPI REST endpoints for audio processing
- gRPC service definitions for inter-service communication
- Request validation and serialization
- Response formatting and error handling
- API documentation generation
- Health check endpoints

**Key Components:**
- `api/`: FastAPI application and routes
- `grpc/`: gRPC service definitions
- `models/`: Pydantic request/response models
- `middleware/`: Request logging, auth, error handling

### `src/pipelines`

**Purpose:** Orchestration and workflow management for data processing.

**Responsibilities:**
- Define audio processing workflows
- ML inference pipeline orchestration
- Data transformation and validation
- Batch processing job management
- Streaming data pipeline management
- Pipeline monitoring and metrics

**Key Components:**
- `base.py`: Base pipeline abstract class
- `audio_pipeline.py`: Audio processing pipeline
- `ml_pipeline.py`: ML inference pipeline
- `streaming_pipeline.py`: Real-time data streaming
- `batch_pipeline.py`: Batch job processing

### `src/infra`

**Purpose:** Infrastructure and system-level components.

**Responsibilities:**
- Application configuration management
- Database connections and migrations
- Redis cache setup and utilities
- Distributed tracing initialization
- Health monitoring and readiness checks
- Logging configuration

**Key Components:**
- `config.py`: Centralized settings (Pydantic)
- `database.py`: Database connection and ORM setup
- `redis.py`: Redis client and cache utilities
- `tracing.py`: Distributed tracing setup
- `health.py`: Health check endpoints

### `src/utils`

**Purpose:** Shared utilities and helper functions.

**Responsibilities:**
- Structured logging with context
- Type utilities and validation
- Data serialization helpers
- Common exceptions and error handling
- Decorators (retry, timeout, caching)
- Common string and data utilities

**Key Components:**
- `logging.py`: Structured logging setup
- `exceptions.py`: Custom exception classes
- `decorators.py`: Common decorators
- `validators.py`: Data validation utilities
- `serializers.py`: JSON and data serialization

## Configuration Management

### Configuration Hierarchy

Configuration is loaded in the following order (later overrides earlier):

1. **Default values** (in `Settings` class)
2. **`.env` file** (project root)
3. **Environment variables** (system/container)

### Using Configuration

```python
from infra.config import get_settings

settings = get_settings()
db_url = settings.database_url
api_port = settings.api_port
```

### Available Settings

See `.env.example` for all available configuration options.

### Per-Environment Configuration

Create environment-specific `.env` files:
- `.env.development` - Local development
- `.env.staging` - Staging environment
- `.env.production` - Production environment

Load specific environment:
```bash
export ENVIRONMENT=staging
poetry run python -m services.api
```

## Logging Strategy

### Structured Logging

The project uses `structlog` for structured, queryable logging:

```python
from utils.logging import get_logger

logger = get_logger(__name__)
logger.info("Processing started", request_id="123", user_id="456")
```

### Log Formats

- **JSON** (production): Machine-readable format for log aggregation
- **Plain** (development): Human-readable console output

### Using Logger Adapter

```python
from utils.logging import StructuredLoggerAdapter, get_logger

logger = get_logger(__name__)
adapter = logger.bind(request_id="123")
adapter.info("Event occurred", key="value")
```

## Type Safety

### MyPy Configuration

The project uses `mypy` for static type checking:

```bash
poetry run mypy src/
```

Configuration in `pyproject.toml`:
- Python version: 3.10+
- Missing imports ignored (for untyped packages)
- Silent import following

### Code Style

The project uses:
- **Ruff** for fast linting
- **Black** for code formatting (100 char line length)
- **isort** for import sorting (via ruff)

## Testing Strategy

### Test Structure

```
tests/
├── test_config.py       # Configuration tests
├── test_logging.py      # Logging tests
├── unit/                # Unit tests by module
├── integration/         # Integration tests
└── conftest.py          # Pytest fixtures
```

### Running Tests

```bash
# Run all tests
poetry run pytest tests/ -v

# Run with coverage
poetry run pytest tests/ --cov=src --cov-report=html

# Run specific test
poetry run pytest tests/test_config.py -v

# Run with markers
poetry run pytest -m unit
```

### Test Markers

- `@pytest.mark.unit` - Unit tests (no external dependencies)
- `@pytest.mark.integration` - Integration tests (requires services)
- `@pytest.mark.slow` - Slow tests to run separately

## Development Workflow

### Setup

```bash
git clone <repository>
cd audio-ml-monorepo
python3 -m venv venv
source venv/bin/activate
poetry install
pre-commit install --install-hooks
```

### Pre-commit Hooks

Automatically run on every commit:
- Trailing whitespace removal
- YAML validation
- Ruff linting and formatting
- MyPy type checking
- Conventional commit message validation

### Common Commands

```bash
# Code quality
poetry run ruff check src/          # Lint
poetry run ruff format src/         # Format
poetry run mypy src/               # Type check
poetry run black --check src/      # Black check
poetry run pytest tests/           # Run tests

# Manual pre-commit check
poetry run pre-commit run --all-files

# Add new dependency
poetry add package-name

# Add dev dependency
poetry add --group dev package-name
```

## Deployment

### Docker Containerization

Example Dockerfile for a service:

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY pyproject.toml poetry.lock ./
RUN pip install poetry && poetry install --no-dev

COPY src/ ./src/
EXPOSE 8000
CMD ["poetry", "run", "uvicorn", "services.api:app", "--host", "0.0.0.0"]
```

### Kubernetes Configuration

Each service can be deployed independently with:
- ConfigMaps for environment configuration
- Secrets for sensitive data
- Health check probes
- Resource limits and requests

### Service Communication

- **Synchronous**: FastAPI REST endpoints
- **Asynchronous**: gRPC for inter-service calls
- **Async Processing**: Redis queue/Celery

## Performance Considerations

### Caching

- **Model caching**: Load models once, reuse in memory
- **Redis caching**: Cache API responses and intermediate results
- **Database connection pooling**: Reuse DB connections

### Async Operations

- Use `asyncio` for I/O-bound operations
- FastAPI integrates with `async def` endpoints
- `pytest-asyncio` for testing async code

### Monitoring

- Structured logs for aggregation (ELK, DataDog)
- Distributed tracing (Jaeger, OpenTelemetry)
- Health check endpoints
- Prometheus metrics (optional)

## Security

### Configuration

- Sensitive data via environment variables (`.env`)
- No secrets in version control
- Support for external secret management (Vault, etc.)

### Input Validation

- Pydantic models for request validation
- Type hints for all public APIs
- Custom validators for complex logic

## Extensibility

### Adding New Packages

1. Create package directory in `src/`
2. Add `__init__.py` with module documentation
3. Update `pyproject.toml` with new package
4. Write tests
5. Update this documentation

### Adding New Services

1. Create service module in `src/services/`
2. Define FastAPI routes and gRPC services
3. Add health check endpoints
4. Document API in OpenAPI/gRPC schema
5. Add integration tests

## Troubleshooting

### Common Issues

**Import Errors**: Ensure you're in the correct virtual environment
```bash
source venv/bin/activate
poetry run python -c "import src"
```

**Dependency Conflicts**: Regenerate lock file
```bash
rm poetry.lock
poetry install
```

**Pre-commit Hook Failures**: Run manually to debug
```bash
poetry run pre-commit run --all-files
```

## References

- [Poetry Documentation](https://python-poetry.org/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Structlog Documentation](https://www.structlog.org/)
- [MyPy Documentation](https://mypy.readthedocs.io/)
