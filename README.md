# Audio ML Monorepo

A Python monorepo for building microservices for audio processing, machine learning, and real-time streaming. This project provides a scalable foundation for audio ML applications with integrated infrastructure, models, services, and utilities.

## Project Structure

```
audio-ml-monorepo/
├── src/
│   ├── streaming_io/      # Real-time audio streaming via WebRTC, HLS, etc.
│   ├── ml/                # ML models and inference utilities
│   ├── services/          # FastAPI and gRPC service implementations
│   ├── pipelines/         # Batch and streaming processing pipelines
│   ├── infra/             # Infrastructure components (DB, Redis, config, tracing)
│   └── utils/             # Shared utilities (logging, type helpers, validators)
├── tests/                 # Test suite
├── pyproject.toml         # Poetry configuration and dependencies
├── .env.example           # Example environment configuration
├── .pre-commit-config.yaml # Pre-commit hooks configuration
├── README.md              # This file
└── .gitignore             # Git ignore patterns
```

### Package Descriptions

#### `streaming_io`
Handles real-time audio streaming and I/O operations:
- WebRTC peer connections
- HLS streaming
- Audio capture and transmission
- Format conversion (PCM16, Opus, etc.)
- Jitter buffer management

#### `ml`
Contains ML models and inference utilities:
- Speech recognition models
- Voice synthesis and cloning
- Audio classification
- Audio enhancement and denoising
- Model loading and caching
- Device management (CPU/GPU)

#### `services`
Microservice implementations:
- FastAPI REST endpoints
- gRPC service definitions
- Request validation
- Response serialization
- Health check endpoints
- API documentation

#### `pipelines`
Orchestration and workflow management:
- Audio processing pipelines
- ML inference pipelines
- Data transformation workflows
- Batch processing
- Streaming data processing

#### `infra`
Infrastructure and system components:
- Database models and connections
- Redis cache client
- Configuration management (`config.py`)
- Distributed tracing setup
- Health monitoring
- Database migrations

#### `utils`
Shared utilities and helpers:
- Structured logging (`logging.py`)
- Type utilities and validation
- Data serialization helpers
- Common exceptions
- Decorators and middleware

## Setup Instructions

### Prerequisites

- Python 3.10+
- pip and Poetry
- Virtual environment (recommended)

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd audio-ml-monorepo
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Poetry:**
   ```bash
   pip install poetry
   ```

4. **Install dependencies:**
   ```bash
   poetry install
   ```

5. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

6. **Verify installation:**
   ```bash
   poetry run python -c "import streaming_io, ml, services, pipelines, infra, utils; print('All packages imported successfully!')"
   ```

### Development Setup

1. **Install pre-commit hooks:**
   ```bash
   pre-commit install --install-hooks
   ```

2. **Verify hooks are installed:**
   ```bash
   pre-commit run --all-files
   ```

## Running Commands

### Type Checking
```bash
poetry run mypy src/
```

### Linting and Formatting
```bash
poetry run ruff check src/
poetry run ruff format src/
```

### Running Tests
```bash
poetry run pytest tests/ -v
```

### Code Coverage
```bash
poetry run pytest tests/ --cov=src --cov-report=html
```

## Configuration Management

### Environment Variables

The application uses Pydantic settings for configuration management. Configuration is loaded from:

1. System environment variables
2. `.env` file (if present)

### Available Settings

See `src/infra/config.py` for all available configuration options:

- **Environment**: `ENVIRONMENT`, `DEBUG`
- **API**: `API_HOST`, `API_PORT`, `API_TITLE`, `API_VERSION`
- **Database**: `DATABASE_URL`, `DATABASE_POOL_SIZE`, `DATABASE_MAX_OVERFLOW`
- **Redis**: `REDIS_URL`, `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB`
- **Logging**: `LOG_LEVEL`, `LOG_FORMAT`
- **Tracing**: `TRACING_ENABLED`, `TRACING_SAMPLE_RATE`
- **Models**: `MODEL_CACHE_DIR`, `MODEL_DEVICE`

### Loading Configuration in Code

```python
from infra.config import get_settings

settings = get_settings()
print(settings.api_port)
```

## Logging

The project uses structured logging with `structlog` for consistent, queryable logs.

### Setting Up Logging

```python
from utils.logging import setup_logging, get_logger

# Initialize logging
setup_logging(level="INFO", format_type="json")

# Get logger
logger = get_logger(__name__)
logger.info("Application started", service="my-service")
```

### Log Output Formats

- **JSON** (production): Structured JSON for log aggregation and querying
- **Plain** (development): Human-readable console output

## Dependencies

### Core Dependencies

- **fastapi** 0.109.0: Modern web framework
- **uvicorn** 0.27.0: ASGI server
- **grpcio** 1.60.1: gRPC framework
- **redis** 5.0.1: Redis client
- **psycopg2-binary** 2.9.9: PostgreSQL adapter
- **pydantic** 2.5.3: Data validation
- **pydantic-settings** 2.1.0: Settings management
- **python-dotenv** 1.0.0: Environment variable management
- **structlog** 24.1.0: Structured logging

Note: ML dependencies (torch, transformers, torchaudio) and WebRTC (aiortc) should be added when needed for your specific use case, as they have significant system dependencies and are platform-specific.

### Development Dependencies

- **mypy** 1.8.0: Static type checker
- **ruff** 0.1.14: Fast Python linter
- **black** 24.1.1: Code formatter
- **pytest** 7.4.4: Testing framework
- **pytest-asyncio** 0.23.3: Async test support
- **pre-commit** 3.6.0: Git hooks framework

## Pre-commit Hooks

The project uses pre-commit hooks to ensure code quality:

- **trailing-whitespace**: Removes trailing whitespace
- **end-of-file-fixer**: Ensures files end with newlines
- **check-yaml**: Validates YAML files
- **check-added-large-files**: Prevents large files from being committed
- **ruff**: Fast linting and formatting
- **mypy**: Static type checking
- **conventional-pre-commit**: Enforces conventional commit messages

Run hooks manually:
```bash
pre-commit run --all-files
```

## Common Tasks

### Adding a New Dependency

```bash
poetry add package-name
```

### Adding a Development Dependency

```bash
poetry add --group dev package-name
```

### Creating a New Module

1. Create package directory in appropriate location under `src/`
2. Add `__init__.py` with module documentation
3. Implement functionality
4. Add type hints
5. Write tests in `tests/`

### Database Setup

1. Configure `DATABASE_URL` in `.env`
2. Create migration files
3. Run migrations: `poetry run alembic upgrade head`

### Running a Service

```bash
poetry run uvicorn services.api.main:app --reload
```

## Troubleshooting

### Port Already in Use
```bash
lsof -i :8000  # Find process using port
kill -9 <PID>  # Kill the process
```

### Virtual Environment Issues
```bash
deactivate  # Exit current venv
rm -rf venv/  # Remove venv
python3 -m venv venv  # Create new venv
source venv/bin/activate
poetry install
```

### Import Errors
Ensure you're in the virtual environment:
```bash
source venv/bin/activate
poetry run python -c "import src; print(src.__file__)"
```

## Contributing

1. Create a feature branch: `git checkout -b feat/your-feature`
2. Install pre-commit hooks: `pre-commit install --install-hooks`
3. Make your changes
4. Ensure all checks pass: `pre-commit run --all-files`
5. Commit with conventional messages: `git commit -m "feat: add new feature"`
6. Push and create a pull request

## License

[Add your license here]

## Support

For issues, questions, or contributions, please open an issue or contact the development team.
