# Python Monorepo Setup Guide

This document provides quick-start instructions for the audio ML monorepo.

## Quick Start

### 1. Clone and Setup Virtual Environment

```bash
git clone <repository-url>
cd audio-ml-monorepo
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Poetry and Dependencies

```bash
pip install poetry
poetry install
```

### 3. Install Pre-commit Hooks

```bash
pre-commit install --install-hooks
```

### 4. Verify Installation

```bash
poetry run python -c "import src; print('✓ Setup successful')"
```

## Directory Structure

```
audio-ml-monorepo/
├── src/                          # Source code packages
│   ├── streaming_io/            # Audio I/O handling
│   ├── ml/                      # Machine learning models
│   ├── services/                # Microservices (FastAPI, gRPC)
│   ├── pipelines/               # Data processing pipelines
│   ├── infra/                   # Infrastructure components
│   │   └── config.py            # Configuration management
│   └── utils/                   # Shared utilities
│       └── logging.py           # Structured logging
├── tests/                        # Test suite
│   ├── test_config.py
│   ├── test_logging.py
│   └── conftest.py
├── docs/                         # Documentation
│   ├── ARCHITECTURE.md          # System design
│   └── MODULES.md               # Module reference
├── pyproject.toml               # Poetry configuration
├── pytest.ini                   # Pytest configuration
├── .pre-commit-config.yaml      # Git hooks
├── .env.example                 # Example env config
├── .gitignore                   # Git ignore rules
├── README.md                    # Project overview
└── poetry.lock                  # Dependency lock file
```

## Configuration

### Setting Up Environment

```bash
cp .env.example .env
# Edit .env with your local configuration
```

### Available Settings

See `src/infra/config.py` for complete settings reference:

- **Environment**: `ENVIRONMENT`, `DEBUG`
- **API**: `API_HOST`, `API_PORT`, `API_TITLE`, `API_VERSION`
- **Database**: `DATABASE_URL`, `DATABASE_POOL_SIZE`
- **Redis**: `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB`
- **Logging**: `LOG_LEVEL` (DEBUG, INFO, WARNING, ERROR), `LOG_FORMAT` (json, plain)
- **Models**: `MODEL_CACHE_DIR`, `MODEL_DEVICE` (cpu, cuda)

### Using Configuration in Code

```python
from infra.config import get_settings

settings = get_settings()
print(settings.api_port)      # 8000
print(settings.environment)   # "development"
db_url = settings.database_url
```

## Development Commands

### Run Tests

```bash
# All tests
poetry run pytest tests/ -v

# Specific test file
poetry run pytest tests/test_config.py -v

# With coverage
poetry run pytest tests/ --cov=src --cov-report=html
```

### Type Checking

```bash
poetry run mypy src/
```

### Code Linting and Formatting

```bash
# Check code
poetry run ruff check src/

# Format code
poetry run ruff format src/

# Black check
poetry run black --check src/

# Black format
poetry run black src/
```

### Run Pre-commit Hooks Manually

```bash
poetry run pre-commit run --all-files
```

## Adding Dependencies

### Add Production Dependency

```bash
poetry add package-name
```

### Add Development Dependency

```bash
poetry add --group dev package-name
```

### Examples

```bash
# Add torch (ML framework)
poetry add torch

# Add transformers (HuggingFace)
poetry add transformers

# Add development tool
poetry add --group dev pytest-cov
```

## Project Layout Guidelines

### Creating New Modules

1. **In existing package:**
   ```
   src/services/new_module.py
   tests/test_new_module.py
   ```

2. **New package:**
   ```bash
   mkdir -p src/new_package
   touch src/new_package/__init__.py
   ```

### File Organization

Each module should have:
- Docstring at the top
- Type hints for all functions
- Tests in `tests/test_module.py`
- Descriptive variable/function names

### Import Conventions

```python
# Standard library
import os
import sys
from typing import Optional, List

# Third-party
import pydantic
from fastapi import FastAPI

# Local imports
from infra.config import get_settings
from utils.logging import get_logger
```

## Logging Usage

### Initialize Logging

```python
from utils.logging import setup_logging, get_logger

# Once at application startup
setup_logging(level="INFO", format_type="json")

# In each module
logger = get_logger(__name__)
```

### Log Messages

```python
# Basic logging
logger.info("Application started")

# With context
logger.info("Request processed", request_id="123", user_id="456")

# Using adapter for request context
from utils.logging import StructuredLoggerAdapter

adapter = StructuredLoggerAdapter(logger, context={"request_id": "123"})
adapter.info("Processing step completed", step=1)
```

## Testing Best Practices

### Test Structure

```python
import pytest
from infra.config import Settings

def test_feature_basic():
    """Test basic functionality."""
    result = feature()
    assert result is not None

@pytest.mark.integration
def test_feature_with_service(mock_service):
    """Test with external service."""
    result = feature(mock_service)
    assert result.success

@pytest.mark.slow
def test_feature_performance():
    """Test performance characteristics."""
    start = time.time()
    feature()
    assert time.time() - start < 1.0
```

### Fixtures

```python
@pytest.fixture
def mock_settings():
    return Settings(environment="test", debug=True)

@pytest.fixture
def test_logger(caplog):
    return get_logger("test")
```

## Common Workflows

### Starting Development

```bash
# Activate environment
source venv/bin/activate

# Check everything works
poetry run pytest tests/
poetry run mypy src/

# Start coding
```

### Before Committing

```bash
# Run all checks
poetry run pytest tests/
poetry run mypy src/
poetry run ruff check src/
poetry run black --check src/

# Or use pre-commit
poetry run pre-commit run --all-files

# Commit with conventional message
git commit -m "feat: add new feature"
```

### Debugging

```python
# Add breakpoint (Python 3.7+)
breakpoint()

# Or use pdb
import pdb
pdb.set_trace()

# Run tests with print output
poetry run pytest tests/ -s
```

## Troubleshooting

### Issue: Import errors

**Solution:** Ensure you're in the virtual environment
```bash
source venv/bin/activate
which python  # Should show venv/bin/python
```

### Issue: Dependency conflicts

**Solution:** Regenerate lock file
```bash
rm poetry.lock
poetry lock
poetry install
```

### Issue: Pre-commit hook failures

**Solution:** Run hooks manually to debug
```bash
poetry run pre-commit run --all-files -v
```

### Issue: Module not found errors

**Solution:** Verify package structure
```bash
ls -la src/package_name/__init__.py
poetry run python -c "from package_name import *"
```

## Next Steps

1. **Read the documentation:**
   - `README.md` - Project overview
   - `docs/ARCHITECTURE.md` - System design
   - `docs/MODULES.md` - Module reference

2. **Explore example code:**
   - `src/infra/config.py` - Configuration system
   - `src/utils/logging.py` - Logging utilities
   - `tests/test_*.py` - Test examples

3. **Implement your features:**
   - Start with stub implementations in existing packages
   - Add tests alongside code
   - Follow type hints and code style

4. **Deploy:**
   - Create Dockerfile for containerization
   - Set up CI/CD pipeline
   - Configure deployment environment variables

## Support

For issues or questions:
1. Check the documentation in `docs/`
2. Review test examples in `tests/`
3. Check `.pre-commit-config.yaml` for tool setup
4. Review `pyproject.toml` for dependencies and configuration

## Resources

- [Poetry Documentation](https://python-poetry.org/docs/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [MyPy Documentation](https://mypy.readthedocs.io/)
- [Pytest Documentation](https://docs.pytest.org/)
- [Ruff Documentation](https://docs.astral.sh/ruff/)
