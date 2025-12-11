# CI/CD Guide

This document describes the continuous integration and continuous deployment (CI/CD) pipeline for the application.

## Table of Contents

- [Overview](#overview)
- [GitHub Actions Workflows](#github-actions-workflows)
- [Testing](#testing)
- [Code Quality](#code-quality)
- [Docker Image Building](#docker-image-building)
- [Helm Chart Validation](#helm-chart-validation)
- [Deployment](#deployment)

## Overview

The CI/CD pipeline automates:
- Linting and code quality checks
- Unit tests and coverage validation
- Docker image building and pushing
- Helm chart validation
- Deployment to Kubernetes

All workflows are triggered on:
- Push to `main` branch
- Pull requests to `main` branch
- Tag pushes for releases (Docker workflow)

## GitHub Actions Workflows

### File Structure

```
.github/
└── workflows/
    ├── lint.yml          # Linting and formatting checks
    ├── test.yml          # Unit tests and coverage
    ├── docker.yml        # Docker build and push
    └── helm.yml          # Helm chart validation
```

### Workflow Files

#### 1. Lint Workflow (`.github/workflows/lint.yml`)

**Triggers**: Push to main, Pull requests

**Steps**:
1. Checkout code
2. Set up Python 3.10
3. Install dependencies from `pyproject.toml`
4. Run ruff linter
5. Check code formatting with black
6. Type check with mypy

**Configuration**:
- Python version: 3.10
- Cache: pip dependencies

**Failure Criteria**:
- Any linting errors
- Code formatting issues
- Type check failures

```bash
# Run locally
ruff check app tests
black --check app tests
mypy app
```

#### 2. Test Workflow (`.github/workflows/test.yml`)

**Triggers**: Push to main, Pull requests

**Services**:
- PostgreSQL 15
- Redis 7

**Steps**:
1. Checkout code
2. Set up Python 3.10
3. Start PostgreSQL and Redis services
4. Install dependencies
5. Run pytest with coverage
6. Upload coverage to Codecov

**Configuration**:
- Coverage threshold: 80%
- Test discovery: `tests/test_*.py`
- Pytest plugins: pytest-cov, pytest-asyncio

**Failure Criteria**:
- Test failures
- Coverage below 80%

```bash
# Run locally
pytest tests/ -v --cov=app --cov-report=term-missing --cov-fail-under=80
```

#### 3. Docker Workflow (`.github/workflows/docker.yml`)

**Triggers**: Push to main, Pull requests, Tag pushes

**Steps**:
1. Checkout code
2. Set up Docker Buildx
3. Log in to GitHub Container Registry (only on push)
4. Extract metadata (tags, labels)
5. Build and push Docker image

**Configuration**:
- Registry: ghcr.io
- Image: ghcr.io/${{ github.repository }}/app
- Tags: branch, semver, SHA
- Caching: Enabled via buildx

**Push Conditions**:
- Only on push to main or tag
- Skipped on pull requests

```bash
# Build locally
docker build -t app:latest .

# Tag and push
docker tag app:latest ghcr.io/owner/repo:latest
docker push ghcr.io/owner/repo:latest
```

#### 4. Helm Workflow (`.github/workflows/helm.yml`)

**Triggers**: Changes to `helm/**` directory

**Steps**:
1. Checkout code
2. Set up Helm 3.13
3. Lint Helm chart
4. Validate Helm templates
5. Check dependencies
6. Run strict linting

**Configuration**:
- Helm version: 3.13.0
- Chart path: helm/app/

**Failure Criteria**:
- Helm lint errors
- Template validation errors
- Strict linting issues

```bash
# Run locally
helm lint helm/app/
helm template app helm/app/ --validate
```

## Testing

### Test Organization

```
tests/
├── __init__.py
├── conftest.py           # Shared fixtures
├── test_main.py         # Application tests
├── test_config.py       # Configuration tests
└── test_observability.py # Observability tests
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=app --cov-report=html

# Run specific test file
pytest tests/test_main.py -v

# Run specific test function
pytest tests/test_main.py::test_health_endpoint -v

# Run with markers
pytest tests/ -m "integration" -v
```

### Coverage Requirements

- **Minimum coverage**: 80%
- **Coverage report**: HTML and terminal formats
- **Excluded**: `tests/`, `__pycache__`, migrations

### Test Fixtures

Common fixtures from `conftest.py`:

```python
@pytest.fixture
def test_settings() -> Settings:
    """Test application settings"""

@pytest.fixture
def app():
    """FastAPI application instance"""

@pytest.fixture
def client(app):
    """TestClient for making requests"""
```

### Example Test

```python
def test_health_endpoint(client: TestClient):
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
```

## Code Quality

### Linting with Ruff

Configuration in `pyproject.toml`:

```toml
[tool.ruff]
line-length = 100
target-version = "py310"
select = ["E", "F", "W", "I", "N"]
```

Rules:
- **E**: PEP 8 errors
- **F**: PyFlakes (undefined names, unused imports)
- **W**: PEP 8 warnings
- **I**: Import sorting (isort)
- **N**: PEP 8 naming conventions

### Code Formatting with Black

Configuration in `pyproject.toml`:

```toml
[tool.black]
line-length = 100
target-version = ["py310"]
```

### Type Checking with MyPy

Configuration in `pyproject.toml`:

```toml
[tool.mypy]
python_version = "3.10"
disallow_untyped_defs = false
ignore_missing_imports = true
```

## Docker Image Building

### Multi-Stage Build

The Dockerfile uses multi-stage builds to minimize image size:

1. **Builder Stage**: Install build dependencies and Python packages
2. **Runtime Stage**: Copy only necessary files and dependencies

### Image Optimization

- Base image: python:3.10-slim (minimal)
- Non-root user: appuser (UID 1000)
- No build artifacts in final image
- Health check included

### Image Tagging Strategy

Tags are applied automatically by the Docker workflow:

- **Branch tags**: `main`, `develop`, `feature-*`
- **Semantic version**: `v1.0.0`, `v1.0`, `v1`
- **SHA tags**: Git commit SHA for traceability
- **Latest tag**: Latest build on main branch

### Docker Registry

Images are pushed to GitHub Container Registry (GHCR):

```
ghcr.io/owner/repository:tag
```

### Pulling Images

```bash
# Log in
docker login ghcr.io

# Pull image
docker pull ghcr.io/owner/repo:main

# Use in docker-compose
image: ghcr.io/owner/repo:v1.0.0
```

## Helm Chart Validation

### Chart Linting

Helm linting checks:
- YAML syntax
- Required fields
- Chart structure
- Values schema

### Template Validation

Validates that Helm templates render correctly with values.

### Dependency Checking

Verifies chart dependencies are available.

### Manual Validation

```bash
# Lint chart
helm lint helm/app/

# Validate templates
helm template app helm/app/ --validate

# Dry-run install
helm install app helm/app/ --dry-run --debug

# Check template output
helm template app helm/app/ > /tmp/output.yaml
```

## Deployment

### Continuous Deployment (CD)

The pipeline supports manual deployments:

1. **Build Artifact**: Docker image tagged and pushed
2. **Deployment Trigger**: Manual or automatic via ArgoCD
3. **Helm Deployment**: Install/upgrade Helm chart on cluster

### Manual Deployment Steps

```bash
# 1. Get latest image tag
docker pull ghcr.io/owner/repo:main

# 2. Update values.yaml
image:
  tag: main

# 3. Deploy with Helm
helm upgrade --install app helm/app/ \
  --values helm/app/values.yaml \
  --namespace production

# 4. Verify deployment
kubectl rollout status deployment/app -n production
```

### GitOps Workflow (Optional)

With ArgoCD or Flux:

1. Push code to main
2. CI builds and pushes Docker image
3. CD updates Helm values with new image tag
4. GitOps tool detects changes and deploys

## Environment Variables

### Build Environment

- `REGISTRY`: Container registry (ghcr.io)
- `IMAGE_NAME`: Image name from repository

### Secrets (Configure in GitHub)

- `GITHUB_TOKEN`: Automatically available for GHCR access

### Required Secrets for Production

Add these as GitHub secrets for production deployments:

```
KUBE_CONFIG              # Kubernetes config
DOCKER_USERNAME          # Docker registry username
DOCKER_PASSWORD          # Docker registry password
SLACK_WEBHOOK_URL        # For notifications
```

## Troubleshooting

### Linting Failures

```bash
# Auto-fix issues
black app tests
ruff check app tests --fix

# Check specific issues
mypy app --show-error-codes
```

### Test Failures

```bash
# Run tests locally with same environment
pytest tests/ -v

# Check test output
pytest tests/ -v -s  # Show print statements

# Debug specific test
pytest tests/test_main.py::test_health_endpoint -vv
```

### Docker Build Failures

```bash
# Build locally to debug
docker build -t app:test .

# Check dependencies
pip install -e ".
```

### Helm Validation Failures

```bash
# Check YAML syntax
yamllint helm/app/

# Validate templates
helm template app helm/app/ --debug

# Check values
helm show values helm/app/
```

## Best Practices

1. **Keep CI Fast**: Run only necessary checks
2. **Parallel Jobs**: Use matrix strategy for multiple Python versions
3. **Caching**: Cache dependencies to speed up builds
4. **Branch Protection**: Require passing checks before merging
5. **Code Review**: Require approvals before merging
6. **Automated Testing**: Don't skip tests on main branch
7. **Semantic Versioning**: Use proper tags for releases
8. **Image Scanning**: Scan images for vulnerabilities
9. **Credentials**: Use GitHub secrets, never commit credentials
10. **Documentation**: Keep CI/CD docs updated

## References

- [GitHub Actions Docs](https://docs.github.com/en/actions)
- [Helm Documentation](https://helm.sh/docs/)
- [Docker Build Documentation](https://docs.docker.com/build/)
- [pytest Documentation](https://docs.pytest.org/)
- [MyPy Documentation](https://mypy.readthedocs.io/)
