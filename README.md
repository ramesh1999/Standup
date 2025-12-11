# Application - Infrastructure and CI/CD Baseline

A containerized Python FastAPI application with comprehensive observability, CI/CD pipeline, and Kubernetes deployment infrastructure.

## Features

✨ **Core Application**
- FastAPI web framework
- PostgreSQL database integration
- Redis caching
- RabbitMQ message broker support

🔍 **Observability**
- OpenTelemetry tracing with Jaeger
- Prometheus metrics collection
- Structured logging with structlog
- Health check endpoints (liveness, readiness)

🐳 **Containerization**
- Multi-stage Dockerfile for CPU baseline
- Docker Compose for local development stack
- Non-root user for security
- Health checks included

☸️ **Kubernetes & Helm**
- Production-ready Helm chart
- Horizontal Pod Autoscaling (HPA)
- Configurable resources and probes
- Secrets management
- Security context (non-root, read-only filesystem)

🔄 **CI/CD**
- GitHub Actions workflows
- Automated linting (ruff, black, mypy)
- Comprehensive testing (pytest) with 80%+ coverage
- Docker image build and push
- Helm chart validation

📝 **Documentation**
- Deployment guide (Docker Compose & Kubernetes)
- CI/CD pipeline documentation
- Architecture and configuration details

## Quick Start

### Local Development

```bash
# Clone repository
git clone <repository-url>
cd <repository>

# Create environment file
cat > .env << EOF
DB_USER=user
DB_PASSWORD=password
DB_NAME=app
RABBITMQ_USER=guest
RABBITMQ_PASSWORD=guest
LOG_LEVEL=INFO
EOF

# Start services
docker-compose up -d

# Verify services
docker-compose ps
```

### Access Points

| Service | URL | Purpose |
|---------|-----|---------|
| Application | http://localhost:8000 | Main API |
| Metrics | http://localhost:8001/metrics | Prometheus metrics |
| Prometheus | http://localhost:9090 | Metrics UI |
| Jaeger | http://localhost:16686 | Tracing UI |
| RabbitMQ | http://localhost:15672 | Message broker (guest/guest) |
| PostgreSQL | localhost:5432 | Database |
| Redis | localhost:6379 | Cache |

## Project Structure

```
.
├── app/                          # Application source code
│   ├── __init__.py
│   ├── main.py                  # FastAPI application
│   ├── config.py                # Configuration management
│   └── observability.py         # Tracing, metrics, logging
├── helm/                         # Helm chart
│   └── app/
│       ├── Chart.yaml
│       ├── values.yaml
│       └── templates/           # K8s manifests
├── tests/                        # Unit tests (80%+ coverage)
│   ├── conftest.py
│   ├── test_main.py
│   ├── test_config.py
│   └── test_observability.py
├── .github/workflows/            # CI/CD pipelines
│   ├── lint.yml
│   ├── test.yml
│   ├── docker.yml
│   └── helm.yml
├── monitoring/                   # Prometheus config
│   └── prometheus.yml
├── docs/                         # Documentation
│   ├── DEPLOYMENT.md
│   └── CI_CD.md
├── Dockerfile                    # Multi-stage build
├── docker-compose.yml            # Local stack
├── pyproject.toml                # Python configuration
└── README.md                      # This file
```

## Installation

### Requirements

- Python 3.10+
- Docker & Docker Compose (for local development)
- Kubernetes 1.24+ (for production)
- Helm 3.0+ (for production)

### Development Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v --cov=app

# Run linting
ruff check app tests
black --check app tests
mypy app
```

## Configuration

### Environment Variables

Key configuration variables (see `app/config.py`):

```bash
# Core
APP_NAME=app
DEBUG=false
LOG_LEVEL=INFO

# Database
DATABASE_URL=postgresql://user:password@db:5432/app

# Cache
REDIS_URL=redis://redis:6379/0

# OpenTelemetry
OTEL_ENABLED=true
OTEL_JAEGER_AGENT_HOST=jaeger
OTEL_JAEGER_AGENT_PORT=6831

# Logging
STRUCTURED_LOGGING=true

# Prometheus
PROMETHEUS_ENABLED=true
METRICS_PORT=8001
```

### Secrets Management

**Local (Docker Compose)**: Load from `.env` file
**Kubernetes**: Use Kubernetes Secret objects

```bash
kubectl create secret generic app-secrets \
  --from-literal=DATABASE_URL=postgresql://... \
  --from-literal=REDIS_URL=redis://...
```

## API Endpoints

### Health & Status

- `GET /health` - Health status
- `GET /readiness` - Readiness for traffic
- `GET /liveness` - Process liveness
- `GET /api/v1/status` - Application status
- `GET /metrics` - Prometheus metrics

## Testing

### Running Tests

```bash
# All tests with coverage
pytest tests/ -v --cov=app --cov-report=html

# Specific test file
pytest tests/test_main.py -v

# With markers
pytest tests/ -m "integration"
```

### Coverage

- Target: **80%+ coverage**
- Reports: HTML and terminal formats
- Configuration: `pyproject.toml` [tool.pytest.ini_options]

### Test Structure

- Unit tests for configuration and observability
- Integration tests for API endpoints
- Fixture-based test setup in `conftest.py`

## Deployment

### Docker Compose (Local/Development)

```bash
docker-compose up -d
docker-compose logs -f app
docker-compose down
```

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for detailed instructions.

### Kubernetes with Helm (Production)

```bash
# Install
helm install app helm/app/ \
  --namespace production \
  --values helm/app/values.yaml

# Upgrade
helm upgrade app helm/app/ \
  --namespace production \
  --values helm/app/values.yaml

# View
kubectl get deployments -n production
kubectl describe pod <pod-name> -n production
```

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for comprehensive Kubernetes deployment guide.

## CI/CD Pipeline

GitHub Actions automates:
1. **Linting**: ruff, black, mypy
2. **Testing**: pytest with 80%+ coverage requirement
3. **Docker**: Build and push to GHCR
4. **Helm**: Chart linting and validation

See [docs/CI_CD.md](docs/CI_CD.md) for detailed pipeline documentation.

### Workflow Files

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| lint.yml | Push/PR | Code linting and formatting |
| test.yml | Push/PR | Unit tests and coverage |
| docker.yml | Push/PR/Tag | Build and push Docker image |
| helm.yml | Changes to helm/ | Validate Helm chart |

## Observability

### Tracing (Jaeger)

- Automatic instrumentation for FastAPI, SQLAlchemy, Redis
- Jaeger UI: http://localhost:16686
- Configuration: `OTEL_JAEGER_AGENT_HOST`, `OTEL_JAEGER_AGENT_PORT`

### Metrics (Prometheus)

- Prometheus scrapes `/metrics` endpoint every 10s
- Key metrics: `app_requests_total`, `app_request_duration_seconds`
- UI: http://localhost:9090

### Logging

- Structured logging with JSON output (production)
- Standard logging format (development)
- Configuration: `STRUCTURED_LOGGING` environment variable

## Security

### Container Security

- Non-root user (UID 1000)
- No privilege escalation
- Read-only root filesystem (K8s)
- Dropped all capabilities

### Kubernetes Security

- Pod Security Context enforced
- Network policies (configurable)
- Secrets for sensitive data
- RBAC via ServiceAccount

## Monitoring & Alerts

### Health Checks

**Docker Compose**: Built-in health checks for all services
**Kubernetes**: Liveness and readiness probes

### Metrics

Access Prometheus on http://localhost:9090 to:
- Query metrics
- Set up alerts
- Configure recording rules

### Logs

```bash
# Docker Compose
docker-compose logs -f app

# Kubernetes
kubectl logs deployment/app -f
```

## Development Guide

### Running Locally

```bash
# Terminal 1: Start services
docker-compose up

# Terminal 2: Develop app
source venv/bin/activate
python -m uvicorn app.main:create_app --reload --factory
```

### Code Quality

```bash
# Lint
ruff check app tests
black --check app tests
mypy app

# Format (auto-fix)
black app tests
ruff check app tests --fix
```

### Testing Workflow

```bash
# Run tests continuously
pytest tests/ -v --cov=app --cov-report=html -w

# View coverage report
open htmlcov/index.html
```

## Troubleshooting

### Services Won't Start

```bash
# Check service status
docker-compose ps

# View logs
docker-compose logs <service>

# Rebuild images
docker-compose build --no-cache
```

### Health Check Failures

```bash
# Test health endpoint
curl http://localhost:8000/health

# Check service connectivity
docker-compose exec app curl http://db:5432
```

### Test Coverage Below 80%

```bash
# Generate coverage report
pytest tests/ --cov=app --cov-report=html

# View detailed report
open htmlcov/index.html
```

## Contributing

1. Create feature branch: `git checkout -b feature/name`
2. Make changes and test locally
3. Ensure tests pass and coverage is 80%+
4. Push and create pull request
5. CI/CD pipeline validates automatically

## License

[Add your license here]

## Support

For issues and questions:
- GitHub Issues: [repository issues]
- Documentation: [docs/](docs/)
- CI/CD Help: [docs/CI_CD.md](docs/CI_CD.md)
- Deployment Help: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)

## References

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Docker Documentation](https://docs.docker.com/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [Helm Documentation](https://helm.sh/docs/)
- [OpenTelemetry Python](https://opentelemetry.io/docs/instrumentation/python/)
- [GitHub Actions](https://docs.github.com/en/actions)
