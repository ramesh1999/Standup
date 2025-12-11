# Deployment Guide

This guide covers deploying the application using Docker, Docker Compose, and Kubernetes with Helm.

## Table of Contents

- [Local Development with Docker Compose](#local-development-with-docker-compose)
- [Kubernetes Deployment with Helm](#kubernetes-deployment-with-helm)
- [Environment Configuration](#environment-configuration)
- [Health Checks and Monitoring](#health-checks-and-monitoring)

## Local Development with Docker Compose

### Prerequisites

- Docker >= 20.10
- Docker Compose >= 1.29
- Git

### Quick Start

1. Clone the repository:
```bash
git clone <repository-url>
cd <repository>
```

2. Create environment file:
```bash
cat > .env << EOF
DB_USER=user
DB_PASSWORD=password
DB_NAME=app
RABBITMQ_USER=guest
RABBITMQ_PASSWORD=guest
LOG_LEVEL=INFO
EOF
```

3. Start all services:
```bash
docker-compose up -d
```

4. Verify services are running:
```bash
docker-compose ps
```

### Accessing Services

- **Application**: http://localhost:8000
- **API Metrics**: http://localhost:8001/metrics
- **Prometheus**: http://localhost:9090
- **Jaeger Tracing**: http://localhost:16686
- **RabbitMQ Admin**: http://localhost:15672 (guest/guest)
- **PostgreSQL**: localhost:5432
- **Redis**: localhost:6379

### Useful Docker Compose Commands

```bash
# View logs
docker-compose logs -f app

# Restart a service
docker-compose restart app

# Stop all services
docker-compose down

# Remove all data volumes
docker-compose down -v

# Rebuild image
docker-compose build --no-cache app

# Run one-off command
docker-compose exec app python -m pytest
```

### Health Checks

Docker Compose automatically checks service health:

- **Application**: HTTP GET to /health endpoint
- **PostgreSQL**: `pg_isready` command
- **Redis**: `redis-cli ping` command
- **RabbitMQ**: `rabbitmq-diagnostics ping` command

## Kubernetes Deployment with Helm

### Prerequisites

- Kubernetes cluster (1.24+)
- `kubectl` configured to access your cluster
- Helm >= 3.0
- Docker image pushed to a registry

### Install Helm Chart

1. Add/Update Helm repository (if using remote):
```bash
helm repo add myrepo https://example.com/charts
helm repo update
```

2. Install the chart:
```bash
helm install app helm/app/ \
  --namespace default \
  --values helm/app/values.yaml
```

3. Verify installation:
```bash
kubectl get deployments
kubectl get pods
kubectl get svc
```

### Upgrade Helm Chart

```bash
helm upgrade app helm/app/ \
  --namespace default \
  --values helm/app/values.yaml
```

### Rollback Deployment

```bash
helm history app
helm rollback app <revision>
```

### Uninstall Helm Chart

```bash
helm uninstall app --namespace default
```

### Custom Values

Create a custom values file for your environment:

```yaml
# custom-values.yaml
replicaCount: 3

image:
  repository: myregistry.azurecr.io/app
  tag: v1.0.0

resources:
  limits:
    cpu: 1000m
    memory: 1024Mi
  requests:
    cpu: 500m
    memory: 512Mi

autoscaling:
  enabled: true
  minReplicas: 3
  maxReplicas: 20
  targetCPUUtilizationPercentage: 70
  targetMemoryUtilizationPercentage: 80

env:
  - name: LOG_LEVEL
    value: "DEBUG"
  - name: OTEL_ENABLED
    value: "true"

ingress:
  enabled: true
  className: nginx
  hosts:
    - host: app.example.com
      paths:
        - path: /
          pathType: Prefix
```

Deploy with custom values:
```bash
helm install app helm/app/ -f custom-values.yaml
```

## Environment Configuration

### Application Configuration

Configuration is managed through environment variables:

```bash
# Core
APP_NAME=app
DEBUG=false
LOG_LEVEL=INFO

# Database
DATABASE_URL=postgresql://user:password@db:5432/app
DATABASE_ECHO=false

# Cache
REDIS_URL=redis://redis:6379/0

# OpenTelemetry
OTEL_ENABLED=true
OTEL_JAEGER_AGENT_HOST=jaeger
OTEL_JAEGER_AGENT_PORT=6831
OTEL_SERVICE_NAME=app

# Logging
STRUCTURED_LOGGING=true

# Prometheus
PROMETHEUS_ENABLED=true
METRICS_PORT=8001
```

### Secrets Management

#### Docker Compose

Secrets are loaded from `.env` file:
```bash
# .env
DB_PASSWORD=secure_password
RABBITMQ_PASSWORD=secure_password
```

#### Kubernetes

Secrets are managed via Kubernetes Secret objects:

```bash
# Create secret
kubectl create secret generic app-secrets \
  --from-literal=DATABASE_URL=postgresql://user:password@postgres:5432/app \
  --from-literal=REDIS_URL=redis://redis:6379/0

# Update secret
kubectl patch secret app-secrets -p '{"data":{"DATABASE_URL":"..."}}'

# View secret
kubectl get secret app-secrets -o yaml
```

## Health Checks and Monitoring

### Health Endpoints

The application provides three health-related endpoints:

- **GET /health**: General health status
- **GET /readiness**: Readiness for traffic (used by load balancers)
- **GET /liveness**: Process liveness (used by orchestrators)

Example response:
```json
{
  "status": "healthy",
  "service": "app",
  "version": "0.1.0"
}
```

### Kubernetes Probes

The Helm chart configures probes automatically:

```yaml
livenessProbe:
  httpGet:
    path: /liveness
    port: 8000
  initialDelaySeconds: 30
  periodSeconds: 10
  timeoutSeconds: 5
  failureThreshold: 3

readinessProbe:
  httpGet:
    path: /readiness
    port: 8000
  initialDelaySeconds: 10
  periodSeconds: 5
  timeoutSeconds: 3
  failureThreshold: 3
```

### Monitoring

#### Prometheus Metrics

Metrics are exposed at `/metrics` endpoint:

```bash
curl http://localhost:8001/metrics
```

Key metrics:
- `app_requests_total`: Total HTTP requests by method, endpoint, status
- `app_request_duration_seconds`: Request duration histogram

#### Jaeger Tracing

Access the Jaeger UI at http://localhost:16686 to view distributed traces.

#### Prometheus UI

Access Prometheus at http://localhost:9090 to query metrics and set up alerts.

## Scaling

### Auto-Scaling with HPA

The Helm chart includes HorizontalPodAutoscaler configuration:

```yaml
autoscaling:
  enabled: true
  minReplicas: 2
  maxReplicas: 10
  targetCPUUtilizationPercentage: 70
  targetMemoryUtilizationPercentage: 80
```

Monitor HPA:
```bash
kubectl get hpa
kubectl describe hpa app
```

### Resource Limits

Configure resource requests and limits:

```yaml
resources:
  requests:
    cpu: 250m
    memory: 256Mi
  limits:
    cpu: 500m
    memory: 512Mi
```

## Security

### Security Context

Pods run as non-root user (1000):

```yaml
securityContext:
  runAsNonRoot: true
  runAsUser: 1000
  fsGroup: 1000
  allowPrivilegeEscalation: false
  capabilities:
    drop:
      - ALL
```

### Pod Security Policy

Ensure your cluster has pod security policies enforced.

### Network Policies

Implement network policies to restrict traffic between pods:

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: app-network-policy
spec:
  podSelector:
    matchLabels:
      app.kubernetes.io/name: app
  policyTypes:
    - Ingress
    - Egress
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              name: default
      ports:
        - protocol: TCP
          port: 8000
  egress:
    - to:
        - namespaceSelector: {}
      ports:
        - protocol: TCP
          port: 443
```

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker-compose logs app
# or
kubectl logs deployment/app

# Check health
curl http://localhost:8000/health
```

### Pod not ready

```bash
# Check readiness probe
kubectl describe pod <pod-name>

# Check service connectivity
kubectl exec -it <pod-name> -- curl http://localhost:8000/readiness
```

### Database Connection Issues

```bash
# Check environment variables
kubectl exec -it <pod-name> -- env | grep DATABASE

# Test connection from pod
kubectl exec -it <pod-name> -- python -c "
from sqlalchemy import create_engine
engine = create_engine(os.environ['DATABASE_URL'])
engine.connect()
print('OK')
"
```

### Metrics not appearing

```bash
# Check if metrics endpoint is accessible
curl http://localhost:8001/metrics

# Check Prometheus targets
# Visit http://localhost:9090/targets
```

## Best Practices

1. **Use tags for images**: Avoid 'latest' tag in production
2. **Set resource limits**: Prevent resource exhaustion
3. **Enable autoscaling**: Handle traffic spikes automatically
4. **Monitor probes**: Ensure health checks are properly configured
5. **Use secrets for sensitive data**: Never hardcode passwords
6. **Implement network policies**: Restrict pod-to-pod traffic
7. **Regular backups**: Backup PostgreSQL data
8. **Log aggregation**: Collect and centralize logs
