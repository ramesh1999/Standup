# API & Infrastructure Plan

## 1. Overview
This document describes the end-to-end API and infrastructure layout for the conversational media platform. It covers external interfaces (REST and gRPC), payload schemas, streaming requirements, asynchronous messaging, database design, caching, deployment topology, service discovery, observability, and resilience/operational practices.

---

## 2. Interface Design
### 2.1 Service Surface Map
| Service | Protocols | Responsibilities | Deployment Scope |
| --- | --- | --- | --- |
| API Gateway | REST, gRPC, HTTP/2 | Request validation, authN/Z, routing, rate limiting | Public edge |
| Session Orchestrator | REST, gRPC | Job/session lifecycle, scheduling, retries | Internal control plane |
| Realtime Streamer | gRPC streaming, WebSockets/SSE | Bi-directional audio/text streaming | Internal + edge pods |
| Asset Manager | REST | Asset ingestion, storage, signed URLs | Internal data plane |
| Speaker Profile Service | REST, gRPC | CRUD for speaker metadata | Internal |
| Analytics Worker | gRPC, MQ | Post-processing, metrics aggregation | Batch/worker pool |
| Notification Relay | MQ, REST callbacks | Fan-out events to webhooks/email/SMS | Internal async layer |

### 2.2 REST Endpoints
| Endpoint | Method | Description | Auth | Notes |
| --- | --- | --- | --- | --- |
| `/v1/jobs` | POST | Create a transcription/synthesis job | OAuth2 service token | Returns job ID; async processing |
| `/v1/jobs/{jobId}` | GET | Fetch job status and metadata | OAuth2 | Polling fallback when MQ unavailable |
| `/v1/sessions` | POST | Spin up an interactive session tied to a job | OAuth2 + mTLS | Returns session + streaming tokens |
| `/v1/sessions/{sessionId}` | PATCH | Update session (pause/resume, parameters) | OAuth2 | Idempotent updates |
| `/v1/sessions/{sessionId}/stream` | GET (SSE/WebSocket) | Stream transcript/events | Signed session token | Uses HTTP upgrade or SSE |
| `/v1/speaker-profiles` | POST | Create/update speaker profile | OAuth2 | Upsert semantics |
| `/v1/speaker-profiles/{id}` | GET | Retrieve profile | OAuth2 | Cached response |
| `/v1/assets/{assetId}` | GET | Fetch asset metadata + signed download URL | OAuth2 + signed URL | Integrates with CDN |
| `/v1/notifications/webhooks` | POST | Register webhook target | OAuth2 | Validates callback reachability |

### 2.3 gRPC Services & Methods
| Service | Method | Request | Response | Streaming |
| --- | --- | --- | --- | --- |
| `SessionControl` | `CreateSession` | `CreateSessionRequest` | `Session` | Unary |
|  | `UpdateSession` | `UpdateSessionRequest` | `Session` | Unary |
|  | `EndSession` | `SessionEndRequest` | `Session` | Unary |
| `RealtimeStream` | `StreamAudio` | `AudioFrame` | `StreamResponse` | Bi-directional |
|  | `StreamText` | `TextPacket` | `StreamResponse` | Server streaming |
| `JobService` | `CreateJob` | `JobRequest` | `Job` | Unary |
|  | `WatchJob` | `JobWatchRequest` | `JobStatusUpdate` | Server streaming |
| `ProfileService` | `UpsertProfile` | `SpeakerProfile` | `ProfileAck` | Unary |
|  | `GetProfile` | `ProfileQuery` | `SpeakerProfile` | Unary |

### 2.4 Payload Schemas
```json
// Job
{
  "id": "job_123",
  "type": "TRANSCRIPTION | SYNTHESIS",
  "priority": "LOW | NORMAL | HIGH",
  "status": "QUEUED | RUNNING | SUCCEEDED | FAILED",
  "sessionId": "sess_456",
  "input": {
    "sourceUri": "s3://bucket/audio.wav",
    "languageHint": "en-US",
    "speakerProfileId": "sp_789"
  },
  "output": {
    "assetIds": ["asset_01"],
    "transcript": "optional inline snippet"
  },
  "createdAt": "ISO8601",
  "updatedAt": "ISO8601"
}
```

```json
// Session
{
  "id": "sess_456",
  "jobId": "job_123",
  "state": "CREATED | ACTIVE | PAUSED | ENDED",
  "capabilities": ["AUDIO_IN", "TEXT_OUT"],
  "streaming": {
    "token": "jwt",
    "expiresAt": "ISO8601",
    "ingress": "wss://stream.example.com/v1/sessions/sess_456"
  },
  "metadata": { "channel": "support", "locale": "en-US" }
}
```

```json
// Speaker Profile
{
  "id": "sp_789",
  "displayName": "Alex Doe",
  "preferredVoices": ["voice_en_us_1"],
  "languagePreferences": ["en-US", "fr-FR"],
  "acousticTraits": { "pitch": 1.05, "pace": 0.9 },
  "complianceFlags": ["gdpr"],
  "updatedAt": "ISO8601"
}
```

```json
// Asset
{
  "id": "asset_01",
  "sessionId": "sess_456",
  "type": "TRANSCRIPT | AUDIO | VIDEO",
  "state": "PROCESSING | READY | EXPIRED",
  "uri": "https://cdn.example.com/assets/asset_01",
  "checksum": "sha256",
  "ttlSeconds": 604800
}
```

### 2.5 Streaming APIs
- **Realtime gRPC (`RealtimeStream.StreamAudio`)**: Bidirectional streaming over HTTP/2; clients chunk audio frames (PCM/Opus) and receive transcripts/timestamps in near-real time.
- **Server-Sent Events / WebSocket (`/v1/sessions/{sessionId}/stream`)**: Gateway downgrades traffic to SSE for browser compatibility; backend uses the same internal gRPC stream.
- **Job Watch (`JobService.WatchJob`)**: Server-streaming gRPC method pushing state transitions; falls back to MQ + REST polling when unavailable.

---

## 3. Message Queue Topology
- **Broker**: Managed Kafka cluster (3 AZs) for durability, with RabbitMQ for low-latency fan-out notifications.
- **Patterns**: Outbox -> Kafka (exactly-once), consumer groups per microservice, DLQs per topic, retries handled via exponential backoff.

| Topic / Queue | Publisher | Consumers | Payload | Notes |
| --- | --- | --- | --- | --- |
| `jobs.created` (Kafka) | API Gateway | Session Orchestrator, Analytics Worker | `Job` | Partitioned by `jobId` for ordering |
| `jobs.status` (Kafka) | Session Orchestrator | Notification Relay, API cache warmer | `JobStatusUpdate` | Compacted topic for latest state |
| `sessions.events` (Kafka) | Realtime Streamer | Analytics Worker | `SessionEvent` | High-volume firehose |
| `notifications.dispatch` (RabbitMQ) | Notification Relay | Webhook Workers | `NotificationEnvelope` | Requires ack + retry queue |
| `assets.ready` (Kafka) | Asset Manager | Notification Relay, CDN warmer | `Asset` | TTL metadata used for cache invalidation |

#### MQ Diagram
```mermaid
graph LR
  APIGW((API Gateway)) -- jobs.created --> Kafka[(Kafka Cluster)]
  Kafka -- jobs.status --> Orchestrator
  Orchestrator -- jobs.status --> Kafka
  Kafka -- sessions.events --> Analytics
  Kafka -- assets.ready --> AssetMgr
  AssetMgr -- notifications --> RabbitMQ[(RabbitMQ)]
  RabbitMQ -- webhooks --> WebhookWorkers
```

---

## 4. Database Schemas
- **Primary store**: PostgreSQL 15 with logical replication to read replicas.
- **Hot path**: Sessions stored in CockroachDB/Spanner-like distributed store for low-latency writes (optional future state).

| Table | Columns | Notes |
| --- | --- | --- |
| `jobs` | `id (UUID PK)`, `type`, `status`, `priority`, `session_id FK`, `input JSONB`, `output JSONB`, `error_code`, `created_at`, `updated_at` | Index on `(status, priority)` for scheduling |
| `sessions` | `id (UUID PK)`, `job_id FK`, `speaker_profile_id FK`, `state`, `capabilities JSONB`, `metadata JSONB`, `started_at`, `ended_at` | Partition by `started_at` month |
| `speaker_profiles` | `id (UUID PK)`, `display_name`, `language_preferences TEXT[]`, `preferred_voices TEXT[]`, `acoustic_traits JSONB`, `compliance_flags TEXT[]`, `updated_at` | Soft-delete flag for compliance |
| `assets` | `id (UUID PK)`, `session_id FK`, `type`, `uri`, `checksum`, `state`, `ttl_seconds`, `expires_at` | TTL-managed via background job |

#### ER Diagram
```mermaid
erDiagram
    JOBS ||--o{ SESSIONS : "spawns"
    SESSIONS ||--o{ ASSETS : "produces"
    SPEAKER_PROFILES ||--o{ SESSIONS : "assigned"
    JOBS {
        UUID id PK
        TEXT type
        TEXT status
        INT priority
        UUID session_id FK
        JSONB input
        JSONB output
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }
    SESSIONS {
        UUID id PK
        UUID job_id FK
        UUID speaker_profile_id FK
        TEXT state
        JSONB capabilities
        JSONB metadata
        TIMESTAMP started_at
        TIMESTAMP ended_at
    }
    ASSETS {
        UUID id PK
        UUID session_id FK
        TEXT type
        TEXT uri
        TEXT checksum
        TEXT state
        INT ttl_seconds
        TIMESTAMP expires_at
    }
    SPEAKER_PROFILES {
        UUID id PK
        TEXT display_name
        TEXT[] language_preferences
        TEXT[] preferred_voices
        JSONB acoustic_traits
        TEXT[] compliance_flags
        TIMESTAMP updated_at
    }
```

---

## 5. Caching Strategy
- **Edge caching**: CDN (CloudFront/Fastly) fronting `/v1/assets/{assetId}` with signed URLs. Cache invalidation triggered by `assets.ready` events.
- **API response cache**: Redis Cluster (3 shards) for `GET /jobs/{jobId}` and profile reads; TTL 30s, soft-expire at 25s with async refresh.
- **Session state cache**: Redis Streams storing in-flight session metadata for the Realtime Streamer; persisted to Postgres on session end.
- **Client-side hints**: ETags + `Cache-Control` for job/session GETs. SSE/WebSocket channels emit cache-busting hints to thin clients.

---

## 6. Deployment Architecture
- **Platform**: Kubernetes (EKS/GKE) with managed node groups; workloads containerized via distroless images.
- **Orchestration**: Helm charts per microservice, Kustomize overlays for environments; rollout via progressive delivery (Argo Rollouts + canaries).
- **Service discovery**: Kubernetes DNS + Istio service mesh. Mesh handles mTLS, retries, circuit breaking, observability headers.
- **Load balancing**: Cloud LB (ALB/NLB) -> Istio Ingress Gateway -> mesh services. Realtime streaming pods use dedicated autoscaling due to CPU/DSP requirements.
- **Autoscaling**: HPA on CPU/RPS, KEDA for Kafka queue depth, and Cluster Autoscaler for node pools.
- **Stateful components**: Postgres via managed service (Aurora), Kafka via MSK/Confluent Cloud, Redis via Elasticache/Memorystore.

#### Infrastructure Diagram
```mermaid
flowchart TD
  Users --> CDN --> EdgeLB --> IstioGateway
  IstioGateway --> APIGatewayPods
  APIGatewayPods --> SessionOrchestrator
  APIGatewayPods --> RealtimeStreamer
  APIGatewayPods --> AssetManager
  SessionOrchestrator --> Kafka[(Kafka)]
  RealtimeStreamer --> Kafka
  AssetManager --> ObjectStore[(Object Storage)]
  SessionOrchestrator --> Postgres[(Postgres Cluster)]
  SpeakerProfileService --> Postgres
  AssetManager --> Redis[(Redis Cache)]
  NotificationRelay --> RabbitMQ[(RabbitMQ)]
  ObservabilityStack[/Prometheus + Tempo + Loki/]
  IstioGateway --> ObservabilityStack
```

---

## 7. Observability & CI / Testing
- **Tracing & Metrics**: OpenTelemetry SDK emitting to Tempo/Jaeger; Prometheus scraping mesh metrics; Grafana dashboards per service.
- **Logging**: JSON logs shipped via Fluent Bit -> Loki/Elastic; correlation IDs propagated via headers.
- **Alerting**: Multi-channel (PagerDuty, Slack) with SLO burn-rate alerts for latency, error rate, and stream continuity.
- **CI Pipeline**: GitHub Actions (or equivalent) stages — lint/format, unit tests, protobuf/interface checks, contract tests (gRPC + REST), container build & scan, integration tests on ephemeral namespaces, load tests nightly.
- **Testing Strategy**:
  - *Unit*: Service-level logic, protobuf validation.
  - *Contract*: gRPC/REST schema compatibility enforced via Buf/Prism mocks.
  - *Integration*: Spin up core services + test data via Kind-in-CI.
  - *Performance*: Locust/gRPCurl-based tests focusing on streaming latency & MQ throughput.

---

## 8. Resilience, Failover, and Degradation
- **Multi-AZ Deployment**: Control-plane and data-plane pods spread across at least 3 AZs; managed services configured for cross-AZ replication.
- **Failover**: Global accelerator directs traffic to secondary region; async replication ensures RPO < 5 min. Kafka mirrors via Cluster Linking.
- **Retries & Backoff**: Istio policies for automatic retries (gRPC: max 3, jittered backoff). Application-level retries for idempotent POSTs using request IDs.
- **Graceful Degradation**:
  - When Realtime Streamer unavailable, API instructs clients to upload audio for batch processing.
  - Cache serves last-known job status if DB unreachable, with warning metadata.
  - Notification Relay queues events when webhook targets fail; fallback emails for critical alerts.
- **Circuit Breaking & Rate Limiting**: Envoy-level CB prevents cascading failures; token bucket limits per tenant with dynamic adjustments.
- **Chaos & DR Testing**: Quarterly game days injecting broker outages, node loss, and API spikes to validate runbooks.

---

## 9. Summary of Key Decisions
1. **Protocols**: Dual REST/gRPC surface, with HTTP/2 streaming for low latency.
2. **Data Backbone**: Postgres for relational data, Kafka + Redis for high-throughput async flows, CDN for assets.
3. **Orchestration**: Kubernetes + Istio for service discovery, security, and traffic shaping.
4. **Resilience**: Multi-region replication, automated retries, DLQs, and graceful fallback paths.
5. **CI/CD**: Shift-left contract testing & automated canary deployments ensure safe iterations.
