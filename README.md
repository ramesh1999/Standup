# Service API Skeleton

A comprehensive streaming audio processing service with gRPC and REST APIs, featuring:

- **Streaming Services**: ASR (Automatic Speech Recognition), Translation, and TTS (Text-to-Speech)
- **gRPC Server**: Built with grpc.aio for async operations
- **REST API**: FastAPI endpoints for job management
- **Database**: PostgreSQL with Alembic migrations
- **Queue**: Redis-backed async job processing
- **Testing**: Integration tests with TestContainers

## Architecture

```
├── proto/              # Protobuf definitions
├── grpc_server/        # gRPC server implementation
├── api/               # FastAPI REST endpoints
├── db/                # Database models and migrations
├── queue/             # Redis job queue abstractions
├── orchestrators/     # Audio and ML processing logic
└── tests/             # Integration tests
```

## Quick Start

1. Start dependencies:
   ```bash
   docker-compose up -d
   ```

2. Run migrations:
   ```bash
   alembic upgrade head
   ```

3. Start services:
   ```bash
   python -m grpc_server.server
   uvicorn api.main:app --reload
   ```

## Testing

Run integration tests:
```bash
pytest tests/ -v
```