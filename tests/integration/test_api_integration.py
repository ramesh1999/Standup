"""Integration tests using TestContainers to validate API ↔ DB/Redis plumbing."""

import asyncio
import json
import tempfile
import os
from typing import AsyncGenerator, Dict, Any
from pathlib import Path

import pytest
import httpx
from testcontainers.postgres import PostgresContainer
from testcontainers.redis import RedisContainer

from db.models.job import JobType, JobStatus
from db.repositories.job_repository import JobRepository
from db.database import DatabaseConfig, init_db
from queue.job_queue import RedisJobQueue, process_job_task
from api.main import app
from orchestrators.asr_orchestrator import ASROrchestrator
from orchestrators.translation_orchestrator import TranslationOrchestrator
from orchestrators.tts_orchestrator import TTSOrchestrator


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
async def containers():
    """Start PostgreSQL and Redis containers for testing."""
    # Start PostgreSQL container
    postgres = PostgresContainer("postgres:15-alpine")
    postgres.start()
    
    # Start Redis container
    redis = RedisContainer("redis:7-alpine")
    redis.start()
    
    # Set up database
    database_url = postgres.get_connection_url()
    redis_url = redis.get_connection_url()
    
    print(f"PostgreSQL URL: {database_url}")
    print(f"Redis URL: {redis_url}")
    
    # Initialize database
    os.environ["DATABASE_URL"] = database_url
    os.environ["REDIS_URL"] = redis_url
    
    await init_db()
    
    yield {
        "postgres": postgres,
        "redis": redis,
        "database_url": database_url,
        "redis_url": redis_url
    }
    
    # Cleanup
    postgres.stop()
    redis.stop()


@pytest.fixture
async def database_config(containers):
    """Create database configuration."""
    config = DatabaseConfig(containers["database_url"])
    config.create_engine()
    return config


@pytest.fixture
async def job_repository(database_config):
    """Create job repository."""
    repo = JobRepository()
    await repo.initialize(database_config.database_url)
    return repo


@pytest.fixture
async def job_queue(containers):
    """Create job queue."""
    queue = RedisJobQueue(containers["redis_url"])
    await queue.connect()
    return queue


@pytest.fixture
async def async_client(containers) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Create async HTTP client for testing the API."""
    
    # Override the API startup to use our test containers
    async with httpx.AsyncClient(
        app=app,
        base_url="http://test",
        timeout=30.0
    ) as client:
        yield client


@pytest.fixture
async def test_audio_file():
    """Create a temporary audio file for testing."""
    # Create a small WAV file for testing
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        # This is a minimal WAV file header + some mock data
        wav_header = b'RIFF\x24\x08\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00D\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x04\x08\x00\x00' + b'\x00' * 1024
        tmp_file.write(wav_header)
        tmp_file.flush()
        
        yield tmp_file.name
    
    # Cleanup
    os.unlink(tmp_file.name)


class TestJobRepository:
    """Test job repository operations."""
    
    @pytest.mark.asyncio
    async def test_create_job(self, job_repository):
        """Test job creation."""
        job = await job_repository.create_job(
            job_type=JobType.ASR,
            name="Test ASR Job",
            user_id="test_user",
            metadata={"test": True}
        )
        
        assert job.id is not None
        assert job.job_type == JobType.ASR
        assert job.name == "Test ASR Job"
        assert job.status == JobStatus.PENDING
        assert job.metadata == {"test": True}
    
    @pytest.mark.asyncio
    async def test_get_job(self, job_repository):
        """Test job retrieval."""
        # Create a job
        created_job = await job_repository.create_job(
            job_type=JobType.TRANSLATION,
            name="Test Translation Job",
            user_id="test_user"
        )
        
        # Retrieve the job
        retrieved_job = await job_repository.get_job(created_job.id)
        
        assert retrieved_job is not None
        assert retrieved_job.id == created_job.id
        assert retrieved_job.job_type == JobType.TRANSLATION
        assert retrieved_job.name == "Test Translation Job"
    
    @pytest.mark.asyncio
    async def test_update_job_status(self, job_repository):
        """Test job status updates."""
        # Create a job
        job = await job_repository.create_job(
            job_type=JobType.TTS,
            name="Test TTS Job",
            user_id="test_user"
        )
        
        # Update status to processing
        success = await job_repository.update_job_status(
            job.id, 
            JobStatus.PROCESSING
        )
        assert success is True
        
        # Verify status
        updated_job = await job_repository.get_job(job.id)
        assert updated_job.status == JobStatus.PROCESSING
        
        # Update with result
        success = await job_repository.update_job_status(
            job.id,
            JobStatus.COMPLETED,
            result_path="/path/to/result"
        )
        assert success is True
        
        # Verify result
        final_job = await job_repository.get_job(job.id)
        assert final_job.status == JobStatus.COMPLETED
        assert final_job.result_path == "/path/to/result"
    
    @pytest.mark.asyncio
    async def test_list_jobs(self, job_repository):
        """Test job listing with pagination."""
        # Create multiple jobs
        jobs = []
        for i in range(5):
            job = await job_repository.create_job(
                job_type=JobType.ASR,
                name=f"Test Job {i}",
                user_id=f"user_{i}"
            )
            jobs.append(job)
        
        # Test listing all jobs
        listed_jobs, total = await job_repository.list_jobs()
        assert len(listed_jobs) == 5
        assert total == 5
        
        # Test pagination
        page_jobs, total = await job_repository.list_jobs(page=1, page_size=2)
        assert len(page_jobs) == 2
        assert total == 5
        
        # Test filtering by job type
        asr_jobs, total = await job_repository.list_jobs(job_type=JobType.ASR)
        assert len(asr_jobs) == 5  # All jobs are ASR type
        assert total == 5


class TestJobQueue:
    """Test Redis job queue operations."""
    
    @pytest.mark.asyncio
    async def test_enqueue_dequeue_job(self, job_queue, job_repository):
        """Test basic enqueue and dequeue operations."""
        # Create a job in the database
        job = await job_repository.create_job(
            job_type=JobType.ASR,
            name="Queue Test Job",
            user_id="test_user"
        )
        
        # Enqueue the job
        job_id = await job_queue.enqueue_job(
            job_id=job.id,
            job_type=JobType.ASR,
            file_path="/test/audio.wav",
            parameters={"test": True}
        )
        
        assert job_id == job.id
        
        # Get queue stats
        stats = await job_queue.get_queue_stats()
        assert stats["total_pending"] == 1
        
        # Dequeue the job
        task = await job_queue.dequeue_job()
        assert task is not None
        assert task.job_id == job.id
        assert task.job_type == JobType.ASR
        assert task.parameters == {"test": True}
    
    @pytest.mark.asyncio
    async def test_priority_queues(self, job_queue, job_repository):
        """Test priority queue functionality."""
        # Create jobs with different priorities
        jobs = []
        for i in range(3):
            job = await job_repository.create_job(
                job_type=JobType.ASR,
                name=f"Priority Test Job {i}",
                user_id="test_user"
            )
            jobs.append(job)
        
        # Enqueue with different priorities
        await job_queue.enqueue_job(jobs[0].id, JobType.ASR, "/test/audio.wav", priority=job_queue.queues["low"])
        await job_queue.enqueue_job(jobs[1].id, JobType.ASR, "/test/audio.wav", priority=job_queue.queues["high"])
        await job_queue.enqueue_job(jobs[2].id, JobType.ASR, "/test/audio.wav", priority=job_queue.queues["normal"])
        
        # Dequeue and verify priority order (high should come first)
        task1 = await job_queue.dequeue_job()
        task2 = await job_queue.dequeue_job()
        task3 = await job_queue.dequeue_job()
        
        assert task1 is not None
        assert task2 is not None
        assert task3 is not None
        
        # High priority should be first
        assert task1.job_id == jobs[1].id
        
        # The order of normal vs low can vary, but all should be dequeued
        remaining_ids = {task2.job_id, task3.job_id}
        assert jobs[0].id in remaining_ids
        assert jobs[2].id in remaining_ids
    
    @pytest.mark.asyncio
    async def test_remove_job(self, job_queue, job_repository):
        """Test job removal from queue."""
        # Create a job
        job = await job_repository.create_job(
            job_type=JobType.ASR,
            name="Remove Test Job",
            user_id="test_user"
        )
        
        # Enqueue the job
        await job_queue.enqueue_job(job.id, JobType.ASR, "/test/audio.wav")
        
        # Verify it's in the queue
        stats = await job_queue.get_queue_stats()
        assert stats["total_pending"] == 1
        
        # Remove the job
        removed = await job_queue.remove_job(job.id)
        assert removed is True
        
        # Verify it's removed
        stats = await job_queue.get_queue_stats()
        assert stats["total_pending"] == 0


class TestOrchestrators:
    """Test orchestrator implementations."""
    
    @pytest.mark.asyncio
    async def test_asr_orchestrator(self):
        """Test ASR orchestrator functionality."""
        orchestrator = ASROrchestrator()
        
        # Test processing audio chunk
        response = await orchestrator.process_audio_chunk(
            session_id="test_session",
            audio_data=b"test audio data",
            timestamp=1000,
            language="en-US",
            enable_vad=True,
            is_final=False
        )
        
        assert "transcript" in response
        assert "confidence" in response
        assert "is_final" in response
        assert isinstance(response["confidence"], float)
        assert isinstance(response["is_final"], bool)
    
    @pytest.mark.asyncio
    async def test_translation_orchestrator(self):
        """Test translation orchestrator functionality."""
        orchestrator = TranslationOrchestrator()
        
        # Test translation
        response = await orchestrator.translate_text(
            session_id="test_session",
            text="hello world",
            source_language="en",
            target_language="es",
            is_final=True
        )
        
        assert "translated_text" in response
        assert "confidence" in response
        assert "source_language" in response
        assert "target_language" in response
        assert response["target_language"] == "es"
    
    @pytest.mark.asyncio
    async def test_tts_orchestrator(self):
        """Test TTS orchestrator functionality."""
        orchestrator = TTSOrchestrator()
        
        # Test speech synthesis
        response = await orchestrator.synthesize_speech(
            session_id="test_session",
            text="Hello world",
            voice_id="voice_1",
            language="en-US",
            speed=1.0,
            pitch=1.0
        )
        
        assert "audio_data" in response
        assert "voice_id" in response
        assert "duration_ms" in response
        assert isinstance(response["audio_data"], bytes)
        assert len(response["audio_data"]) > 0


class TestAPIEndpoints:
    """Test REST API endpoints."""
    
    @pytest.mark.asyncio
    async def test_health_check(self, async_client):
        """Test health check endpoint."""
        response = await async_client.get("/api/v1/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "services" in data
    
    @pytest.mark.asyncio
    async def test_get_voices(self, async_client):
        """Test get available voices endpoint."""
        response = await async_client.get("/api/v1/voices")
        assert response.status_code == 200
        
        data = response.json()
        assert "voices" in data
        assert len(data["voices"]) > 0
        assert "id" in data["voices"][0]
        assert "name" in data["voices"][0]
    
    @pytest.mark.asyncio
    async def test_create_job_endpoint(self, async_client, test_audio_file):
        """Test job creation endpoint."""
        with open(test_audio_file, "rb") as f:
            files = {"audio_file": ("test.wav", f, "audio/wav")}
            data = {
                "job_type": "ASR",
                "name": "API Test Job",
                "user_id": "api_test_user"
            }
            
            response = await async_client.post(
                "/api/v1/jobs",
                files=files,
                data=data
            )
        
        assert response.status_code == 200
        
        result = response.json()
        assert "job_id" in result
        assert "status" in result
        assert "created_at" in result
        assert result["status"] == "PENDING"
    
    @pytest.mark.asyncio
    async def test_get_job_endpoint(self, async_client, job_repository):
        """Test get job endpoint."""
        # Create a job
        job = await job_repository.create_job(
            job_type=JobType.TRANSLATION,
            name="Get Job Test",
            user_id="test_user"
        )
        
        # Get the job via API
        response = await async_client.get(f"/api/v1/jobs/{job.id}")
        assert response.status_code == 200
        
        data = response.json()
        assert data["job_id"] == job.id
        assert data["job_type"] == "TRANSLATION"
        assert data["status"] == "PENDING"
        assert data["metadata"]["user_id"] == "test_user"
    
    @pytest.mark.asyncio
    async def test_list_jobs_endpoint(self, async_client, job_repository):
        """Test list jobs endpoint."""
        # Create multiple jobs
        jobs = []
        for i in range(3):
            job = await job_repository.create_job(
                job_type=JobType.ASR,
                name=f"List Test Job {i}",
                user_id="test_user"
            )
            jobs.append(job)
        
        # List jobs via API
        response = await async_client.get("/api/v1/jobs")
        assert response.status_code == 200
        
        data = response.json()
        assert "jobs" in data
        assert "total" in data
        assert "page" in data
        assert "page_size" in data
        assert "has_more" in data
        
        assert len(data["jobs"]) == 3
        assert data["total"] == 3
        assert data["page"] == 1
        assert data["page_size"] == 20
    
    @pytest.mark.asyncio
    async def test_cancel_job_endpoint(self, async_client, job_repository):
        """Test cancel job endpoint."""
        # Create a job
        job = await job_repository.create_job(
            job_type=JobType.TTS,
            name="Cancel Test Job",
            user_id="test_user"
        )
        
        # Cancel the job via API
        response = await async_client.delete(f"/api/v1/jobs/{job.id}")
        assert response.status_code == 200
        
        # Verify job is cancelled
        cancelled_job = await job_repository.get_job(job.id)
        assert cancelled_job.status == JobStatus.CANCELLED


class TestIntegrationWorkflow:
    """Test complete integration workflow."""
    
    @pytest.mark.asyncio
    async def test_full_job_lifecycle(self, containers, job_repository, job_queue):
        """Test complete job lifecycle from creation to completion."""
        
        # Start worker in background
        worker_task = asyncio.create_task(
            job_queue.start_worker("test_worker", process_job_task)
        )
        
        try:
            # Create job
            job = await job_repository.create_job(
                job_type=JobType.ASR,
                name="Integration Test Job",
                user_id="integration_test"
            )
            
            # Enqueue job
            await job_queue.enqueue_job(
                job.id, 
                JobType.ASR, 
                "/test/audio.wav",
                parameters={"test": True}
            )
            
            # Wait for processing
            await asyncio.sleep(3)
            
            # Check job status
            updated_job = await job_repository.get_job(job.id)
            assert updated_job.status == JobStatus.COMPLETED
            assert updated_job.result_path is not None
            
        finally:
            # Cleanup
            await job_queue.stop_workers()
    
    @pytest.mark.asyncio
    async def test_api_to_database_integration(self, async_client, job_repository):
        """Test API to database integration."""
        
        # Create job directly in database
        job = await job_repository.create_job(
            job_type=JobType.ASR,
            name="API-DB Integration Test",
            user_id="integration_user",
            metadata={"source": "api_test"}
        )
        
        # Retrieve via API
        response = await async_client.get(f"/api/v1/jobs/{job.id}")
        assert response.status_code == 200
        
        data = response.json()
        assert data["job_id"] == job.id
        assert data["metadata"]["source"] == "api_test"
        
        # Update status via repository
        await job_repository.update_job_status(
            job.id,
            JobStatus.PROCESSING
        )
        
        # Verify via API
        response = await async_client.get(f"/api/v1/jobs/{job.id}")
        data = response.json()
        assert data["status"] == "PROCESSING"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])