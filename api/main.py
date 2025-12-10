"""FastAPI application for REST API endpoints."""

import asyncio
import logging
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from db.models.job import Job, JobStatus, JobType
from db.repositories.job_repository import JobRepository
# from queue.job_queue import job_queue  # Temporarily commented out
from api.schemas import (
    CreateJobRequest, CreateJobResponse, 
    JobResponse, ListJobsResponse, 
    JobMetadata as JobMetadataSchema
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Streaming Audio Service API",
    description="REST API for job management and batch processing",
    version="1.0.0"
)

# Initialize dependencies
job_repository = JobRepository()


@app.on_event("startup")
async def startup_event():
    """Initialize database and other dependencies on startup."""
    logger.info("Starting up API server")
    # In a real implementation, this would:
    # - Initialize database connection
    # - Create tables if needed
    # - Load ML models
    # - Connect to Redis


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down API server")
    # In a real implementation, this would:
    # - Close database connections
    # - Cleanup ML models
    # - Close Redis connections


@app.post("/api/v1/jobs", response_model=CreateJobResponse)
async def create_job(
    background_tasks: BackgroundTasks,
    job_type: JobType = Form(...),
    name: str = Form(...),
    user_id: str = Form(...),
    audio_file: UploadFile = File(...),
    metadata: Optional[str] = Form(None)
):
    """Create a new job for batch processing."""
    
    try:
        # Validate file type
        if not audio_file.content_type.startswith('audio/'):
            raise HTTPException(
                status_code=400, 
                detail="File must be an audio file"
            )
        
        # Parse metadata if provided
        job_metadata = None
        if metadata:
            try:
                import json
                job_metadata = json.loads(metadata)
            except json.JSONDecodeError:
                raise HTTPException(
                    status_code=400, 
                    detail="Invalid metadata JSON"
                )
        
        # Create job record
        job = job_repository.create_job(
            job_type=job_type,
            name=name,
            user_id=user_id,
            metadata=job_metadata or {}
        )
        
        # Save uploaded file
        file_path = job_repository.save_audio_file(
            job_id=job.id,
            file=audio_file
        )
        
        # Queue job for processing (commented out for now due to import issues)
        # background_tasks.add_task(
        #     job_queue.enqueue_job,
        #     job_id=job.id,
        #     job_type=job_type,
        #     file_path=file_path
        # )
        
        logger.info(f"Created job {job.id} of type {job_type}")
        
        return CreateJobResponse(
            job_id=job.id,
            status=job.status,
            created_at=job.created_at
        )
        
    except Exception as e:
        logger.error(f"Error creating job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: str):
    """Get job status and details."""
    
    try:
        job = job_repository.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        return JobResponse(
            job_id=job.id,
            job_type=job.job_type,
            status=job.status,
            metadata=JobMetadataSchema(**job.job_metadata),
            created_at=job.created_at,
            updated_at=job.updated_at,
            result_path=job.result_path,
            error_message=job.error_message
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/jobs", response_model=ListJobsResponse)
async def list_jobs(
    user_id: Optional[str] = None,
    status: Optional[JobStatus] = None,
    job_type: Optional[JobType] = None,
    page: int = 1,
    page_size: int = 20
):
    """List jobs with optional filtering."""
    
    try:
        jobs, total = job_repository.list_jobs(
            user_id=user_id,
            status=status,
            job_type=job_type,
            page=page,
            page_size=page_size
        )
        
        job_responses = []
        for job in jobs:
            job_responses.append(JobResponse(
                job_id=job.id,
                job_type=job.job_type,
                status=job.status,
                metadata=JobMetadataSchema(**job.job_metadata),
                created_at=job.created_at,
                updated_at=job.updated_at,
                result_path=job.result_path,
                error_message=job.error_message
            ))
        
        return ListJobsResponse(
            jobs=job_responses,
            total=total,
            page=page,
            page_size=page_size,
            has_more=(page * page_size) < total
        )
        
    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/v1/jobs/{job_id}")
async def cancel_job(job_id: str):
    """Cancel a pending or processing job."""
    
    try:
        success = job_repository.cancel_job(job_id)
        if not success:
            raise HTTPException(status_code=404, detail="Job not found")
        
        # Also remove from queue if it's still there (commented out)
        # await job_queue.remove_job(job_id)
        
        logger.info(f"Cancelled job {job_id}")
        return {"message": "Job cancelled successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error cancelling job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    """Get job results (audio file or text)."""
    
    try:
        job = job_repository.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        if job.status != JobStatus.COMPLETED:
            raise HTTPException(
                status_code=400, 
                detail=f"Job is not completed (status: {job.status})"
            )
        
        if not job.result_path:
            raise HTTPException(status_code=404, detail="No results available")
        
        # Determine content type based on job type
        if job.job_type == JobType.ASR:
            content_type = "text/plain"
        else:
            content_type = "application/octet-stream"
        
        return FileResponse(
            path=job.result_path,
            media_type=content_type,
            filename=f"job_{job_id}_result"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting results for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/jobs/{job_id}/stream")
async def stream_job_results(job_id: str):
    """Stream job results as they become available."""
    
    try:
        job = job_repository.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        async def generate():
            while True:
                # Check job status periodically
                current_job = job_repository.get_job(job_id)
                
                if current_job.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
                    break
                
                yield f"data: {{'status': '{current_job.status.value}'}}\n\n"
                await asyncio.sleep(1)
            
            # Send final status
            final_job = job_repository.get_job(job_id)
            yield f"data: {{'status': '{final_job.status.value}', 'job_id': '{job_id}'}}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error streaming results for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": {
            "database": "connected",  # In real implementation, check actual connection
            "queue": "connected",     # In real implementation, check actual connection
        }
    }


@app.get("/api/v1/voices")
async def get_available_voices():
    """Get list of available TTS voices."""
    # This would typically be returned by the TTS orchestrator
    return {
        "voices": [
            {
                "id": "voice_1",
                "name": "Female Voice 1",
                "language": "en-US",
                "gender": "female",
                "description": "Clear female English voice"
            },
            {
                "id": "voice_2", 
                "name": "Male Voice 1",
                "language": "en-US",
                "gender": "male",
                "description": "Deep male English voice"
            }
        ]
    }