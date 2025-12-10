"""Asynchronous database repositories for job management."""

import logging
from typing import List, Optional, Tuple, Dict, Any
from datetime import datetime
import os
import uuid
import json
from pathlib import Path

from sqlalchemy import create_engine, select, update, delete, func, and_, or_
from sqlalchemy.orm import sessionmaker
from db.simple_models import Job, JobStatus, JobType, Session as SessionModel, Speaker, AudioFile, JobProcessingLog, SessionLocal

logger = logging.getLogger(__name__)


class JobRepository:
    """Repository for job-related database operations."""
    
    def __init__(self):
        pass
        
    def create_job(
        self, 
        job_type: JobType, 
        name: str, 
        user_id: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> Job:
        """Create a new job."""
        db = SessionLocal()
        try:
            job = Job(
                job_type=job_type,
                name=name,
                status=JobStatus.PENDING,
                job_metadata=metadata or {},
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            logger.info(f"Created job {job.id} of type {job_type}")
            return job
        finally:
            db.close()
    
    def get_job(self, job_id: str) -> Optional[Job]:
        """Get a job by ID."""
        db = SessionLocal()
        try:
            result = db.execute(select(Job).where(Job.id == job_id))
            return result.scalar_one_or_none()
        finally:
            db.close()
    
    def list_jobs(
        self,
        user_id: Optional[str] = None,
        status: Optional[JobStatus] = None,
        job_type: Optional[JobType] = None,
        page: int = 1,
        page_size: int = 20
    ) -> Tuple[List[Job], int]:
        """List jobs with optional filtering."""
        db = SessionLocal()
        try:
            # Build base query
            query = select(Job)
            
            # Apply filters
            if user_id:
                query = query.where(Job.job_metadata.contains({"user_id": user_id}))
            if status:
                query = query.where(Job.status == status)
            if job_type:
                query = query.where(Job.job_type == job_type)
            
            # Get total count
            count_query = select(func.count()).select_from(query.subquery())
            result = db.execute(count_query)
            total = result.scalar()
            
            # Apply pagination
            offset = (page - 1) * page_size
            query = query.order_by(Job.created_at.desc()).offset(offset).limit(page_size)
            
            # Execute query
            result = db.execute(query)
            jobs = result.scalars().all()
            
            return list(jobs), total
        finally:
            db.close()
    
    def update_job_status(
        self, 
        job_id: str, 
        status: JobStatus, 
        result_path: Optional[str] = None,
        error_message: Optional[str] = None
    ) -> bool:
        """Update job status and optionally set result or error."""
        db = SessionLocal()
        try:
            update_data = {
                "status": status,
                "updated_at": datetime.now()
            }
            
            if result_path is not None:
                update_data["result_path"] = result_path
            if error_message is not None:
                update_data["error_message"] = error_message
            
            result = db.execute(
                update(Job).where(Job.id == job_id).values(**update_data)
            )
            db.commit()
            
            updated = result.rowcount > 0
            if updated:
                logger.info(f"Updated job {job_id} status to {status}")
            return updated
        finally:
            db.close()
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a job."""
        return self.update_job_status(job_id, JobStatus.CANCELLED)
    
    def save_audio_file(self, job_id: str, file) -> str:
        """Save uploaded audio file and return file path."""
        # Create uploads directory if it doesn't exist
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        file_extension = Path(file.filename).suffix
        filename = f"{file_id}{file_extension}"
        file_path = uploads_dir / filename
        
        # Save file
        content = file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        
        # Save file metadata to database
        db = SessionLocal()
        try:
            audio_file = AudioFile(
                job_id=job_id,
                file_path=str(file_path),
                file_format=file_extension.lstrip('.'),
                file_size=len(content)
            )
            db.add(audio_file)
            db.commit()
        finally:
            db.close()
        
        logger.info(f"Saved audio file for job {job_id}: {file_path}")
        return str(file_path)
    
    def delete_job(self, job_id: str) -> bool:
        """Delete a job and all associated data."""
        db = SessionLocal()
        try:
            result = db.execute(delete(Job).where(Job.id == job_id))
            db.commit()
            return result.rowcount > 0
        finally:
            db.close()
    
    def add_processing_log(
        self, 
        job_id: str, 
        level: str, 
        message: str, 
        details: Optional[Dict[str, Any]] = None
    ):
        """Add a processing log entry."""
        db = SessionLocal()
        try:
            log_entry = JobProcessingLog(
                job_id=job_id,
                level=level,
                message=message,
                details=details or {}
            )
            db.add(log_entry)
            db.commit()
        finally:
            db.close()
    
    def get_processing_logs(self, job_id: str) -> List[JobProcessingLog]:
        """Get all processing logs for a job."""
        db = SessionLocal()
        try:
            result = db.execute(
                select(JobProcessingLog)
                .where(JobProcessingLog.job_id == job_id)
                .order_by(JobProcessingLog.timestamp.desc())
            )
            return list(result.scalars().all())
        finally:
            db.close()


class SessionRepository:
    """Repository for session-related database operations."""
    
    def __init__(self, job_repository: JobRepository):
        self.job_repo = job_repository
    
    async def create_session(
        self,
        session_id: str,
        job_id: str,
        participant_id: Optional[str] = None
    ) -> SessionModel:
        """Create a new streaming session."""
        async with self.job_repo.get_session() as session:
            # Verify job exists
            job = await session.get(Job, job_id)
            if not job:
                raise ValueError(f"Job {job_id} not found")
            
            db_session = SessionModel(
                session_id=session_id,
                job_id=job_id,
                participant_id=participant_id,
                status="active"
            )
            session.add(db_session)
            await session.commit()
            await session.refresh(db_session)
            
            logger.info(f"Created session {session_id} for job {job_id}")
            return db_session
    
    async def get_session(self, session_id: str) -> Optional[SessionModel]:
        """Get a session by external session ID."""
        async with self.job_repo.get_session() as session:
            result = await session.execute(
                select(SessionModel).where(SessionModel.session_id == session_id)
            )
            return result.scalar_one_or_none()
    
    async def end_session(self, session_id: str) -> bool:
        """End a streaming session."""
        async with self.job_repo.get_session() as session:
            result = await session.execute(
                update(SessionModel)
                .where(SessionModel.session_id == session_id)
                .values(status="ended", ended_at=datetime.now())
            )
            await session.commit()
            return result.rowcount > 0
    
    async def list_sessions(self, job_id: str) -> List[SessionModel]:
        """List all sessions for a job."""
        async with self.job_repo.get_session() as session:
            result = await session.execute(
                select(SessionModel).where(SessionModel.job_id == job_id)
            )
            return list(result.scalars().all())


class SpeakerRepository:
    """Repository for speaker-related database operations."""
    
    def __init__(self, job_repository: JobRepository):
        self.job_repo = job_repository
    
    async def create_speaker(
        self,
        session_id: str,
        speaker_id: str,
        speaker_type: str = "UNKNOWN",
        name: Optional[str] = None,
        language: Optional[str] = None
    ) -> Speaker:
        """Create a new speaker record."""
        async with self.job_repo.get_session() as session:
            # Get the session to ensure it exists
            result = await session.execute(
                select(SessionModel).where(SessionModel.session_id == session_id)
            )
            session_obj = result.scalar_one_or_none()
            if not session_obj:
                raise ValueError(f"Session {session_id} not found")
            
            speaker = Speaker(
                speaker_id=speaker_id,
                session_id=session_obj.id,
                speaker_type=speaker_type,
                name=name,
                language=language
            )
            session.add(speaker)
            await session.commit()
            await session.refresh(speaker)
            
            return speaker
    
    async def get_speakers(self, session_id: str) -> List[Speaker]:
        """Get all speakers for a session."""
        async with self.job_repo.get_session() as session:
            result = await session.execute(
                select(Speaker).where(Speaker.session_id == session_id)
            )
            return list(result.scalars().all())
    
    async def update_speaker(
        self,
        speaker_id: str,
        name: Optional[str] = None,
        language: Optional[str] = None,
        attributes: Optional[Dict[str, str]] = None
    ) -> bool:
        """Update speaker information."""
        async with self.job_repo.get_session() as session:
            update_data = {}
            if name is not None:
                update_data["name"] = name
            if language is not None:
                update_data["language"] = language
            if attributes is not None:
                update_data["attributes"] = attributes
            
            if not update_data:
                return False
            
            result = await session.execute(
                update(Speaker).where(Speaker.speaker_id == speaker_id).values(**update_data)
            )
            await session.commit()
            return result.rowcount > 0