"""Pydantic schemas for API requests and responses."""

from typing import Dict, Any, Optional, List
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field

from db.models.job import JobStatus, JobType


class JobMetadata(BaseModel):
    """Job metadata schema."""
    user_id: str = Field(..., description="User who created the job")
    parameters: Dict[str, str] = Field(default_factory=dict, description="Job parameters")
    callback_url: Optional[str] = Field(None, description="Webhook URL for completion")
    priority: int = Field(default=0, description="Job priority")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime = Field(..., description="Last update timestamp")


class CreateJobRequest(BaseModel):
    """Request schema for creating a job."""
    job_type: JobType
    name: str
    user_id: str
    metadata: Optional[Dict[str, Any]] = None


class CreateJobResponse(BaseModel):
    """Response schema for job creation."""
    job_id: str
    status: JobStatus
    created_at: datetime


class JobResponse(BaseModel):
    """Response schema for job details."""
    job_id: str
    job_type: JobType
    status: JobStatus
    metadata: JobMetadata
    created_at: datetime
    updated_at: datetime
    result_path: Optional[str] = None
    error_message: Optional[str] = None


class ListJobsResponse(BaseModel):
    """Response schema for listing jobs."""
    jobs: List[JobResponse]
    total: int
    page: int
    page_size: int
    has_more: bool


class CancelJobResponse(BaseModel):
    """Response schema for job cancellation."""
    success: bool
    message: str


class AudioFileInfo(BaseModel):
    """Schema for audio file information."""
    file_id: str
    file_path: str
    file_format: str
    sample_rate: int
    channels: int
    duration_ms: int
    language: Optional[str] = None


class SpeakerInfo(BaseModel):
    """Schema for speaker information."""
    speaker_id: str
    speaker_type: str
    name: Optional[str] = None
    language: Optional[str] = None
    attributes: Dict[str, str] = Field(default_factory=dict)


class SessionInfo(BaseModel):
    """Schema for session information."""
    session_id: str
    job_id: str
    participant_id: Optional[str] = None
    started_at: datetime
    ended_at: Optional[datetime] = None
    status: str
    metadata: Dict[str, str] = Field(default_factory=dict)


class GetJobResultResponse(BaseModel):
    """Response schema for job results."""
    job_id: str
    result_data: bytes
    result_format: str
    content_type: str


class HealthStatus(BaseModel):
    """Schema for health check response."""
    status: str
    timestamp: datetime
    services: Dict[str, str]


class VoiceInfo(BaseModel):
    """Schema for TTS voice information."""
    id: str
    name: str
    language: str
    gender: str
    description: Optional[str] = None


class ListVoicesResponse(BaseModel):
    """Response schema for listing available voices."""
    voices: List[VoiceInfo]