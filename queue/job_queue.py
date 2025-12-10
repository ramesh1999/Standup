"""Redis-backed job queue abstraction for async job execution."""

import asyncio
import logging
import json
import uuid
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum

import redis.asyncio as redis
from redis.exceptions import RedisError

from db.models.job import JobStatus, JobType
from db.repositories.job_repository import JobRepository

logger = logging.getLogger(__name__)


class QueuePriority(Enum):
    """Queue priority levels."""
    LOW = 1
    NORMAL = 5
    HIGH = 10
    URGENT = 15


@dataclass
class JobTask:
    """Represents a job task in the queue."""
    job_id: str
    job_type: JobType
    file_path: str
    parameters: Dict[str, Any]
    priority: QueuePriority = QueuePriority.NORMAL
    created_at: datetime = None
    scheduled_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.scheduled_at is None:
            self.scheduled_at = datetime.now()


class RedisJobQueue:
    """Redis-backed job queue for async processing."""
    
    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        self.redis_url = redis_url
        self.redis_client: Optional[redis.Redis] = None
        self.job_repository = JobRepository()
        
        # Queue names for different priority levels
        self.queues = {
            QueuePriority.URGENT: "job_queue:urgent",
            QueuePriority.HIGH: "job_queue:high", 
            QueuePriority.NORMAL: "job_queue:normal",
            QueuePriority.LOW: "job_queue:low"
        }
        
        # Worker pool for processing jobs
        self.worker_pool: List[asyncio.Task] = []
        self.is_running = False
        
    async def connect(self):
        """Connect to Redis."""
        try:
            self.redis_client = redis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=False  # We want raw bytes for JSON serialization
            )
            
            # Test connection
            await self.redis_client.ping()
            logger.info(f"Connected to Redis at {self.redis_url}")
            
        except RedisError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    async def disconnect(self):
        """Disconnect from Redis."""
        if self.redis_client:
            await self.redis_client.close()
            logger.info("Disconnected from Redis")
    
    async def enqueue_job(
        self, 
        job_id: str, 
        job_type: JobType, 
        file_path: str,
        parameters: Optional[Dict[str, Any]] = None,
        priority: QueuePriority = QueuePriority.NORMAL,
        delay_seconds: int = 0
    ) -> str:
        """Add a job to the queue."""
        
        if not self.redis_client:
            await self.connect()
        
        # Create job task
        task = JobTask(
            job_id=job_id,
            job_type=job_type,
            file_path=file_path,
            parameters=parameters or {},
            priority=priority
        )
        
        if delay_seconds > 0:
            task.scheduled_at = datetime.now() + timedelta(seconds=delay_seconds)
        
        # Serialize task
        task_data = json.dumps(asdict(task), default=str).encode('utf-8')
        
        # Add to appropriate queue based on priority
        queue_name = self.queues[priority]
        
        if delay_seconds > 0:
            # Use sorted set for delayed jobs
            score = task.scheduled_at.timestamp()
            await self.redis_client.zadd(f"{queue_name}:delayed", {task_data: score})
            logger.info(f"Added delayed job {job_id} to {queue_name} (delay: {delay_seconds}s)")
        else:
            # Add to immediate queue
            await self.redis_client.lpush(queue_name, task_data)
            logger.info(f"Added job {job_id} to {queue_name}")
        
        return job_id
    
    async def dequeue_job(self, timeout: int = 10) -> Optional[JobTask]:
        """Get the next job from any queue (highest priority first)."""
        
        if not self.redis_client:
            await self.connect()
        
        # Check queues in priority order
        for priority in [QueuePriority.URGENT, QueuePriority.HIGH, QueuePriority.NORMAL, QueuePriority.LOW]:
            queue_name = self.queues[priority]
            
            # Check delayed jobs first
            delayed_queue = f"{queue_name}:delayed"
            now = datetime.now().timestamp()
            
            # Get ready delayed jobs
            ready_jobs = await self.redis_client.zrangebyscore(
                delayed_queue, 0, now, start=0, num=1
            )
            
            if ready_jobs:
                task_data = ready_jobs[0]
                await self.redis_client.zrem(delayed_queue, task_data)
                task_dict = json.loads(task_data.decode('utf-8'))
                return JobTask(**task_dict)
            
            # Check immediate queue
            task_data = await self.redis_client.brpop(
                [queue_name], 
                timeout=timeout if priority == QueuePriority.LOW else 1
            )
            
            if task_data:
                _, task_data = task_data
                task_dict = json.loads(task_data.decode('utf-8'))
                return JobTask(**task_dict)
        
        return None
    
    async def get_queue_stats(self) -> Dict[str, Any]:
        """Get statistics about the queues."""
        
        if not self.redis_client:
            await self.connect()
        
        stats = {
            "queues": {},
            "total_pending": 0
        }
        
        for priority, queue_name in self.queues.items():
            # Count immediate jobs
            immediate_count = await self.redis_client.llen(queue_name)
            
            # Count delayed jobs
            delayed_count = await self.redis_client.zcard(f"{queue_name}:delayed")
            
            stats["queues"][priority.name] = {
                "immediate": immediate_count,
                "delayed": delayed_count,
                "total": immediate_count + delayed_count
            }
            
            stats["total_pending"] += immediate_count + delayed_count
        
        return stats
    
    async def remove_job(self, job_id: str) -> bool:
        """Remove a job from all queues."""
        
        if not self.redis_client:
            await self.connect()
        
        removed = False
        
        # Search and remove from immediate queues
        for queue_name in self.queues.values():
            queue_list = await self.redis_client.lrange(queue_name, 0, -1)
            
            for task_data in queue_list:
                try:
                    task_dict = json.loads(task_data.decode('utf-8'))
                    if task_dict["job_id"] == job_id:
                        await self.redis_client.lrem(queue_name, 1, task_data)
                        removed = True
                        logger.info(f"Removed job {job_id} from {queue_name}")
                except (json.JSONDecodeError, KeyError):
                    continue
        
        # Remove from delayed queues
        for queue_name in self.queues.values():
            delayed_queue = f"{queue_name}:delayed"
            delayed_jobs = await self.redis_client.zrange(delayed_queue, 0, -1)
            
            for task_data in delayed_jobs:
                try:
                    task_dict = json.loads(task_data.decode('utf-8'))
                    if task_dict["job_id"] == job_id:
                        await self.redis_client.zrem(delayed_queue, task_data)
                        removed = True
                        logger.info(f"Removed delayed job {job_id} from {delayed_queue}")
                except (json.JSONDecodeError, KeyError):
                    continue
        
        return removed
    
    async def start_worker(self, worker_id: str, processor_func: Callable):
        """Start a worker to process jobs from the queue."""
        
        if not self.redis_client:
            await self.connect()
        
        self.is_running = True
        
        async def worker_loop():
            logger.info(f"Starting worker {worker_id}")
            
            while self.is_running:
                try:
                    # Get next job
                    task = await self.dequeue_job()
                    
                    if task:
                        logger.info(f"Worker {worker_id} processing job {task.job_id}")
                        
                        # Update job status to processing
                        await self.job_repository.update_job_status(
                            task.job_id, 
                            JobStatus.PROCESSING
                        )
                        
                        # Process the job
                        success = await processor_func(task)
                        
                        if success:
                            logger.info(f"Worker {worker_id} completed job {task.job_id}")
                        else:
                            logger.error(f"Worker {worker_id} failed job {task.job_id}")
                    else:
                        # No jobs available, wait a bit
                        await asyncio.sleep(1)
                        
                except Exception as e:
                    logger.error(f"Worker {worker_id} error: {e}")
                    await asyncio.sleep(5)  # Wait before retrying
        
        # Start worker task
        worker_task = asyncio.create_task(worker_loop())
        self.worker_pool.append(worker_task)
        
        logger.info(f"Started worker {worker_id}")
    
    async def stop_workers(self):
        """Stop all workers."""
        self.is_running = False
        
        # Cancel all worker tasks
        for task in self.worker_pool:
            task.cancel()
        
        # Wait for all workers to finish
        if self.worker_pool:
            await asyncio.gather(*self.worker_pool, return_exceptions=True)
        
        self.worker_pool.clear()
        logger.info("All workers stopped")
    
    async def clear_queues(self):
        """Clear all queues (for testing)."""
        
        if not self.redis_client:
            await self.connect()
        
        # Clear immediate queues
        for queue_name in self.queues.values():
            await self.redis_client.delete(queue_name)
        
        # Clear delayed queues
        for queue_name in self.queues.values():
            await self.redis_client.delete(f"{queue_name}:delayed")
        
        logger.info("All queues cleared")


# Default job queue instance
job_queue = RedisJobQueue()


async def process_job_task(task: JobTask) -> bool:
    """Default job processor function."""
    
    try:
        logger.info(f"Processing job {task.job_id} of type {task.job_type.value}")
        
        # Update job repository
        job_repo = JobRepository()
        
        # Simulate processing based on job type
        if task.job_type == JobType.ASR:
            await process_asr_job(task.job_id, task.file_path, task.parameters)
        elif task.job_type == JobType.TRANSLATION:
            await process_translation_job(task.job_id, task.file_path, task.parameters)
        elif task.job_type == JobType.TTS:
            await process_tts_job(task.job_id, task.file_path, task.parameters)
        else:
            logger.error(f"Unknown job type: {task.job_type}")
            return False
        
        # Mark job as completed
        await job_repo.update_job_status(
            task.job_id, 
            JobStatus.COMPLETED,
            result_path=f"/results/{task.job_id}.txt"
        )
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing job {task.job_id}: {e}")
        
        # Mark job as failed
        job_repo = JobRepository()
        await job_repo.update_job_status(
            task.job_id, 
            JobStatus.FAILED,
            error_message=str(e)
        )
        
        return False


async def process_asr_job(job_id: str, file_path: str, parameters: Dict[str, Any]) -> None:
    """Process an ASR job."""
    # In a real implementation, this would:
    # 1. Load audio file
    # 2. Run ASR model (e.g., Whisper)
    # 3. Post-process results
    # 4. Save transcript
    
    logger.info(f"Processing ASR job {job_id} with file {file_path}")
    
    # Mock processing time
    await asyncio.sleep(2)
    
    # Mock transcript generation
    transcript = f"Mock ASR transcript for job {job_id}"
    
    # Save transcript to file
    result_path = f"/results/{job_id}_transcript.txt"
    with open(result_path, "w") as f:
        f.write(transcript)
    
    logger.info(f"ASR job {job_id} completed, transcript saved to {result_path}")


async def process_translation_job(job_id: str, file_path: str, parameters: Dict[str, Any]) -> None:
    """Process a translation job."""
    # In a real implementation, this would:
    # 1. Load text content
    # 2. Run translation model
    # 3. Post-process results
    
    logger.info(f"Processing translation job {job_id} with file {file_path}")
    
    # Mock processing time
    await asyncio.sleep(3)
    
    # Mock translation
    translation = f"Mock Spanish translation for job {job_id}"
    
    # Save translation to file
    result_path = f"/results/{job_id}_translation.txt"
    with open(result_path, "w") as f:
        f.write(translation)
    
    logger.info(f"Translation job {job_id} completed, result saved to {result_path}")


async def process_tts_job(job_id: str, file_path: str, parameters: Dict[str, Any]) -> None:
    """Process a TTS job."""
    # In a real implementation, this would:
    # 1. Load text content
    # 2. Run TTS model
    # 3. Generate audio
    # 4. Save audio file
    
    logger.info(f"Processing TTS job {job_id} with file {file_path}")
    
    # Mock processing time
    await asyncio.sleep(4)
    
    # Mock audio generation
    audio_data = b"Mock audio data for TTS job " + job_id.encode()
    
    # Save audio to file
    result_path = f"/results/{job_id}_audio.wav"
    with open(result_path, "wb") as f:
        f.write(audio_data)
    
    logger.info(f"TTS job {job_id} completed, audio saved to {result_path}")