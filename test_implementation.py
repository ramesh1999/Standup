#!/usr/bin/env python3
"""Simple test script to verify the Service API skeleton implementation."""

import sys
import os

# Add project root to Python path
sys.path.insert(0, '/home/engine/project')

def test_database_setup():
    """Test database initialization."""
    try:
        from db.simple_models import create_tables, test_connection, Job, JobType, JobStatus
        
        print("Testing database setup...")
        create_tables()
        
        if test_connection():
            print("✓ Database setup successful")
            return True
        else:
            print("✗ Database setup failed")
            return False
            
    except Exception as e:
        print(f"✗ Database setup error: {e}")
        return False

def test_job_repository():
    """Test job repository operations."""
    try:
        from db.repositories.job_repository import JobRepository
        from db.simple_models import JobType
        
        print("Testing job repository...")
        repo = JobRepository()
        
        # Create a test job
        job = repo.create_job(
            job_type=JobType.ASR,
            name="Test Job",
            user_id="test_user",
            metadata={"test": True}
        )
        
        # Retrieve the job
        retrieved_job = repo.get_job(job.id)
        
        if retrieved_job and retrieved_job.name == "Test Job":
            print("✓ Job repository operations successful")
            return True
        else:
            print("✗ Job repository operations failed")
            return False
            
    except Exception as e:
        print(f"✗ Job repository error: {e}")
        return False

def test_orchestrators():
    """Test orchestrator implementations."""
    try:
        import asyncio
        from orchestrators.asr_orchestrator import ASROrchestrator
        from orchestrators.translation_orchestrator import TranslationOrchestrator
        from orchestrators.tts_orchestrator import TTSOrchestrator
        
        print("Testing orchestrators...")
        
        async def run_orchestrator_tests():
            # Test ASR
            asr = ASROrchestrator()
            response = await asr.process_audio_chunk(
                session_id="test_session",
                audio_data=b"test audio",
                timestamp=1000,
                language="en-US",
                enable_vad=True,
                is_final=False
            )
            
            if "transcript" not in response:
                return False
            
            # Test Translation
            translator = TranslationOrchestrator()
            response = await translator.translate_text(
                session_id="test_session",
                text="hello world",
                source_language="en",
                target_language="es",
                is_final=True
            )
            
            if "translated_text" not in response:
                return False
            
            # Test TTS
            tts = TTSOrchestrator()
            response = await tts.synthesize_speech(
                session_id="test_session",
                text="Hello world",
                voice_id="voice_1",
                language="en-US",
                speed=1.0,
                pitch=1.0
            )
            
            if "audio_data" not in response:
                return False
            
            return True
        
        success = asyncio.run(run_orchestrator_tests())
        
        if success:
            print("✓ Orchestrator tests successful")
            return True
        else:
            print("✗ Orchestrator tests failed")
            return False
            
    except Exception as e:
        print(f"✗ Orchestrator error: {e}")
        return False

def test_fastapi_app():
    """Test FastAPI application startup."""
    try:
        from api.main import app
        
        print("Testing FastAPI application...")
        
        # Test that the app can be created
        if app.title and app.version:
            print("✓ FastAPI application startup successful")
            return True
        else:
            print("✗ FastAPI application startup failed")
            return False
            
    except Exception as e:
        print(f"✗ FastAPI application error: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("Service API Skeleton - Integration Tests")
    print("=" * 50)
    
    tests = [
        ("Database Setup", test_database_setup),
        ("Job Repository", test_job_repository),
        ("Orchestrators", test_orchestrators),
        ("FastAPI Application", test_fastapi_app),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\nRunning {test_name} test...")
        if test_func():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed! Service API skeleton is working correctly.")
        return True
    else:
        print("✗ Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)