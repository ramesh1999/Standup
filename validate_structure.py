"""
Validation script to verify the ML pipeline structure
"""

import os
import sys
from pathlib import Path


def check_structure():
    """Check if all required files exist"""
    required_files = [
        # Root files
        "README.md",
        "requirements.txt",
        "setup.py",
        "pytest.ini",
        ".gitignore",
        
        # ML package
        "ml/__init__.py",
        
        # Common module
        "ml/common/__init__.py",
        "ml/common/config.py",
        "ml/common/cache.py",
        "ml/common/batching.py",
        
        # ASR module
        "ml/asr/__init__.py",
        "ml/asr/base.py",
        "ml/asr/orchestrator.py",
        "ml/asr/whisper_model.py",
        "ml/asr/wav2vec2_model.py",
        "ml/asr/streaming.py",
        
        # NMT module
        "ml/nmt/__init__.py",
        "ml/nmt/base.py",
        "ml/nmt/orchestrator.py",
        "ml/nmt/nllb_model.py",
        "ml/nmt/marian_model.py",
        "ml/nmt/evaluation.py",
        "ml/nmt/language_pairs.py",
        
        # TTS module
        "ml/tts/__init__.py",
        "ml/tts/base.py",
        "ml/tts/orchestrator.py",
        "ml/tts/speaker_encoder.py",
        "ml/tts/glow_tts.py",
        "ml/tts/vocoder.py",
        "ml/tts/cloning.py",
        
        # Tests
        "ml/tests/__init__.py",
        "ml/tests/conftest.py",
        "ml/tests/test_asr.py",
        "ml/tests/test_nmt.py",
        "ml/tests/test_tts.py",
        "ml/tests/test_common.py",
        "ml/tests/test_pipeline_integration.py",
        
        # Examples
        "examples/pipeline_demo.py",
    ]
    
    project_root = Path(__file__).parent
    missing_files = []
    
    print("Checking project structure...")
    print("=" * 60)
    
    for file_path in required_files:
        full_path = project_root / file_path
        if full_path.exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} - MISSING")
            missing_files.append(file_path)
    
    print("=" * 60)
    
    if missing_files:
        print(f"\n❌ {len(missing_files)} files are missing:")
        for f in missing_files:
            print(f"  - {f}")
        return False
    else:
        print(f"\n✅ All {len(required_files)} required files are present!")
        return True


def check_imports():
    """Check if modules can be imported (without numpy)"""
    print("\n" + "=" * 60)
    print("Checking module imports...")
    print("=" * 60)
    
    try:
        from ml.common.config import ModelRegistry, ModelConfig, ModelType
        print("✓ ml.common.config")
        
        from ml.common.cache import RedisModelCache
        print("✓ ml.common.cache")
        
        from ml.common.batching import BatchProcessor
        print("✓ ml.common.batching")
        
        # Check that registry initializes
        registry = ModelRegistry()
        models = registry.list_models()
        print(f"✓ ModelRegistry initialized with {len(models)} models")
        
        # Check cache
        cache = RedisModelCache(redis_client=None)
        print("✓ RedisModelCache initialized")
        
        # Check batch processor
        processor = BatchProcessor(batch_size=4)
        print("✓ BatchProcessor initialized")
        
        print("=" * 60)
        print("\n✅ All core modules import successfully!")
        print("\nNote: ASR, NMT, and TTS modules require numpy/torch.")
        print("Install dependencies with: pip install -r requirements.txt")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Import error: {e}")
        return False


def print_summary():
    """Print project summary"""
    print("\n" + "=" * 60)
    print("PROJECT SUMMARY")
    print("=" * 60)
    
    stats = {
        "ASR models": ["WhisperASR", "Wav2Vec2ASR", "StreamingASR"],
        "NMT models": ["NLLBNMT", "MarianNMT"],
        "TTS components": ["SpeakerEncoder", "GlowTTS", "HiFiGAN", "SpeakerCloning"],
        "Orchestrators": ["ASROrchestrator", "NMTOrchestrator", "TTSOrchestrator"],
        "Common utilities": ["ModelRegistry", "RedisCache", "BatchProcessor"],
        "Test files": ["test_asr", "test_nmt", "test_tts", "test_common", "test_pipeline_integration"],
    }
    
    for category, items in stats.items():
        print(f"\n{category}:")
        for item in items:
            print(f"  - {item}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ML PIPELINE STRUCTURE VALIDATION")
    print("=" * 60 + "\n")
    
    structure_ok = check_structure()
    imports_ok = check_imports()
    
    if structure_ok and imports_ok:
        print_summary()
        print("\n✅ Project structure is valid!")
        print("\nNext steps:")
        print("  1. Install dependencies: pip install -r requirements.txt")
        print("  2. Run tests: pytest ml/tests/ -v")
        print("  3. Try the demo: python examples/pipeline_demo.py")
        sys.exit(0)
    else:
        print("\n❌ Validation failed!")
        sys.exit(1)
