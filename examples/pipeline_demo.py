"""
Demo script showing the complete ML pipeline usage
"""

import numpy as np
from ml.asr import ASROrchestrator
from ml.nmt import NMTOrchestrator, BLEUEvaluator
from ml.tts import TTSOrchestrator
from ml.common import RedisModelCache, ModelRegistry


def demo_asr():
    """Demo ASR functionality"""
    print("\n=== ASR Demo ===")
    
    cache = RedisModelCache(redis_client=None)
    orchestrator = ASROrchestrator(cache=cache, default_model="whisper-base")
    
    print("Available ASR models:", orchestrator.list_available_models())
    
    audio = np.random.randn(16000).astype(np.float32)
    print("\nTranscribing audio...")
    
    print("\nNote: In real usage, this would transcribe actual audio.")
    print("For demo purposes, models are not actually loaded.")


def demo_nmt():
    """Demo NMT functionality"""
    print("\n=== NMT Demo ===")
    
    orchestrator = NMTOrchestrator(default_model="nllb-200-distilled")
    
    print("Available NMT models:", orchestrator.list_available_models())
    
    print("\nSupported Indian language pairs:")
    pairs = orchestrator.get_supported_language_pairs()
    for pair, info in list(pairs.items())[:5]:
        print(f"  {pair}: priority {info['priority']}")
    
    print("\nNote: In real usage, this would perform actual translation.")
    print("For demo purposes, models are not actually loaded.")


def demo_tts():
    """Demo TTS and speaker cloning functionality"""
    print("\n=== TTS Demo ===")
    
    orchestrator = TTSOrchestrator()
    
    print("Initializing TTS pipeline...")
    print("  - Speaker Encoder")
    print("  - Glow-TTS")
    print("  - HiFi-GAN Vocoder")
    
    print("\nNote: In real usage, this would synthesize actual speech.")
    print("For demo purposes, models are not actually loaded.")


def demo_complete_pipeline():
    """Demo complete pipeline flow"""
    print("\n=== Complete Pipeline Demo ===")
    
    cache = RedisModelCache(redis_client=None)
    registry = ModelRegistry()
    
    asr = ASROrchestrator(registry=registry, cache=cache)
    nmt = NMTOrchestrator(registry=registry, cache=cache)
    tts = TTSOrchestrator(cache=cache)
    
    print("\nPipeline initialized with shared cache and registry")
    print("\nFlow: Audio Input -> ASR -> NMT -> TTS -> Audio Output")
    
    print("\n1. ASR: Transcribe audio to text")
    print("   Input: Audio waveform")
    print("   Output: 'Hello, how are you?' (en)")
    
    print("\n2. NMT: Translate text to target language")
    print("   Input: 'Hello, how are you?' (en)")
    print("   Output: 'नमस्ते, आप कैसे हैं?' (hi)")
    
    print("\n3. TTS: Synthesize speech from translated text")
    print("   Input: 'नमस्ते, आप कैसे हैं?' (hi)")
    print("   Output: Audio waveform in target language")
    
    print("\nNote: This demo shows the pipeline structure.")
    print("In production, actual models would be loaded and inference performed.")


def demo_configuration():
    """Demo configuration and registry usage"""
    print("\n=== Configuration Demo ===")
    
    registry = ModelRegistry()
    
    print("\nAvailable models by type:")
    print(f"  ASR: {registry.list_models(ModelType.ASR)}")
    print(f"  NMT: {registry.list_models(ModelType.NMT)}")
    
    config = registry.get("whisper-base")
    if config:
        print(f"\nWhisper-base configuration:")
        print(f"  Model path: {config.model_path}")
        print(f"  Device: {config.device}")
        print(f"  Batch size: {config.batch_size}")
        print(f"  Cache enabled: {config.cache_enabled}")
        print(f"  Extra params: {config.extra_params}")


def demo_batching():
    """Demo batch processing"""
    print("\n=== Batch Processing Demo ===")
    
    from ml.common import BatchProcessor
    
    processor = BatchProcessor(batch_size=4)
    
    items = list(range(10))
    
    def process_fn(batch):
        return [x * 2 for x in batch]
    
    print(f"\nProcessing {len(items)} items in batches of {processor.batch_size}")
    results = processor.process_items(items, process_fn)
    print(f"Results: {results}")


if __name__ == "__main__":
    from ml.common.config import ModelType
    
    print("=" * 60)
    print("Multilingual ML Pipeline Demo")
    print("=" * 60)
    
    demo_asr()
    demo_nmt()
    demo_tts()
    demo_complete_pipeline()
    demo_configuration()
    demo_batching()
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
    print("\nTo run tests: pytest ml/tests/ -v")
    print("For more examples, see README.md")
