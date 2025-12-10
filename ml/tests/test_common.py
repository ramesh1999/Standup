"""
Tests for common utilities
"""

import pytest
from unittest.mock import Mock, MagicMock

from ml.common import ModelConfig, ModelRegistry, RedisModelCache, BatchProcessor
from ml.common.config import ModelType
from ml.common.batching import pad_batch, collate_batch


class TestModelConfig:
    """Test model configuration"""
    
    def test_model_config_creation(self):
        """Test creating a model configuration"""
        config = ModelConfig(
            name="test-model",
            model_type=ModelType.ASR,
            model_path="test/path",
            device="cuda",
            batch_size=8
        )
        assert config.name == "test-model"
        assert config.model_type == ModelType.ASR
        assert config.device == "cuda"
        assert config.batch_size == 8
    
    def test_model_config_to_dict(self):
        """Test converting config to dictionary"""
        config = ModelConfig(
            name="test-model",
            model_type=ModelType.NMT,
            model_path="test/path"
        )
        config_dict = config.to_dict()
        
        assert config_dict["name"] == "test-model"
        assert config_dict["model_type"] == "nmt"
        assert config_dict["model_path"] == "test/path"


class TestModelRegistry:
    """Test model registry"""
    
    def test_registry_initialization(self):
        """Test registry initialization with defaults"""
        registry = ModelRegistry()
        models = registry.list_models()
        
        assert "whisper-base" in models
        assert "nllb-200-distilled" in models
        assert "speaker-encoder" in models
    
    def test_register_model(self):
        """Test registering a custom model"""
        registry = ModelRegistry()
        
        config = ModelConfig(
            name="custom-model",
            model_type=ModelType.ASR,
            model_path="custom/path"
        )
        
        registry.register(config)
        retrieved = registry.get("custom-model")
        
        assert retrieved is not None
        assert retrieved.name == "custom-model"
    
    def test_list_models_by_type(self):
        """Test listing models filtered by type"""
        registry = ModelRegistry()
        
        asr_models = registry.list_models(ModelType.ASR)
        nmt_models = registry.list_models(ModelType.NMT)
        
        assert "whisper-base" in asr_models
        assert "nllb-200-distilled" in nmt_models
        assert "nllb-200-distilled" not in asr_models
    
    def test_update_model_config(self):
        """Test updating model configuration"""
        registry = ModelRegistry()
        
        registry.update("whisper-base", device="cuda", batch_size=16)
        config = registry.get("whisper-base")
        
        assert config.device == "cuda"
        assert config.batch_size == 16


class TestRedisModelCache:
    """Test Redis model cache"""
    
    def test_cache_initialization(self, mock_redis_client):
        """Test cache initialization"""
        cache = RedisModelCache(redis_client=mock_redis_client)
        assert cache.redis_client is not None
    
    def test_cache_set_get(self, mock_redis_client):
        """Test setting and getting cache values"""
        cache = RedisModelCache(redis_client=None)
        
        cache.set("test_key", "test_value")
        value = cache.get("test_key")
        
        assert value == "test_value"
    
    def test_cache_delete(self):
        """Test deleting cache entries"""
        cache = RedisModelCache(redis_client=None)
        
        cache.set("test_key", "test_value")
        assert cache.exists("test_key")
        
        cache.delete("test_key")
        assert not cache.exists("test_key")
    
    def test_cache_model(self):
        """Test caching model instances"""
        cache = RedisModelCache(redis_client=None)
        
        mock_model = Mock()
        key = cache.cache_model("test-model", mock_model)
        
        assert key == "model:test-model"
        retrieved = cache.get_model("test-model")
        assert retrieved is not None
    
    def test_cache_inference_result(self):
        """Test caching inference results"""
        cache = RedisModelCache(redis_client=None)
        
        result = {"text": "test result"}
        cache.cache_inference_result("test-model", "input_hash_123", result)
        
        retrieved = cache.get_inference_result("test-model", "input_hash_123")
        assert retrieved == result


class TestBatchProcessor:
    """Test batch processing utilities"""
    
    def test_batch_processor_initialization(self):
        """Test batch processor initialization"""
        processor = BatchProcessor(batch_size=8, max_wait_time=1.0)
        assert processor.batch_size == 8
        assert processor.max_wait_time == 1.0
    
    def test_add_to_batch(self):
        """Test adding items to batch"""
        processor = BatchProcessor(batch_size=4)
        
        processor.add_to_batch("item1")
        processor.add_to_batch("item2")
        
        assert processor.queue_size == 2
    
    def test_get_batch(self):
        """Test getting a batch"""
        processor = BatchProcessor(batch_size=2)
        
        processor.add_to_batch("item1")
        processor.add_to_batch("item2")
        processor.add_to_batch("item3")
        
        batch = processor.get_batch()
        
        assert len(batch) == 2
        assert processor.queue_size == 1
    
    def test_process_batch(self):
        """Test processing a batch"""
        processor = BatchProcessor()
        
        items = [1, 2, 3, 4]
        mock_fn = lambda x: [i * 2 for i in x]
        
        results = processor.process_batch(items, mock_fn)
        
        assert results == [2, 4, 6, 8]
    
    def test_process_items(self):
        """Test processing items in batches"""
        processor = BatchProcessor(batch_size=2)
        
        items = [1, 2, 3, 4, 5]
        mock_fn = lambda x: [i * 2 for i in x]
        
        results = processor.process_items(items, mock_fn)
        
        assert len(results) == 5
        assert results == [2, 4, 6, 8, 10]
    
    def test_clear_queue(self):
        """Test clearing the queue"""
        processor = BatchProcessor()
        
        processor.add_to_batch("item1")
        processor.add_to_batch("item2")
        
        remaining = processor.clear_queue()
        
        assert len(remaining) == 2
        assert processor.queue_size == 0


class TestBatchingUtilities:
    """Test batching utility functions"""
    
    def test_pad_batch(self):
        """Test padding batch to same length"""
        batch = [[1, 2], [1, 2, 3, 4], [1]]
        padded = pad_batch(batch, pad_value=0)
        
        assert all(len(item) == 4 for item in padded)
    
    def test_collate_batch(self):
        """Test collating batch of dictionaries"""
        batch = [
            {"text": "hello", "value": 1},
            {"text": "world", "value": 2},
        ]
        
        collated = collate_batch(batch)
        
        assert collated["text"] == ["hello", "world"]
        assert collated["value"] == [1, 2]


class TestPipelineIntegration:
    """Test integration between common components"""
    
    def test_registry_cache_integration(self):
        """Test integration between registry and cache"""
        registry = ModelRegistry()
        cache = RedisModelCache(redis_client=None)
        
        config = registry.get("whisper-base")
        assert config is not None
        
        mock_model = Mock()
        cache.cache_model(config.name, mock_model)
        
        retrieved = cache.get_model(config.name)
        assert retrieved is not None
    
    def test_config_batching_integration(self):
        """Test integration between config and batching"""
        config = ModelConfig(
            name="test-model",
            model_type=ModelType.NMT,
            model_path="test/path",
            batch_size=4
        )
        
        processor = BatchProcessor(batch_size=config.batch_size)
        
        assert processor.batch_size == config.batch_size
