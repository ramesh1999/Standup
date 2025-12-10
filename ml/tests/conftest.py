"""
Pytest configuration and fixtures for ML pipeline tests
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, Mock


@pytest.fixture
def mock_torch():
    """Mock torch module"""
    torch = MagicMock()
    
    torch.Tensor = Mock
    torch.no_grad = lambda: MockContextManager()
    torch.device = Mock(return_value="cpu")
    
    class MockTensor:
        def __init__(self, data):
            self.data = np.array(data) if not isinstance(data, np.ndarray) else data
            self.shape = self.data.shape
        
        def to(self, device):
            return self
        
        def cpu(self):
            return self
        
        def numpy(self):
            return self.data
        
        def __len__(self):
            return len(self.data)
    
    torch.Tensor = MockTensor
    
    return torch


@pytest.fixture
def mock_transformers():
    """Mock transformers module"""
    transformers = MagicMock()
    
    transformers.WhisperProcessor = Mock
    transformers.WhisperForConditionalGeneration = Mock
    transformers.Wav2Vec2Processor = Mock
    transformers.Wav2Vec2ForCTC = Mock
    transformers.AutoTokenizer = Mock
    transformers.AutoModelForSeq2SeqLM = Mock
    transformers.MarianTokenizer = Mock
    transformers.MarianMTModel = Mock
    
    return transformers


@pytest.fixture
def mock_redis_client():
    """Mock Redis client"""
    redis_mock = MagicMock()
    redis_mock.get = Mock(return_value=None)
    redis_mock.set = Mock(return_value=True)
    redis_mock.setex = Mock(return_value=True)
    redis_mock.delete = Mock(return_value=True)
    redis_mock.exists = Mock(return_value=0)
    redis_mock.flushdb = Mock(return_value=True)
    return redis_mock


@pytest.fixture
def sample_audio():
    """Generate sample audio data"""
    return np.random.randn(16000).astype(np.float32)


@pytest.fixture
def sample_audio_batch():
    """Generate batch of sample audio data"""
    return [np.random.randn(16000).astype(np.float32) for _ in range(3)]


@pytest.fixture
def sample_text():
    """Sample text for testing"""
    return "Hello, this is a test sentence."


@pytest.fixture
def sample_text_batch():
    """Sample batch of texts"""
    return [
        "Hello, this is a test sentence.",
        "This is another test.",
        "Testing the translation model."
    ]


class MockContextManager:
    """Mock context manager for torch.no_grad()"""
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        pass
