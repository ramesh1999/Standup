"""
Redis-based model instance caching
"""

import pickle
import hashlib
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


class RedisModelCache:
    """Redis cache for model instances and inference results"""
    
    def __init__(self, redis_client=None, ttl: int = 3600):
        """
        Initialize Redis cache
        
        Args:
            redis_client: Redis client instance (optional)
            ttl: Time-to-live for cache entries in seconds
        """
        self.redis_client = redis_client
        self.ttl = ttl
        self._local_cache = {}
        
        if redis_client is None:
            logger.warning("No Redis client provided, using in-memory cache")
    
    def _generate_key(self, prefix: str, *args, **kwargs) -> str:
        """Generate a cache key from prefix and arguments"""
        key_data = f"{prefix}:{args}:{sorted(kwargs.items())}"
        key_hash = hashlib.md5(key_data.encode()).hexdigest()
        return f"{prefix}:{key_hash}"
    
    def get(self, key: str) -> Optional[Any]:
        """Retrieve a value from cache"""
        if self.redis_client is not None:
            try:
                cached_data = self.redis_client.get(key)
                if cached_data:
                    return pickle.loads(cached_data)
            except Exception as e:
                logger.error(f"Redis get error: {e}")
                return self._local_cache.get(key)
        else:
            return self._local_cache.get(key)
        return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Store a value in cache"""
        ttl = ttl or self.ttl
        
        if self.redis_client is not None:
            try:
                serialized = pickle.dumps(value)
                self.redis_client.setex(key, ttl, serialized)
                return True
            except Exception as e:
                logger.error(f"Redis set error: {e}")
                self._local_cache[key] = value
                return False
        else:
            self._local_cache[key] = value
            return True
    
    def delete(self, key: str) -> bool:
        """Delete a value from cache"""
        if self.redis_client is not None:
            try:
                self.redis_client.delete(key)
                return True
            except Exception as e:
                logger.error(f"Redis delete error: {e}")
                if key in self._local_cache:
                    del self._local_cache[key]
                return False
        else:
            if key in self._local_cache:
                del self._local_cache[key]
                return True
        return False
    
    def exists(self, key: str) -> bool:
        """Check if a key exists in cache"""
        if self.redis_client is not None:
            try:
                return self.redis_client.exists(key) > 0
            except Exception as e:
                logger.error(f"Redis exists error: {e}")
                return key in self._local_cache
        else:
            return key in self._local_cache
    
    def clear(self) -> None:
        """Clear all cache entries (use with caution)"""
        if self.redis_client is not None:
            try:
                self.redis_client.flushdb()
            except Exception as e:
                logger.error(f"Redis clear error: {e}")
        self._local_cache.clear()
    
    def cache_model(self, model_name: str, model_instance: Any) -> str:
        """Cache a model instance"""
        key = f"model:{model_name}"
        self.set(key, model_instance)
        return key
    
    def get_model(self, model_name: str) -> Optional[Any]:
        """Retrieve a cached model instance"""
        key = f"model:{model_name}"
        return self.get(key)
    
    def cache_inference_result(
        self,
        model_name: str,
        input_hash: str,
        result: Any,
        ttl: Optional[int] = None
    ) -> str:
        """Cache inference results"""
        key = f"inference:{model_name}:{input_hash}"
        self.set(key, result, ttl=ttl)
        return key
    
    def get_inference_result(self, model_name: str, input_hash: str) -> Optional[Any]:
        """Retrieve cached inference results"""
        key = f"inference:{model_name}:{input_hash}"
        return self.get(key)
